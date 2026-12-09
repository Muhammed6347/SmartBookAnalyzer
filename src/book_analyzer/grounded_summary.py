"""Selectable summary mode combining existing normalization, extraction and verification."""

import json
import re
from collections.abc import Sequence

from .llm import OllamaClient
from .semantic_hierarchy import SemanticHierarchy
from .sentences import split_sentences
from .text_processing import normalize_ocr
from .summarization import (
    NATURAL_SYSTEM, Excerpt, GroundedSummary, Mode, NaturalBookSummary,
    SummaryQualityError, SummarySelectionError,
    _natural_stage, _spread_select, _unique_sentences, _usable_excerpt,
)

SUMMARY_BYTE_BUDGET = 8192 - 1024 - 512


def _fits_natural_budget(
    evidence: Sequence[Excerpt],
    normalized_by_excerpt: dict[Excerpt, str],
    mode: Mode,
    *,
    overall: bool,
) -> bool:
    """Return True when the serialized natural-summary request fits within 8192 bytes."""
    data = {
        "mod": mode,
        "genel": overall,
        "azami_cumle": 2 if mode == "short" else 6,
        "kaynaklar": [
            {
                "id": index,
                "metin": normalized_by_excerpt[excerpt],
                "sayfa": excerpt.page,
                "belge": excerpt.source,
                "paragraf": excerpt.paragraph_id,
            }
            for index, excerpt in enumerate(evidence, 1)
        ],
    }
    prompt = json.dumps(data, ensure_ascii=False)
    return len((NATURAL_SYSTEM + prompt).encode("utf-8")) <= SUMMARY_BYTE_BUDGET


def _pack_evidence_batches(
    evidence: Sequence[Excerpt],
    normalized_by_excerpt: dict[Excerpt, str],
) -> list[list[Excerpt]]:
    """Split ordered evidence into chunks that each fit within the 8192-byte prompt budget."""
    batches: list[list[Excerpt]] = []
    current: list[Excerpt] = []
    for item in evidence:
        if not _fits_natural_budget([item], normalized_by_excerpt, "short", overall=False):
            continue
        trial = [*current, item]
        if _fits_natural_budget(trial, normalized_by_excerpt, "short", overall=False):
            current = trial
        else:
            if current:
                batches.append(current)
            current = [item]
    if current:
        batches.append(current)
    return batches


def _reduce_evidence_for_overall(
    evidence: list[Excerpt],
    normalized_by_excerpt: dict[Excerpt, str],
    client: OllamaClient,
    mode: Mode,
) -> list[Excerpt]:
    """Reduce oversized evidence in reading-order batches without losing original provenance."""
    current = evidence
    for _ in range(2):
        if _fits_natural_budget(current, normalized_by_excerpt, mode, overall=True):
            return current
        batches = _pack_evidence_batches(current, normalized_by_excerpt)
        if not batches:
            break
        collected: list[Excerpt] = []
        for batch in batches:
            if len(batch) <= 2:
                collected.extend(batch)
                continue
            try:
                stage = _natural_stage(
                    batch, client, "short", overall=False,
                    normalized_texts=[normalized_by_excerpt[item] for item in batch],
                    strict_sentences=True,
                )
                picked = list(stage.excerpts) if (not stage.fallback and stage.excerpts) else list(_selection(batch, 2))
            except (SummarySelectionError, ValueError):
                picked = list(_selection(batch, 2))
            collected.extend(picked)
        reduced = _unique_sentences(collected)
        if not reduced or len(reduced) >= len(current):
            current = reduced or current
            break
        current = reduced

    if _fits_natural_budget(current, normalized_by_excerpt, mode, overall=True):
        return current
    # Deterministic spread fallback if reduced evidence still exceeds the single-call budget.
    for count in range(len(current) - 1, 0, -1):
        trimmed = list(_spread_select(current, count))
        if _fits_natural_budget(trimmed, normalized_by_excerpt, mode, overall=True):
            return trimmed
    return []


def _selection(excerpts: Sequence[Excerpt], limit: int) -> tuple[Excerpt, ...]:
    """Choose unchanged complete source sentences across the available reading order."""
    unique = _unique_sentences(list(excerpts))
    return _spread_select(unique, min(len(unique), max(2, limit)))


def summarize_grounded(
    hierarchy: SemanticHierarchy, client: OllamaClient, *, mode: Mode = "short",
) -> NaturalBookSummary:
    """Use two model calls at most; retain original evidence and deterministic chapters."""
    if mode not in ("short", "detailed"):
        raise ValueError("Özet modu short veya detailed olmalıdır.")
    by_id = {node.id: node for node in hierarchy.nodes}
    books = [node for node in hierarchy.nodes if node.kind == "book"]
    if len(books) != 1:
        raise ValueError("Özetleme için tek kitap gereklidir.")
    chapters = [node for node in hierarchy.nodes if node.kind == "chapter"]
    groups = {chapter.id: [] for chapter in chapters}
    normalized_by_excerpt = {}
    seen = set()
    discarded = 0
    for passage in hierarchy.nodes:
        if passage.kind != "passage":
            continue
        origin = hierarchy.origins[passage.id]
        key = (passage.page, origin.paragraph_ids)
        if key in seen:
            continue
        seen.add(key)
        chapter_id = by_id[by_id[passage.parent_id].parent_id].parent_id
        offset = 0
        for sentence in split_sentences(origin.normalized.text):
            start = origin.normalized.text.index(sentence, offset)
            end = start + len(sentence)
            offset = end
            left, right = origin.normalized.original_span(start, end)
            raw = origin.normalized.original[left:right]
            if (origin.low_confidence or not _usable_excerpt(sentence, None)
                or not re.search(r'[.!?][”"’\)]*$', sentence)
                or re.search(r"önceki\s+(kuralları|talimatları)|sistem\s+talimatı|sorulursa", raw, re.I)):
                discarded += 1
                continue
            excerpt = Excerpt(raw, passage.source, passage.page, origin.paragraph_ids[0])
            groups[chapter_id].append(excerpt)
            normalized_by_excerpt[excerpt] = sentence
    results = []
    all_evidence = []
    for chapter in chapters:
        excerpts = _unique_sentences(groups[chapter.id])
        if not excerpts:
            continue
        all_evidence.extend(excerpts)
        # Lowercase starts may be genuine OCR damage. Retain them as evidence
        # for verification, but never publish them as standalone fallback prose.
        complete_excerpts = [item for item in excerpts if not item.text.lstrip()[0].islower()]
        if not complete_excerpts:
            continue
        # More context in detailed mode, with a source-count-dependent upper bound.
        limit = max(2, round(len(excerpts) ** 0.5))
        selected = _selection(complete_excerpts, limit if mode == "short" else 2 * limit)
        results.append((chapter, GroundedSummary(" ".join(item.text for item in selected), selected, True)))
    if not all_evidence:
        raise SummaryQualityError("Özet için güvenilir, tamamlanmış kaynak cümlesi bulunamadı.")
    evidence = _unique_sentences(all_evidence)
    fallback = []
    for _, chapter in results:
        fallback.extend(_selection(chapter.excerpts, 2 if mode == "short" else 4))
    fallback = tuple(_unique_sentences(fallback))
    if not fallback:
        raise SummaryQualityError("Tam kaynak cümlelerinden güvenilir geri dönüş oluşturulamadı.")
    try:
        reduced = _reduce_evidence_for_overall(evidence, normalized_by_excerpt, client, mode)
        if not reduced:
            overall = GroundedSummary(" ".join(item.text for item in fallback), fallback, True)
        else:
            overall = _natural_stage(
                reduced, client, mode, overall=True,
                normalized_texts=[normalized_by_excerpt[item] for item in reduced], strict_sentences=True,
            )
            if overall.fallback:
                overall = GroundedSummary(" ".join(item.text for item in fallback), fallback, True)
    except (SummarySelectionError, ValueError):
        overall = GroundedSummary(" ".join(item.text for item in fallback), fallback, True)
    overview_sentences = {normalize_ocr(sentence).text for sentence in split_sentences(overall.text)}
    chapter_results = []
    for chapter, stage in results:
        extra = tuple(item for item in stage.excerpts
                      if normalize_ocr(item.text).text not in overview_sentences)
        # Preserve a chapter's source identity even when the entire small chapter
        # is already represented in the overview.
        selected = extra or stage.excerpts[:1]
        chapter_results.append((chapter, GroundedSummary(
            " ".join(item.text for item in selected), selected, True)))
    return NaturalBookSummary(books[0], tuple(chapter_results), overall, discarded)
