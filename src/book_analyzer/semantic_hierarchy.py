"""Experimental layout normalization and sentence passages with original-source sidecars."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable, Collection
from uuid import UUID, uuid5

from .chunking import chunk_sentences
from .hierarchical_rag import Node, build_hierarchy
from .text_processing import NormalizedText, normalize_ocr


@dataclass(frozen=True)
class PassageSource:
    """Normalized passage ranges and all contributing original layout lines."""

    document_id: str
    normalized: NormalizedText
    start: int
    end: int
    line_ids: tuple[str, ...]
    line_ranges: tuple[tuple[str, int, int], ...]
    paragraph_ids: tuple[str, ...]
    complete: bool
    low_confidence: bool

    @property
    def original_text(self) -> str:
        left, right = self.normalized.original_span(self.start, self.end)
        return self.normalized.original[left:right]


@dataclass(frozen=True)
class SemanticHierarchy:
    """Production-compatible nodes plus explicit normalization provenance."""

    nodes: tuple[Node, ...]
    origins: dict[str, PassageSource]


def build_semantic_hierarchy(
    source: str, layouts: dict[int, Path], document_id: str, token_count: Callable[[str], int],
    *, max_tokens: int = 128, overlap_sentences: int = 1, approved_joins: Collection[str] = (),
) -> SemanticHierarchy:
    """Merge only same-page/heading continuations and retain original line identities."""
    identity = UUID(document_id)
    source = source.strip()
    # Reuse the current book/chapter/heading recognizer. Original OCR nodes stay intact.
    baseline = build_hierarchy(source, layouts)
    nodes = [node for node in baseline if node.kind != "passage"]
    paragraphs = [node for node in baseline if node.kind == "paragraph"]
    raw_lines = {}
    for page, path in sorted(layouts.items()):
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        page_lines = []
        for bi, block in enumerate(payload["blocks"]):
            for pi, paragraph in enumerate(block["paragraphs"]):
                for li, line in enumerate(paragraph["lines"]):
                    if line["text"].strip() and line["heading_candidate"] is not True:
                        address = f"{page}:b{bi}:p{pi}:l{li}"
                        if "id" in line:
                            address += "|" + str(line["id"])
                        page_lines.append((address, line["text"]))
        raw_lines[page] = page_lines
    # build_hierarchy normalizes each nonempty line's spaces; locate those lines in order.
    cursors = {page: 0 for page in raw_lines}
    groups = []
    for paragraph in paragraphs:
        lines = []
        combined = ""
        while combined != paragraph.text:
            cursor = cursors[paragraph.page]
            if cursor >= len(raw_lines[paragraph.page]):
                raise ValueError("Layout ile paragraf kaynak eşleşmesi kurulamadı.")
            identifier, text = raw_lines[paragraph.page][cursor]
            cursors[paragraph.page] += 1
            lines.append((identifier, text))
            combined = " ".join(" ".join(value.split()) for _, value in lines)
            if not paragraph.text.startswith(combined):
                raise ValueError("Layout satır sırası paragrafla uyuşmuyor.")
        can_merge = bool(groups) and (
            groups[-1][0][-1].parent_id == paragraph.parent_id
            and groups[-1][0][-1].page == paragraph.page
            and not re.search(r'[.!?][”"’\)]*$', groups[-1][1][-1][1].strip())
            and lines[0][1].lstrip()[0].islower()
        )
        if can_merge:
            groups[-1][0].append(paragraph)
            groups[-1][1].extend(lines)
        else:
            groups.append(([paragraph], lines))
    origins = {}
    for group, lines in groups:
        original = "\n".join(text for _, text in lines)
        normalized = normalize_ocr(original, approved_joins=approved_joins)
        ranges = []
        offset = 0
        for identifier, text in lines:
            ranges.append((identifier, offset, offset + len(text)))
            offset += len(text) + 1
        for chunk in chunk_sentences(
            normalized.text, token_count, max_tokens=max_tokens, overlap_sentences=overlap_sentences,
        ):
            key = json.dumps([group[0].id, normalized.text, chunk.start, chunk.end,
                              max_tokens, overlap_sentences], ensure_ascii=False)
            identifier = str(uuid5(identity, key))
            left, right = normalized.original_span(chunk.start, chunk.end)
            touched = tuple(line_id for line_id, start, end in ranges if start < right and end > left)
            nodes.append(Node(identifier, group[0].id, "passage", chunk.text, source, group[0].page))
            origins[identifier] = PassageSource(
                document_id, normalized, chunk.start, chunk.end, touched, tuple(ranges),
                tuple(paragraph.id for paragraph in group), chunk.complete,
                any((paragraph.ocr_confidence is not None and paragraph.ocr_confidence < 50)
                    or any(score < 60 for _, _, score in paragraph.ocr_spans) for paragraph in group),
            )
    return SemanticHierarchy(tuple(nodes), origins)
