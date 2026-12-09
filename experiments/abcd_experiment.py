"""Run the unified A/B/C/D (raw/processed x flat/hierarchical) Turkish pilot experiment."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
from collections import defaultdict
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from uuid import NAMESPACE_DNS, uuid5

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from book_analyzer.chunking import chunk_page
from book_analyzer.embeddings import E5Embedder, MODEL_NAME
from book_analyzer.grounded_summary import summarize_grounded
from book_analyzer.hierarchical_rag import (
    DEFAULT_HEADING,
    HierarchicalResult,
    HierarchicalRetriever,
    Node,
    build_hierarchy,
)
from book_analyzer.layout import analyze_page
from book_analyzer.llm import MODEL as OLLAMA_MODEL
from book_analyzer.llm import ChatResult, OllamaClient
from book_analyzer.metrics import (
    levenshtein_distance,
    normalize_text,
    rouge_scores,
)
from book_analyzer.ocr import BASELINE_PSM, SINGLE_COLUMN_PSM
from book_analyzer.qa import INSUFFICIENT, QA_CONTEXT_LIMIT, answer_question
from book_analyzer.quality_ocr import analyze_quality_page
from book_analyzer.retrieval import LocalRetriever
from book_analyzer.semantic_hierarchy import build_semantic_hierarchy
from book_analyzer.summarization import summarize_book
from experiments.pilot_dataset import (
    BOOK_TITLE,
    PILOT_PAGES,
    PILOT_QUESTIONS,
    REFERENCE_SUMMARIES,
    PilotPage,
    PilotQuestion,
    build_pilot_images,
    fold_turkish,
)

CONDITIONS = (
    ("A_raw_flat", "raw", "flat"),
    ("B_processed_flat", "processed", "flat"),
    ("C_raw_hierarchical", "raw", "hierarchical"),
    ("D_processed_hierarchical", "processed", "hierarchical"),
)


class MeasuredOllamaClient(OllamaClient):
    """Record token counts and wall-clock duration for every Ollama request."""

    def __init__(self, *, context_limit: int | None = QA_CONTEXT_LIMIT, timeout: float = 120.0) -> None:
        super().__init__(timeout=timeout, context_limit=context_limit)
        self.calls: list[dict] = []

    def chat_with_usage(self, system: str, prompt: str, *, schema: dict) -> ChatResult:
        started = perf_counter()
        result = super().chat_with_usage(system, prompt, schema=schema)
        self.calls.append(
            {
                "seconds": perf_counter() - started,
                "prompt_tokens": result.prompt_tokens,
                "output_tokens": result.output_tokens,
            }
        )
        return result


class FlatToQAAdapter:
    """Adapt LocalRetriever to HierarchicalRetriever's search interface under an equal word budget."""

    def __init__(self, retriever: LocalRetriever) -> None:
        self._retriever = retriever

    def search(self, query: str, *, top_k: int = 3, context_words: int = 120) -> list[HierarchicalResult]:
        if context_words < 1:
            raise ValueError("Bağlam sözcük sınırı pozitif olmalıdır.")
        raw_hits = self._retriever.search(query, top_k=max(top_k * 3, top_k))
        results: list[HierarchicalResult] = []
        seen_pages: set[tuple[str, int]] = set()
        remaining = context_words
        for item in raw_hits:
            if remaining <= 0 or len(results) >= top_k:
                break
            page_key = (item.chunk.source, item.chunk.page)
            if page_key in seen_pages:
                continue
            words = item.chunk.text.split()
            if not words:
                continue
            clipped = " ".join(words[:remaining])
            seen_pages.add(page_key)
            remaining -= len(clipped.split())
            passage = Node(
                id=f"flat:{item.chunk.source}:{item.chunk.page}:{item.chunk.index}",
                parent_id="flat-root",
                kind="passage",
                text=item.chunk.text,
                source=item.chunk.source,
                page=item.chunk.page,
            )
            heading = Node(
                id="flat-heading",
                parent_id="flat-chapter",
                kind="heading",
                text=DEFAULT_HEADING,
                source=item.chunk.source,
                page=item.chunk.page,
            )
            results.append(HierarchicalResult(passage, heading, item.similarity, clipped))
        return results


def _layout_plain_text(layout_path: Path) -> str:
    data = json.loads(layout_path.read_text(encoding="utf-8-sig"))
    lines = [
        " ".join(line["text"].split())
        for block in data.get("blocks", [])
        for paragraph in block.get("paragraphs", [])
        for line in paragraph.get("lines", [])
        if line.get("text", "").strip()
    ]
    return " ".join(lines)


def _layout_heading_count(layout_path: Path) -> int:
    data = json.loads(layout_path.read_text(encoding="utf-8-sig"))
    return sum(
        1
        for block in data.get("blocks", [])
        for paragraph in block.get("paragraphs", [])
        for line in paragraph.get("lines", [])
        if line.get("heading_candidate") is True
    )


def _run_ocr_arm(
    arm: str,
    images: dict[int, Path],
    work_dir: Path,
) -> tuple[dict[int, Path], list[dict]]:
    """Run raw or quality-selected OCR across all 12 pilot pages and measure CER/WER."""
    arm_dir = work_dir / f"ocr_{arm}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    layouts: dict[int, Path] = {}
    rows: list[dict] = []
    for page in PILOT_PAGES:
        image_path = images[page.page]
        expected_layout = (
            arm_dir / f"{image_path.stem}_layout.json"
            if arm == "raw"
            else arm_dir / f"{image_path.stem}_auto_quality_layout.json"
        )
        started = perf_counter()
        if not expected_layout.exists():
            if arm == "raw":
                layout_path = analyze_page(image_path, arm_dir)["json"]
            else:
                analyze_quality_page(image_path, arm_dir)
                layout_path = expected_layout
        else:
            layout_path = expected_layout
        elapsed_ms = (perf_counter() - started) * 1000.0
        layouts[page.page] = layout_path
        ocr_text = normalize_text(_layout_plain_text(layout_path))
        ref_text = normalize_text(page.reference_text)
        ref_words = ref_text.split()
        char_edits = levenshtein_distance(ref_text, ocr_text)
        word_edits = levenshtein_distance(ref_words, ocr_text.split())
        rows.append(
            {
                "arm": arm,
                "psm": BASELINE_PSM if arm == "raw" else SINGLE_COLUMN_PSM,
                "page": page.page,
                "condition": page.condition,
                "heading_candidates": _layout_heading_count(layout_path),
                "reference_chars": len(ref_text),
                "reference_words": len(ref_words),
                "char_edits": char_edits,
                "word_edits": word_edits,
                "cer": char_edits / len(ref_text),
                "wer": word_edits / len(ref_words),
                "elapsed_ms": elapsed_ms,
            }
        )
    return layouts, rows


def _build_condition_retriever(
    condition_name: str,
    structure: str,
    layouts: dict[int, Path],
    work_dir: Path,
    embedder: E5Embedder,
) -> tuple[HierarchicalRetriever | FlatToQAAdapter, list[Node] | None, float]:
    """Index all 12 pages once per condition under identical chunk size (32) and overlap (6)."""
    index_dir = work_dir / "indices" / condition_name
    index_dir.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    if structure == "flat":
        chunks = []
        for page_num, layout_path in sorted(layouts.items()):
            text = _layout_plain_text(layout_path)
            if text:
                chunks.extend(chunk_page(text, BOOK_TITLE, page_num, size=32, overlap=6))
        local_ret = LocalRetriever(index_dir, embedder)
        local_ret.index(chunks)
        return FlatToQAAdapter(local_ret), None, perf_counter() - started

    nodes = build_hierarchy(BOOK_TITLE, layouts, size=32, overlap=6)
    hier_ret = HierarchicalRetriever(index_dir, embedder)
    hier_ret.index(nodes)
    return hier_ret, nodes, perf_counter() - started


def _evaluate_retrieval(
    condition_name: str,
    retriever: HierarchicalRetriever | FlatToQAAdapter,
) -> dict:
    """Measure Recall@1, Recall@3, MRR, Evidence Coverage, and latency on the 18 answerable questions."""
    answerable = [q for q in PILOT_QUESTIONS if q.answerable]
    r1_list: list[float] = []
    r3_list: list[float] = []
    mrr_list: list[float] = []
    cov_list: list[float] = []
    ctx_words_list: list[int] = []
    latencies: list[float] = []

    for q in answerable:
        started = perf_counter()
        hits = retriever.search(q.question, top_k=3, context_words=120)
        latencies.append((perf_counter() - started) * 1000.0)
        ranked_pages = list(dict.fromkeys(h.passage.page for h in hits if h.passage.page is not None))
        relevant = set(q.expected_pages)
        top1_hits = [p for p in ranked_pages[:1] if p in relevant]
        top3_hits = [i for i, p in enumerate(ranked_pages[:3], 1) if p in relevant]
        r1_list.append(len(top1_hits) / len(relevant))
        r3_list.append(len(top3_hits) / len(relevant))
        mrr_list.append(1.0 / top3_hits[0] if top3_hits else 0.0)

        joined_ctx = fold_turkish(" ".join(h.context for h in hits))
        ev_folded = fold_turkish(q.expected_evidence)
        has_ev = ev_folded in joined_ctx or all(fold_turkish(kw) in joined_ctx for kw in q.expected_keywords)
        cov_list.append(1.0 if has_ev else 0.0)
        ctx_words_list.append(sum(len(h.context.split()) for h in hits))

    return {
        "condition": condition_name,
        "questions": len(answerable),
        "recall_at_1": mean(r1_list),
        "recall_at_3": mean(r3_list),
        "mrr": mean(mrr_list),
        "evidence_coverage": mean(cov_list),
        "mean_context_words": mean(ctx_words_list),
        "median_retrieval_ms": median(latencies),
        "mean_retrieval_ms": mean(latencies),
    }


def _score_qa_row(question: PilotQuestion, row: dict) -> dict:
    """Score one QA response deterministically against its expected page and keywords."""
    if row["error"]:
        return {
            "id": question.id,
            "condition": row["condition"],
            "answerable": question.answerable,
            "answer_correct": False,
            "source_correct": False,
            "correct_rejection": False,
            "false_rejection": False,
            "unsupported_answer": False,
            "error": True,
            "seconds": row["seconds"],
            "prompt_tokens": 0,
            "output_tokens": 0,
        }
    text = row["text"]
    citations = row["citations"]
    rejected = text.strip() == INSUFFICIENT
    cited_pages = {item["page"] for item in citations}
    combined_folded = fold_turkish(text + " " + " ".join(item["quote"] for item in citations))
    has_keywords = all(fold_turkish(kw) in combined_folded for kw in question.expected_keywords)
    source_ok = bool(set(question.expected_pages) & cited_pages) if question.answerable else False

    if question.answerable:
        answer_ok = (not rejected) and source_ok and has_keywords
        corr_rej = False
        false_rej = rejected
        unsupported = (not rejected) and (not answer_ok)
    else:
        answer_ok = rejected
        corr_rej = rejected
        false_rej = False
        unsupported = not rejected

    calls = row.get("calls") or []
    p_tok = sum(c["prompt_tokens"] for c in calls if isinstance(c.get("prompt_tokens"), int))
    o_tok = sum(c["output_tokens"] for c in calls if isinstance(c.get("output_tokens"), int))
    return {
        "id": question.id,
        "condition": row["condition"],
        "answerable": question.answerable,
        "answer_correct": answer_ok,
        "source_correct": source_ok,
        "correct_rejection": corr_rej,
        "false_rejection": false_rej,
        "unsupported_answer": unsupported,
        "error": False,
        "seconds": row["seconds"],
        "prompt_tokens": p_tok,
        "output_tokens": o_tok,
    }


def _run_qa(
    conditions_map: dict[str, HierarchicalRetriever | FlatToQAAdapter],
    output_dir: Path,
    *,
    resume: bool,
) -> list[dict]:
    """Run strict-grounding QA across A, B, C, D and all 24 questions with line-level resume."""
    jsonl_path = output_dir / "qa_responses.jsonl"
    existing: dict[tuple[str, str], dict] = {}
    if resume and jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[(rec["condition"], rec["id"])] = rec

    mode = "a" if (resume and jsonl_path.exists()) else "w"
    ordered_rows: list[dict] = []
    with jsonl_path.open(mode, encoding="utf-8") as stream:
        for cond_name, _, _ in CONDITIONS:
            retriever = conditions_map[cond_name]
            for question in PILOT_QUESTIONS:
                key = (cond_name, question.id)
                if key in existing:
                    ordered_rows.append(existing[key])
                    continue
                client = MeasuredOllamaClient(context_limit=QA_CONTEXT_LIMIT, timeout=120.0)
                started = perf_counter()
                row: dict = {
                    "condition": cond_name,
                    "id": question.id,
                    "category": question.category,
                    "answerable": question.answerable,
                    "question": question.question,
                    "error": "",
                }
                try:
                    ans = answer_question(
                        question.question,
                        retriever,
                        client,
                        top_k=3,
                        context_words=120,
                        strict_grounding=True,
                    )
                    row["text"] = ans.text
                    row["citations"] = [asdict(c) for c in ans.citations]
                except Exception as exc:  # noqa: BLE001
                    row["text"] = ""
                    row["citations"] = []
                    row["error"] = str(exc)
                row["seconds"] = perf_counter() - started
                row["calls"] = client.calls
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                ordered_rows.append(row)
                print(
                    f"[QA] {cond_name} {question.id} ({'ANS' if question.answerable else 'UNANS'}): "
                    f"{row['seconds']:.2f}s err={bool(row['error'])}",
                    flush=True,
                )
    return ordered_rows


def _run_summaries(
    layouts_by_arm: dict[str, dict[int, Path]],
    nodes_by_cond: dict[str, list[Node] | None],
) -> list[dict]:
    """Run extractive and grounded summaries on C (raw) and D (processed) and score ROUGE-1/2/L."""
    rows: list[dict] = []
    for cond_name, arm in (("C_raw_hierarchical", "raw"), ("D_processed_hierarchical", "processed")):
        nodes = nodes_by_cond[cond_name]
        assert nodes is not None
        layouts = layouts_by_arm[arm]
        sem_hierarchy = build_semantic_hierarchy(
            BOOK_TITLE,
            layouts,
            str(uuid5(NAMESPACE_DNS, f"{BOOK_TITLE}:{arm}")),
            lambda text: len(text.encode("utf-8")),
            max_tokens=4000,
            overlap_sentences=0,
        )
        for strategy in ("extractive", "grounded"):
            for mode in ("short", "detailed"):
                client = MeasuredOllamaClient(context_limit=8192, timeout=180.0)
                started = perf_counter()
                error_msg = ""
                summary_text = ""
                fallback_used = None
                try:
                    if strategy == "extractive":
                        res = summarize_book(nodes, client, mode=mode)
                        summary_text = " ".join(ex.text for ex in res.excerpts)
                    else:
                        res_g = summarize_grounded(sem_hierarchy, client, mode=mode)
                        summary_text = res_g.overall.text
                        fallback_used = res_g.overall.fallback
                except Exception as exc:  # noqa: BLE001
                    error_msg = str(exc)
                elapsed = perf_counter() - started
                scores = (
                    rouge_scores(REFERENCE_SUMMARIES[mode], summary_text)
                    if summary_text.strip()
                    else None
                )
                rows.append(
                    {
                        "condition": cond_name,
                        "arm": arm,
                        "strategy": strategy,
                        "mode": mode,
                        "fallback": fallback_used,
                        "words": len(summary_text.split()),
                        "rouge1_p": scores["rouge1"].precision if scores else 0.0,
                        "rouge1_r": scores["rouge1"].recall if scores else 0.0,
                        "rouge1_f1": scores["rouge1"].f1 if scores else 0.0,
                        "rouge2_p": scores["rouge2"].precision if scores else 0.0,
                        "rouge2_r": scores["rouge2"].recall if scores else 0.0,
                        "rouge2_f1": scores["rouge2"].f1 if scores else 0.0,
                        "rougeL_p": scores["rougeL"].precision if scores else 0.0,
                        "rougeL_r": scores["rougeL"].recall if scores else 0.0,
                        "rougeL_f1": scores["rougeL"].f1 if scores else 0.0,
                        "seconds": elapsed,
                        "model_calls": len(client.calls),
                        "error": error_msg,
                        "summary_text": summary_text,
                    }
                )
                print(
                    f"[SUMMARY] {cond_name} {strategy}/{mode}: {elapsed:.2f}s "
                    f"R1={rows[-1]['rouge1_f1']:.3f} R2={rows[-1]['rouge2_f1']:.3f} RL={rows[-1]['rougeL_f1']:.3f}",
                    flush=True,
                )
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _save_plot(abcd_rows: list[dict], summary_rows: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    labels = [r["condition"].replace("_", "\n") for r in abcd_rows]
    x = range(len(labels))

    # Panel 1: Retrieval R@3 & MRR
    axes[0].bar([i - 0.18 for i in x], [r["retrieval_recall_at_3"] for r in abcd_rows], width=0.35, label="Recall@3", color="#0284c7")
    axes[0].bar([i + 0.18 for i in x], [r["retrieval_mrr"] for r in abcd_rows], width=0.35, label="MRR", color="#0d9488")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_title("Retrieval (N=18)")
    axes[0].legend(fontsize=8)

    # Panel 2: QA Answer Accuracy & Correct Rejection
    axes[1].bar([i - 0.18 for i in x], [r["qa_answer_accuracy"] for r in abcd_rows], width=0.35, label="Ans Acc (N=18)", color="#7c3aed")
    axes[1].bar([i + 0.18 for i in x], [r["qa_correct_rejection"] for r in abcd_rows], width=0.35, label="Corr Rej (N=6)", color="#f59e0b")
    axes[1].set_ylim(0, 1.08)
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_title("QA Doğruluk & Ret (N=24)")
    axes[1].legend(fontsize=8)

    # Panel 3: Summary ROUGE-L F1 (C vs D)
    s_labels = [f"{r['arm']}\n{r['strategy']}\n{r['mode']}" for r in summary_rows]
    sx = range(len(s_labels))
    axes[2].bar(list(sx), [r["rougeL_f1"] for r in summary_rows], color="#be123c")
    axes[2].set_ylim(0, 1.0)
    axes[2].set_xticks(list(sx))
    axes[2].set_xticklabels(s_labels, fontsize=7)
    axes[2].set_title("Özetleme ROUGE-L F1")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_experiment(output_dir: Path, work_dir: Path, *, resume: bool) -> None:
    """Execute the full A/B/C/D pilot benchmark and write CSV/JSON/PNG outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    images = build_pilot_images(work_dir / "pages")
    raw_layouts, raw_ocr_rows = _run_ocr_arm("raw", images, work_dir)
    proc_layouts, proc_ocr_rows = _run_ocr_arm("processed", images, work_dir)
    all_ocr_rows = raw_ocr_rows + proc_ocr_rows

    ocr_summary = []
    for arm, group in (("raw", raw_ocr_rows), ("processed", proc_ocr_rows)):
        ocr_summary.append(
            {
                "arm": arm,
                "pages": len(group),
                "mean_cer": mean(r["cer"] for r in group),
                "mean_wer": mean(r["wer"] for r in group),
                "median_cer": median(r["cer"] for r in group),
                "median_wer": median(r["wer"] for r in group),
                "total_heading_candidates": sum(r["heading_candidates"] for r in group),
                "median_ocr_ms": median(r["elapsed_ms"] for r in group),
            }
        )

    ocr_by_cond = []
    grouped_cond: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in all_ocr_rows:
        grouped_cond[(row["arm"], row["condition"])].append(row)
    for (arm, cond), group in sorted(grouped_cond.items()):
        ocr_by_cond.append(
            {
                "arm": arm,
                "condition": cond,
                "pages": len(group),
                "mean_cer": mean(r["cer"] for r in group),
                "mean_wer": mean(r["wer"] for r in group),
                "median_ocr_ms": median(r["elapsed_ms"] for r in group),
            }
        )

    _write_csv(output_dir / "ocr_summary.csv", ocr_summary)
    _write_csv(output_dir / "ocr_by_condition.csv", ocr_by_cond)

    embedder = E5Embedder()
    layouts_by_arm = {"raw": raw_layouts, "processed": proc_layouts}
    retrievers: dict[str, HierarchicalRetriever | FlatToQAAdapter] = {}
    nodes_by_cond: dict[str, list[Node] | None] = {}
    retrieval_rows: list[dict] = []

    for cond_name, arm, structure in CONDITIONS:
        ret, nodes, idx_sec = _build_condition_retriever(
            cond_name, structure, layouts_by_arm[arm], work_dir, embedder
        )
        retrievers[cond_name] = ret
        nodes_by_cond[cond_name] = nodes
        metrics_row = _evaluate_retrieval(cond_name, ret)
        metrics_row["index_seconds"] = idx_sec
        retrieval_rows.append(metrics_row)
    _write_csv(output_dir / "retrieval_summary.csv", retrieval_rows)

    qa_raw_rows = _run_qa(retrievers, output_dir, resume=resume)
    q_by_id = {q.id: q for q in PILOT_QUESTIONS}
    qa_scored = [_score_qa_row(q_by_id[r["id"]], r) for r in qa_raw_rows]
    _write_csv(output_dir / "qa_measurements.csv", qa_scored)

    qa_summary: list[dict] = []
    for cond_name, _, _ in CONDITIONS:
        group = [r for r in qa_scored if r["condition"] == cond_name]
        ans_grp = [r for r in group if r["answerable"]]
        unans_grp = [r for r in group if not r["answerable"]]
        qa_summary.append(
            {
                "condition": cond_name,
                "questions": len(group),
                "answerable": len(ans_grp),
                "unanswerable": len(unans_grp),
                "answer_accuracy": mean(float(r["answer_correct"]) for r in ans_grp),
                "source_accuracy": mean(float(r["source_correct"]) for r in ans_grp),
                "false_rejection_rate": mean(float(r["false_rejection"]) for r in ans_grp),
                "correct_rejection_rate": mean(float(r["correct_rejection"]) for r in unans_grp),
                "unsupported_answer_rate": mean(float(r["unsupported_answer"]) for r in unans_grp),
                "error_count": sum(1 for r in group if r["error"]),
                "mean_seconds": mean(r["seconds"] for r in group),
                "median_seconds": median(r["seconds"] for r in group),
                "mean_prompt_tokens": mean(r["prompt_tokens"] for r in group),
                "mean_output_tokens": mean(r["output_tokens"] for r in group),
            }
        )
    _write_csv(output_dir / "qa_summary.csv", qa_summary)

    summary_rows = _run_summaries(layouts_by_arm, nodes_by_cond)
    _write_csv(
        output_dir / "summary_rouge.csv",
        [{k: v for k, v in row.items() if k != "summary_text"} for row in summary_rows],
    )
    (output_dir / "summaries.json").write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    ocr_by_arm = {r["arm"]: r for r in ocr_summary}
    ret_by_cond = {r["condition"]: r for r in retrieval_rows}
    qa_by_cond = {r["condition"]: r for r in qa_summary}
    abcd_summary = []
    for cond_name, arm, structure in CONDITIONS:
        o = ocr_by_arm[arm]
        rt = ret_by_cond[cond_name]
        qa = qa_by_cond[cond_name]
        abcd_summary.append(
            {
                "condition": cond_name,
                "ocr_arm": arm,
                "structure": structure,
                "ocr_mean_cer": o["mean_cer"],
                "ocr_mean_wer": o["mean_wer"],
                "retrieval_recall_at_3": rt["recall_at_3"],
                "retrieval_mrr": rt["mrr"],
                "retrieval_evidence_cov": rt["evidence_coverage"],
                "qa_answer_accuracy": qa["answer_accuracy"],
                "qa_source_accuracy": qa["source_accuracy"],
                "qa_correct_rejection": qa["correct_rejection_rate"],
                "qa_false_rejection": qa["false_rejection_rate"],
                "qa_median_seconds": qa["median_seconds"],
            }
        )
    _write_csv(output_dir / "abcd_summary.csv", abcd_summary)
    _save_plot(abcd_summary, summary_rows, output_dir / "abcd_comparison.png")

    protocol = {
        "dataset": f"Synthetic Turkish Pilot Book ({BOOK_TITLE})",
        "pages": len(PILOT_PAGES),
        "questions": len(PILOT_QUESTIONS),
        "answerable_questions": sum(1 for q in PILOT_QUESTIONS if q.answerable),
        "unanswerable_questions": sum(1 for q in PILOT_QUESTIONS if not q.answerable),
        "ocr_engine": "Tesseract 5.5.3 (tur)",
        "embedding_model": MODEL_NAME,
        "llm_model": OLLAMA_MODEL,
        "chunk_size": 32,
        "chunk_overlap": 6,
        "top_k": 3,
        "context_words": 120,
        "strict_grounding": True,
        "python": platform.python_version(),
        "packages": {
            "chromadb": version("chromadb"),
            "sentence_transformers": version("sentence-transformers"),
            "opencv": version("opencv-python-headless"),
        },
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", ""),
    }
    (output_dir / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Birleşik A/B/C/D pilot deneyini çalıştır.")
    parser.add_argument("--output", type=Path, default=Path("results/abcd_pilot"))
    parser.add_argument("--work-dir", type=Path, default=Path("data/processed/abcd_pilot_work"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_experiment(args.output, args.work_dir, resume=args.resume)


if __name__ == "__main__":
    main()
