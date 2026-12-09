"""Benchmark local vs EVREN retrieval/rerank and Ollama vs NVIDIA NIM QA on synthetic Turkish sets."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from book_analyzer.embeddings import E5Embedder, MODEL_NAME as E5_MODEL_NAME
from book_analyzer.evren import (
    DEFAULT_EMBEDDING_MODEL as EVREN_EMBED_MODEL,
    DEFAULT_RERANK_MODEL as EVREN_RERANK_MODEL,
    EvrenEmbedder,
    EvrenError,
    EvrenReranker,
    ensure_evren_terms_accepted,
)
from book_analyzer.hierarchical_rag import HierarchicalResult, HierarchicalRetriever, build_hierarchy
from book_analyzer.llm import (
    MODEL as OLLAMA_MODEL,
    NVIDIA_MODEL,
    NvidiaNimClient,
    OllamaClient,
    OllamaError,
)
from book_analyzer.qa import INSUFFICIENT, QA_CONTEXT_LIMIT, answer_question
from book_analyzer.rerank_retrieval import RerankedHierarchicalRetriever
from experiments.rag_benchmark import ranked_metrics

RETRIEVAL_DATASET_PATH = Path("results/rag_comparison_13_3/dataset.json")
QA_HELD_OUT_PATH = Path("results/qa_13_5/dataset.json")
QA_INDEPENDENT_PATH = Path("results/qa_13_5_1/independent.json")

TOP_K = 3
CANDIDATE_K = 10
CONTEXT_WORDS = 120
CHUNK_SIZE = 32
CHUNK_OVERLAP = 6
MATCHED_QA_SUBSET_IDS = ("q01", "q02", "q03", "q04", "q09", "q10", "q11", "q12")

# Deterministic Turkish stem groups derived strictly from the labeled ground-truth facts
# in results/qa_13_5/dataset.json and results/qa_13_5_1/independent.json.
# Each page maps to a list of required concepts; each concept is satisfied if any synonym/stem matches.
EXPECTED_FACT_STEMS: dict[str, dict[str, tuple[tuple[str, ...], ...]]] = {
    "q01": {"1": (("keten",), ("lif",))},
    "q02": {"1": (("keten",), ("lif",))},
    "q03": {"1": (("keten",), ("lif",))},
    "q04": {"2": (("golge", "gunes"),)},
    "q05": {"1": (("keten",), ("lif",)), "3": (("aksam",), ("yedi", "7", "19"))},
    "q06": {"1": (("pamuk",), ("ip",))},
    "q07": {"1": (("mavi",), ("kagit",)), "2": (("led",),)},
    "q08": {"3": (("teneke",), ("kutu",))},
    "i1": {"1": (("dolu",),)},
    "i2": {"1": (("karton",),), "2": (("sali",),)},
}

_TR_FOLD = str.maketrans({
    "İ": "i",
    "I": "i",
    "ı": "i",
    "Ç": "c",
    "ç": "c",
    "Ğ": "g",
    "ğ": "g",
    "Ö": "o",
    "ö": "o",
    "Ş": "s",
    "ş": "s",
    "Ü": "u",
    "ü": "u",
    "Â": "a",
    "â": "a",
    "Î": "i",
    "î": "i",
    "Û": "u",
    "û": "u",
})


def fold_turkish(text: str) -> str:
    """Fold Turkish casing and diacritics for stem-based answer verification."""
    return " ".join(text.translate(_TR_FOLD).lower().split())


class TimedRetriever:
    """Measure retrieval and rerank latency per search call without altering results."""

    def __init__(self, inner: HierarchicalRetriever | RerankedHierarchicalRetriever) -> None:
        self._inner = inner
        self.calls: list[dict[str, float]] = []

    def search(
        self,
        query: str,
        *,
        top_k: int = TOP_K,
        context_words: int = CONTEXT_WORDS,
    ) -> list[HierarchicalResult]:
        started = perf_counter()
        hits = self._inner.search(query, top_k=top_k, context_words=context_words)
        total_ms = (perf_counter() - started) * 1000.0
        rerank_ms = float(getattr(self._inner, "last_rerank_ms", 0.0))
        base_ms = float(getattr(self._inner, "last_base_retrieval_ms", total_ms))
        self.calls.append({
            "retrieval_ms": total_ms,
            "base_retrieval_ms": base_ms,
            "rerank_ms": rerank_ms,
        })
        return hits


class MeasuredLLM:
    """Wrap any OllamaClient or NvidiaNimClient and log latency, tokens, and payloads."""

    def __init__(self, client: OllamaClient | NvidiaNimClient) -> None:
        self._client = client
        self.calls: list[dict[str, Any]] = []

    def chat(self, system: str, prompt: str, *, schema: dict) -> str:
        started = perf_counter()
        call: dict[str, Any] = {"input": json.loads(prompt)}
        self.calls.append(call)
        try:
            result = self._client.chat_with_usage(system, prompt, schema=schema)
            call["content"] = result.content
            call["prompt_tokens"] = result.prompt_tokens
            call["output_tokens"] = result.output_tokens
            return result.content
        finally:
            call["seconds"] = perf_counter() - started


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _build_retrieval_nodes(pages: list[dict[str, Any]], layout_dir: Path) -> list[Any]:
    """Build hierarchical nodes for all synthetic documents in the retrieval dataset."""
    layout_dir.mkdir(parents=True, exist_ok=True)
    by_source: dict[str, list[dict[str, Any]]] = {}
    for page in pages:
        by_source.setdefault(page["source"], []).append(page)

    nodes = []
    counter = 0
    for source, source_pages in by_source.items():
        layouts: dict[int, Path] = {}
        for page in source_pages:
            heading_lines = [
                {"text": page["chapter"], "heading_candidate": True},
                {"text": page["heading"], "heading_candidate": True},
            ]
            paragraphs = [{"lines": heading_lines}] + [
                {"lines": [{"text": text, "heading_candidate": False}]}
                for text in page["paragraphs"]
            ]
            layout_path = layout_dir / f"layout_{counter:03}.json"
            counter += 1
            layout_path.write_text(
                json.dumps({"blocks": [{"paragraphs": paragraphs}]}, ensure_ascii=False),
                encoding="utf-8",
            )
            layouts[int(page["page"])] = layout_path
        nodes.extend(build_hierarchy(source, layouts, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP))
    return nodes


def run_retrieval_benchmark(
    output: Path,
    local_embedder: E5Embedder,
    evren_embedder: EvrenEmbedder,
    evren_reranker: EvrenReranker,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compare R1 (Local E5), R2 (EVREN embed), and R3 (EVREN embed+rerank) on N=21 synthetic queries."""
    data = json.loads(RETRIEVAL_DATASET_PATH.read_text(encoding="utf-8"))
    pages: list[dict[str, Any]] = data["pages"]
    questions: list[dict[str, Any]] = data["questions"]

    measurements: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    with TemporaryDirectory(ignore_cleanup_errors=True) as staging_str:
        staging = Path(staging_str)
        nodes = _build_retrieval_nodes(pages, staging / "layouts")
        passage_count = sum(1 for node in nodes if node.kind == "passage")

        # Build R1 (Local E5) index
        t0 = perf_counter()
        r1_retriever = HierarchicalRetriever(staging / "idx_e5", local_embedder)
        r1_retriever.index(nodes)
        r1_index_s = perf_counter() - t0
        # Warm up local E5 query path once (unrecorded)
        r1_retriever.search(questions[0]["question"], top_k=TOP_K, context_words=CONTEXT_WORDS)

        # Build R2/R3 (EVREN) index once — indexing is identical for R2 and R3
        t1 = perf_counter()
        r2_retriever = HierarchicalRetriever(staging / "idx_evren", evren_embedder)
        r2_retriever.index(nodes)
        r2_index_s = perf_counter() - t1

        r3_retriever = RerankedHierarchicalRetriever(
            r2_retriever, evren_reranker, candidate_k=CANDIDATE_K
        )

        configs = [
            ("R1_local_e5", E5_MODEL_NAME, "none", r1_retriever, r1_index_s),
            ("R2_evren_embed", EVREN_EMBED_MODEL, "none", r2_retriever, r2_index_s),
            ("R3_evren_embed_rerank", EVREN_EMBED_MODEL, EVREN_RERANK_MODEL, r3_retriever, r2_index_s),
        ]

        for method_name, embed_label, rerank_label, retriever, index_time_s in configs:
            method_rows: list[dict[str, Any]] = []
            for item in questions:
                relevant = {(a["source"], int(a["page"])) for a in item["answers"]}
                started = perf_counter()
                error = ""
                hits: list[HierarchicalResult] = []
                try:
                    hits = retriever.search(
                        item["question"], top_k=TOP_K, context_words=CONTEXT_WORDS
                    )
                except (EvrenError, RuntimeError, ValueError) as exc:
                    error = str(exc)
                retrieval_ms = (perf_counter() - started) * 1000.0
                rerank_ms = float(getattr(retriever, "last_rerank_ms", 0.0)) if not error else 0.0
                base_ms = (
                    float(getattr(retriever, "last_base_retrieval_ms", retrieval_ms))
                    if not error
                    else 0.0
                )

                if error:
                    r_at_1 = r_at_3 = mrr = coverage = 0.0
                else:
                    ranked = [(h.passage.source, int(h.passage.page)) for h in hits if h.passage.page is not None]
                    r_at_1 = ranked_metrics(ranked, relevant, 1)["recall"]
                    r_at_3_metrics = ranked_metrics(ranked, relevant, TOP_K)
                    r_at_3 = r_at_3_metrics["recall"]
                    mrr = r_at_3_metrics["mrr"]
                    coverage = sum(
                        any(
                            h.passage.source == a["source"]
                            and h.passage.page == int(a["page"])
                            and a["quote"] in h.context
                            for h in hits
                        )
                        for a in item["answers"]
                    ) / len(item["answers"])

                row = {
                    "method": method_name,
                    "embedder": embed_label,
                    "reranker": rerank_label,
                    "question_id": item["id"],
                    "kind": item["kind"],
                    "recall_at_1": r_at_1,
                    "recall_at_3": r_at_3,
                    "mrr": mrr,
                    "evidence_coverage": coverage,
                    "retrieval_ms": retrieval_ms,
                    "base_retrieval_ms": base_ms,
                    "rerank_ms": rerank_ms,
                    "error": error,
                }
                method_rows.append(row)
                measurements.append(row)

            ok_rows = [r for r in method_rows if not r["error"]]
            summaries.append({
                "method": method_name,
                "embedder": embed_label,
                "reranker": rerank_label,
                "questions": len(method_rows),
                "passages": passage_count,
                "errors": len(method_rows) - len(ok_rows),
                "recall_at_1": mean(r["recall_at_1"] for r in method_rows),
                "recall_at_3": mean(r["recall_at_3"] for r in method_rows),
                "mrr": mean(r["mrr"] for r in method_rows),
                "evidence_coverage": mean(r["evidence_coverage"] for r in method_rows),
                "index_time_s": index_time_s,
                "mean_retrieval_ms": mean(r["retrieval_ms"] for r in ok_rows) if ok_rows else None,
                "median_retrieval_ms": median(r["retrieval_ms"] for r in ok_rows) if ok_rows else None,
                "mean_rerank_ms": mean(r["rerank_ms"] for r in ok_rows) if ok_rows else None,
                "median_rerank_ms": median(r["rerank_ms"] for r in ok_rows) if ok_rows else None,
            })
            print(
                f"[Retrieval] {method_name}: R@1={summaries[-1]['recall_at_1']:.3f} "
                f"R@3={summaries[-1]['recall_at_3']:.3f} MRR={summaries[-1]['mrr']:.3f} "
                f"Cov={summaries[-1]['evidence_coverage']:.3f} "
                f"Index={index_time_s:.2f}s Med={summaries[-1]['median_retrieval_ms']:.1f}ms",
                flush=True,
            )

    _write_csv(output / "retrieval_measurements.csv", measurements)
    _write_csv(output / "retrieval_comparison.csv", summaries)
    meta = {
        "dataset": str(RETRIEVAL_DATASET_PATH),
        "documents": len({p["source"] for p in pages}),
        "pages": len(pages),
        "questions": len(questions),
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
        "context_words": CONTEXT_WORDS,
        "notes": "R3 reuses R2's EVREN vector index (indexing is identical; reranking occurs at query time).",
    }
    return summaries, meta


def _build_qa_corpus(
    staging: Path,
    embedder: E5Embedder | EvrenEmbedder,
    reranker: EvrenReranker | None,
    prefix: str,
) -> tuple[dict[str, HierarchicalRetriever | RerankedHierarchicalRetriever], list[dict[str, Any]], float]:
    """Build synthetic QA indices: one shared 2-book index (6 pages) + 6 isolated independent indices."""
    held_out = json.loads(QA_HELD_OUT_PATH.read_text(encoding="utf-8"))
    independent = json.loads(QA_INDEPENDENT_PATH.read_text(encoding="utf-8"))

    t0 = perf_counter()
    # Shared index across both synthetic books in qa_13_5 (6 pages total -> tests multi-book retrieval)
    shared_nodes = []
    shared_layout_dir = staging / f"{prefix}_shared_layouts"
    shared_layout_dir.mkdir(parents=True, exist_ok=True)
    for book_idx, (source, pages) in enumerate(held_out["books"].items()):
        layouts: dict[int, Path] = {}
        for page_num, (chapter, heading, text) in enumerate(pages, start=1):
            lines = [
                {"text": chapter, "heading_candidate": True},
                {"text": heading, "heading_candidate": True},
                {"text": text, "heading_candidate": False},
            ]
            layout_path = shared_layout_dir / f"b{book_idx}_p{page_num}.json"
            layout_path.write_text(
                json.dumps({"blocks": [{"paragraphs": [{"lines": lines}]}]}, ensure_ascii=False),
                encoding="utf-8",
            )
            layouts[page_num] = layout_path
        shared_nodes.extend(build_hierarchy(source, layouts, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP))

    shared_base = HierarchicalRetriever(staging / f"{prefix}_shared_idx", embedder)
    shared_base.index(shared_nodes)
    shared_retriever: HierarchicalRetriever | RerankedHierarchicalRetriever = (
        RerankedHierarchicalRetriever(shared_base, reranker, candidate_k=CANDIDATE_K)
        if reranker is not None
        else shared_base
    )

    retrievers: dict[str, HierarchicalRetriever | RerankedHierarchicalRetriever] = {}
    cases: list[dict[str, Any]] = []
    for question in held_out["questions"]:
        cases.append({**question, "split": "held_out"})
        retrievers[question["id"]] = shared_retriever

    # Independent cases (isolated per case to prevent semantic collision on "fidanlar" with q04)
    for case in independent:
        case_dir = staging / f"{prefix}_ind_{case['id']}"
        case_dir.mkdir(parents=True, exist_ok=True)
        layouts = {}
        for page_num, text in enumerate(case["pages"], start=1):
            lines = [
                {"text": "Gözlem", "heading_candidate": True},
                {"text": text, "heading_candidate": False},
            ]
            layout_path = case_dir / f"p{page_num}.json"
            layout_path.write_text(
                json.dumps({"blocks": [{"paragraphs": [{"lines": lines}]}]}, ensure_ascii=False),
                encoding="utf-8",
            )
            layouts[page_num] = layout_path
        nodes = build_hierarchy("Bağımsız Atölye Kaydı", layouts, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        base = HierarchicalRetriever(case_dir / "idx", embedder)
        base.index(nodes)
        retrievers[case["id"]] = (
            RerankedHierarchicalRetriever(base, reranker, candidate_k=CANDIDATE_K)
            if reranker is not None
            else base
        )
        cases.append({
            "id": case["id"],
            "source": "Bağımsız Atölye Kaydı",
            "category": case["category"],
            "question": case["question"],
            "facts": case["facts"],
            "split": "independent",
        })

    index_time_s = perf_counter() - t0
    return retrievers, cases, index_time_s


def _sum_optional(calls: list[dict[str, Any]], key: str) -> int | None:
    values = [call.get(key) for call in calls]
    if not values or not all(type(v) is int for v in values):
        return None
    return sum(values)


def score_qa_row(case: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """Programmatically score answer accuracy, source accuracy, rejections, and unsupported answers."""
    qid = case["id"]
    answerable = bool(case["facts"])
    has_error = bool(row["error"])
    text = (row.get("text") or "").strip()
    answered = not has_error and text not in ("", INSUFFICIENT)
    citations: list[dict[str, Any]] = row.get("citations") or []

    # Recover exact source records passed to the LLM to verify verbatim citations
    source_records: list[dict[str, Any]] = []
    for call in row.get("llm_calls") or []:
        for rec in call.get("input", {}).get("kaynaklar", []):
            source_records.append(rec)

    citations_verbatim = bool(citations) and all(
        bool(item.get("quote", "").strip())
        and any(item["quote"] in rec.get("metin", "") for rec in source_records)
        for item in citations
    )

    expected_pages = {(case["source"], str(page)) for page in case["facts"]}
    cited_pages = {(item.get("source"), str(item.get("page"))) for item in citations}

    if answerable:
        folded_answer = fold_turkish(text)
        stems_by_page = EXPECTED_FACT_STEMS[qid]
        fact_in_answer = all(
            all(any(stem in folded_answer for stem in stem_group) for stem_group in groups)
            for groups in stems_by_page.values()
        )
        required_pages_covered = expected_pages.issubset(cited_pages)
        exact_pages = cited_pages == expected_pages

        answer_correct = answered and fact_in_answer and citations_verbatim and required_pages_covered
        source_correct = answer_correct and exact_pages
        unsupported = answered and not answer_correct
        correct_rejection = False
        false_rejection = (not has_error) and (not answered)
    else:
        answer_correct = False
        source_correct = False
        unsupported = answered
        correct_rejection = (not has_error) and (not answered)
        false_rejection = False

    calls = row.get("llm_calls") or []
    return {
        "method": row["method"],
        "retrieval": row["retrieval"],
        "llm": row["llm"],
        "id": qid,
        "split": case["split"],
        "category": case["category"],
        "answerable": answerable,
        "answered": answered,
        "error_flag": has_error,
        "answer_correct": answer_correct,
        "source_correct": source_correct,
        "correct_rejection": correct_rejection,
        "false_rejection": false_rejection,
        "unsupported_answer": unsupported,
        "retrieval_ms": row["retrieval_ms"],
        "rerank_ms": row["rerank_ms"],
        "llm_s": row["llm_s"],
        "total_s": row["total_s"],
        "llm_calls": len(calls),
        "prompt_tokens": _sum_optional(calls, "prompt_tokens"),
        "output_tokens": _sum_optional(calls, "output_tokens"),
        "error": row["error"],
    }


def summarize_qa(rows: list[dict[str, Any]], index_time_s: float) -> dict[str, Any]:
    """Aggregate QA accuracy and speed metrics with explicit denominators."""
    total = len(rows)
    answerable = sum(1 for r in rows if r["answerable"])
    unanswerable = total - answerable
    answered = sum(1 for r in rows if r["answered"])
    errors = sum(1 for r in rows if r["error_flag"])
    prompt_vals = [r["prompt_tokens"] for r in rows if r["prompt_tokens"] is not None]
    output_vals = [r["output_tokens"] for r in rows if r["output_tokens"] is not None]
    return {
        "method": rows[0]["method"],
        "retrieval": rows[0]["retrieval"],
        "llm": rows[0]["llm"],
        "questions": total,
        "answerable": answerable,
        "unanswerable": unanswerable,
        "answered": answered,
        "errors": errors,
        "error_rate": errors / total if total else 0.0,
        "answer_accuracy": sum(1 for r in rows if r["answer_correct"]) / answerable if answerable else 0.0,
        "source_accuracy": sum(1 for r in rows if r["source_correct"]) / answerable if answerable else 0.0,
        "correct_rejection_rate": (
            sum(1 for r in rows if r["correct_rejection"]) / unanswerable if unanswerable else 0.0
        ),
        "false_rejection_rate": (
            sum(1 for r in rows if r["false_rejection"]) / answerable if answerable else 0.0
        ),
        "unsupported_answer_rate": (
            sum(1 for r in rows if r["unsupported_answer"]) / answered if answered else 0.0
        ),
        "index_time_s": index_time_s,
        "mean_retrieval_ms": mean(r["retrieval_ms"] for r in rows),
        "median_retrieval_ms": median(r["retrieval_ms"] for r in rows),
        "mean_rerank_ms": mean(r["rerank_ms"] for r in rows),
        "median_rerank_ms": median(r["rerank_ms"] for r in rows),
        "mean_llm_s": mean(r["llm_s"] for r in rows),
        "median_llm_s": median(r["llm_s"] for r in rows),
        "mean_total_s": mean(r["total_s"] for r in rows),
        "median_total_s": median(r["total_s"] for r in rows),
        "mean_prompt_tokens": mean(prompt_vals) if prompt_vals else None,
        "mean_output_tokens": mean(output_vals) if output_vals else None,
        "mean_llm_calls": mean(r["llm_calls"] for r in rows),
    }


def _load_retrieval_csv(path: Path) -> list[dict[str, Any]]:
    """Reload completed retrieval summary rows with typed numeric fields."""
    int_fields = {"questions", "passages", "errors"}
    float_fields = {
        "recall_at_1",
        "recall_at_3",
        "mrr",
        "evidence_coverage",
        "index_time_s",
        "mean_retrieval_ms",
        "median_retrieval_ms",
        "mean_rerank_ms",
        "median_rerank_ms",
    }
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for raw in csv.DictReader(stream):
            row: dict[str, Any] = {}
            for key, value in raw.items():
                if key in int_fields:
                    row[key] = int(value)
                elif key in float_fields:
                    row[key] = float(value) if value != "" else None
                else:
                    row[key] = value
            rows.append(row)
    return rows


def _retrieval_meta() -> dict[str, Any]:
    data = json.loads(RETRIEVAL_DATASET_PATH.read_text(encoding="utf-8"))
    pages: list[dict[str, Any]] = data["pages"]
    questions: list[dict[str, Any]] = data["questions"]
    return {
        "dataset": str(RETRIEVAL_DATASET_PATH),
        "documents": len({p["source"] for p in pages}),
        "pages": len(pages),
        "questions": len(questions),
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
        "context_words": CONTEXT_WORDS,
        "notes": "R3 reuses R2's EVREN vector index (indexing is identical; reranking occurs at query time).",
    }


def _load_existing_qa_rows(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Read already completed QA responses keyed by (method, question_id)."""
    if not path.is_file():
        return {}
    existing: dict[tuple[str, str], dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        existing[(row["method"], row["id"])] = row
    return existing


def run_qa_benchmark(
    output: Path,
    local_embedder: E5Embedder,
    evren_embedder: EvrenEmbedder,
    evren_reranker: EvrenReranker,
    *,
    resume: bool = False,
    nvidia_subset: bool = False,
    nvidia_timeout: float = 90.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run the 2x2 QA ablation across Local E5 vs EVREN+Rerank and Ollama vs NVIDIA NIM."""
    matched_summaries: list[dict[str, Any]] = []
    full_summaries: list[dict[str, Any]] = []
    all_scored: list[dict[str, Any]] = []
    responses_path = output / "qa_responses.jsonl"
    existing = _load_existing_qa_rows(responses_path) if resume else {}
    matched_id_set = set(MATCHED_QA_SUBSET_IDS)

    with TemporaryDirectory(ignore_cleanup_errors=True) as staging_str:
        staging = Path(staging_str)
        local_retrievers, cases, local_idx_s = _build_qa_corpus(
            staging, local_embedder, None, "local"
        )
        evren_retrievers, _, evren_idx_s = _build_qa_corpus(
            staging, evren_embedder, evren_reranker, "evren"
        )

        conditions = [
            (
                "Q1_local_e5__ollama_qwen3",
                f"local:{E5_MODEL_NAME}",
                f"ollama:{OLLAMA_MODEL}",
                local_retrievers,
                local_idx_s,
                cases,
                lambda: OllamaClient(timeout=180.0, context_limit=QA_CONTEXT_LIMIT),
            ),
            (
                "Q2_evren_rerank__ollama_qwen3",
                f"evren:{EVREN_EMBED_MODEL}+{EVREN_RERANK_MODEL}",
                f"ollama:{OLLAMA_MODEL}",
                evren_retrievers,
                evren_idx_s,
                cases,
                lambda: OllamaClient(timeout=180.0, context_limit=QA_CONTEXT_LIMIT),
            ),
            (
                "Q3_local_e5__nvidia_inkling2",
                f"local:{E5_MODEL_NAME}",
                f"nvidia:{NVIDIA_MODEL}",
                local_retrievers,
                local_idx_s,
                [c for c in cases if c["id"] in matched_id_set] if nvidia_subset else cases,
                lambda: NvidiaNimClient(timeout=nvidia_timeout, max_tokens=2048),
            ),
            (
                "Q4_evren_rerank__nvidia_inkling2",
                f"evren:{EVREN_EMBED_MODEL}+{EVREN_RERANK_MODEL}",
                f"nvidia:{NVIDIA_MODEL}",
                evren_retrievers,
                evren_idx_s,
                [c for c in cases if c["id"] in matched_id_set] if nvidia_subset else cases,
                lambda: NvidiaNimClient(timeout=nvidia_timeout, max_tokens=2048),
            ),
        ]

        needs_ollama = any(
            llm_label.startswith("ollama:") and (method_name, case["id"]) not in existing
            for method_name, _, llm_label, _, _, cond_cases, _ in conditions
            for case in cond_cases
        )
        if needs_ollama:
            OllamaClient(timeout=180.0, context_limit=QA_CONTEXT_LIMIT).chat(
                "Yalnızca JSON döndür.", '{"hazir":true}', schema={"type": "object"},
            )

        file_mode = "a" if resume and responses_path.is_file() else "w"
        with responses_path.open(file_mode, encoding="utf-8") as stream:
            for method_name, ret_label, llm_label, ret_map, idx_s, cond_cases, make_llm in conditions:
                method_scored: list[dict[str, Any]] = []
                for case in cond_cases:
                    key = (method_name, case["id"])
                    if key in existing:
                        raw_row = existing[key]
                        scored = score_qa_row(case, raw_row)
                        scored["in_matched_n8"] = case["id"] in matched_id_set
                        method_scored.append(scored)
                        all_scored.append(scored)
                        continue

                    timed_ret = TimedRetriever(ret_map[case["id"]])
                    measured_llm = MeasuredLLM(make_llm())
                    started = perf_counter()
                    error = ""
                    text = ""
                    citations: list[dict[str, Any]] = []
                    try:
                        answer = answer_question(
                            case["question"],
                            timed_ret,
                            measured_llm,
                            top_k=TOP_K,
                            context_words=CONTEXT_WORDS,
                            strict_grounding=True,
                        )
                        text = answer.text
                        citations = [asdict(c) for c in answer.citations]
                    except (OllamaError, EvrenError, ValueError, RuntimeError) as exc:
                        error = str(exc)
                    total_s = perf_counter() - started
                    retrieval_ms = sum(c["retrieval_ms"] for c in timed_ret.calls)
                    rerank_ms = sum(c["rerank_ms"] for c in timed_ret.calls)
                    llm_s = sum(c.get("seconds", 0.0) for c in measured_llm.calls)

                    raw_row = {
                        "method": method_name,
                        "retrieval": ret_label,
                        "llm": llm_label,
                        "id": case["id"],
                        "split": case["split"],
                        "category": case["category"],
                        "question": case["question"],
                        "text": text,
                        "citations": citations,
                        "error": error,
                        "retrieval_ms": retrieval_ms,
                        "rerank_ms": rerank_ms,
                        "llm_s": llm_s,
                        "total_s": total_s,
                        "llm_calls": measured_llm.calls,
                    }
                    stream.write(json.dumps(raw_row, ensure_ascii=False) + "\n")
                    stream.flush()

                    scored = score_qa_row(case, raw_row)
                    scored["in_matched_n8"] = case["id"] in matched_id_set
                    method_scored.append(scored)
                    all_scored.append(scored)
                    status = "ERR" if error else ("ANS" if scored["answered"] else "REJ")
                    ok_mark = (
                        "OK"
                        if (scored["answer_correct"] or scored["correct_rejection"])
                        else "MISS"
                    )
                    print(
                        f"[QA] {method_name} {case['id']} ({status}/{ok_mark}) "
                        f"ret={retrieval_ms:.0f}ms llm={llm_s:.2f}s tot={total_s:.2f}s"
                        + (f" err={error[:80]}" if error else ""),
                        flush=True,
                    )

                if len(method_scored) == len(cases):
                    full_summary = {**summarize_qa(method_scored, idx_s), "eval_split": "full_n18"}
                    full_summaries.append(full_summary)

                matched_rows = [r for r in method_scored if r["in_matched_n8"]]
                eval_rows = matched_rows if nvidia_subset else method_scored
                split_label = "matched_n8" if nvidia_subset else "full_n18"
                summary = {**summarize_qa(eval_rows, idx_s), "eval_split": split_label}
                matched_summaries.append(summary)
                print(
                    f"==> {method_name} [{split_label}]: Acc={summary['answer_accuracy']:.3f} "
                    f"Src={summary['source_accuracy']:.3f} "
                    f"CorrRej={summary['correct_rejection_rate']:.3f} "
                    f"FalseRej={summary['false_rejection_rate']:.3f} "
                    f"Unsup={summary['unsupported_answer_rate']:.3f} "
                    f"Err={summary['error_rate']:.3f} "
                    f"MedTot={summary['median_total_s']:.2f}s",
                    flush=True,
                )

    _write_csv(output / "qa_measurements.csv", all_scored)
    _write_csv(output / "qa_comparison.csv", matched_summaries)
    if nvidia_subset and full_summaries:
        _write_csv(output / "qa_comparison_full_n18.csv", full_summaries)
    meta = {
        "datasets": [str(QA_HELD_OUT_PATH), str(QA_INDEPENDENT_PATH)],
        "full_questions": len(cases),
        "full_answerable": sum(1 for c in cases if c["facts"]),
        "full_unanswerable": sum(1 for c in cases if not c["facts"]),
        "matched_subset_ids": list(MATCHED_QA_SUBSET_IDS) if nvidia_subset else [c["id"] for c in cases],
        "matched_questions": len(MATCHED_QA_SUBSET_IDS) if nvidia_subset else len(cases),
        "qa_mode": "strict_grounding=True",
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
        "context_words": CONTEXT_WORDS,
        "ollama_num_ctx": QA_CONTEXT_LIMIT,
        "nvidia_max_tokens": 2048,
        "nvidia_timeout_s": nvidia_timeout,
        "scoring": "Programmatic Turkish stem + exact source page + verbatim citation verification; full raw outputs saved in qa_responses.jsonl.",
        "notes": (
            "Q1 & Q2 were evaluated on all N=18 synthetic questions (qa_comparison_full_n18.csv). "
            "Due to NVIDIA NIM thinkingmachines/inkling-2-small high latency (~76-212s/question) and intermittent "
            "timeouts/502 errors, the 2x2 Q1-Q4 comparison (qa_comparison.csv) uses the balanced N=8 subset "
            "(4 answerable: q01-q04; 4 unanswerable/misleading/injection: q09-q12) identically across all 4 conditions. "
            "Real timeout and HTTP 502 failures are preserved verbatim."
            if nvidia_subset
            else "All 4 conditions evaluated on full N=18 synthetic questions."
        ),
    }
    return matched_summaries, full_summaries, meta


def run(
    output: Path,
    *,
    overwrite: bool = False,
    resume: bool = False,
    nvidia_subset: bool = False,
    nvidia_timeout: float = 90.0,
) -> None:
    """Execute both retrieval and QA provider benchmarks and save structured results."""
    output.mkdir(parents=True, exist_ok=True)
    targets = (
        output / "retrieval_comparison.csv",
        output / "qa_comparison.csv",
        output / "summary.json",
    )
    if not overwrite and not resume and any(path.exists() for path in targets):
        raise FileExistsError(
            f"Çıktı klasöründe mevcut sonuç dosyaları var ({output}). "
            "Üzerine yazmak için --overwrite veya devam etmek için --resume kullanın."
        )

    ensure_evren_terms_accepted()
    local_embedder = E5Embedder()
    with EvrenEmbedder() as evren_embedder, EvrenReranker() as evren_reranker:
        retrieval_csv = output / "retrieval_comparison.csv"
        if resume and retrieval_csv.is_file():
            retrieval_summary = _load_retrieval_csv(retrieval_csv)
            retrieval_meta = _retrieval_meta()
            print(f"[Retrieval] Mevcut sonuçlar yeniden kullanıldı: {retrieval_csv}", flush=True)
        else:
            retrieval_summary, retrieval_meta = run_retrieval_benchmark(
                output, local_embedder, evren_embedder, evren_reranker
            )
        qa_summary, qa_full_summary, qa_meta = run_qa_benchmark(
            output,
            local_embedder,
            evren_embedder,
            evren_reranker,
            resume=resume,
            nvidia_subset=nvidia_subset,
            nvidia_timeout=nvidia_timeout,
        )

    summary_payload = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "local_embedder_device": str(local_embedder._model.device),
        },
        "retrieval": {
            "protocol": retrieval_meta,
            "results": retrieval_summary,
        },
        "qa": {
            "protocol": qa_meta,
            "results": qa_summary,
            "full_n18_results": qa_full_summary,
        },
    }
    (output / "summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Benchmark tamamlandı. Sonuçlar kaydedildi: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/provider_benchmark"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--nvidia-subset", action="store_true")
    parser.add_argument("--nvidia-timeout", type=float, default=90.0)
    args = parser.parse_args()
    run(
        args.output,
        overwrite=args.overwrite,
        resume=args.resume,
        nvidia_subset=args.nvidia_subset,
        nvidia_timeout=args.nvidia_timeout,
    )
