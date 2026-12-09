"""Controlled OCR benchmark comparing local Tesseract (raw & auto_quality) and EVREN VLM OCR."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import re
import shutil
from statistics import mean, median
from time import perf_counter
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from book_analyzer.evren import DEFAULT_BASE_URL, EvrenOcrClient
from book_analyzer.layout import analyze_page
from book_analyzer.metrics import levenshtein_distance, normalize_text
from book_analyzer.ocr import find_tesseract
from book_analyzer.quality_ocr import analyze_quality_page
from experiments.pilot_dataset import CONDITIONS, PILOT_PAGES, PilotPage, build_pilot_images

METHODS: tuple[str, ...] = (
    "tesseract_raw_psm3",
    "tesseract_processed_auto_quality",
    "evren_dots_ocr",
    "evren_deepseek_ocr_2",
)
METHOD_LABELS: dict[str, str] = {
    "tesseract_raw_psm3": "Tesseract Ham (PSM 3)",
    "tesseract_processed_auto_quality": "Tesseract Auto-Quality",
    "evren_dots_ocr": "EVREN dots-ocr",
    "evren_deepseek_ocr_2": "EVREN deepseek-ocr-2",
}
_MARKDOWN_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", flags=re.MULTILINE)


def _strip_markdown_headings(text: str) -> str:
    """Remove leading Markdown heading prefixes (diagnostic helper only)."""
    return _MARKDOWN_HEADING_RE.sub("", text)


def _extract_layout_plain_text(layout_path: Path) -> str:
    """Join non-empty lines from a Tesseract layout JSON file."""
    data = json.loads(layout_path.read_text(encoding="utf-8-sig"))
    lines = [
        " ".join(line["text"].split())
        for block in data.get("blocks", [])
        for paragraph in block.get("paragraphs", [])
        for line in paragraph.get("lines", [])
        if line.get("text", "").strip()
    ]
    return " ".join(lines)


def _percentile_95(values: list[float]) -> float:
    """Return nearest-rank 95th percentile for a non-empty list of timings."""
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(0.95 * (len(ordered) - 1) + 0.5)))
    return ordered[index]


def _score_ocr_output(page: PilotPage, raw_text: str, elapsed_ms: float, method: str) -> dict:
    """Compute primary raw CER/WER and markdown-stripped diagnostic CER/WER."""
    ref_norm = normalize_text(page.reference_text)
    ref_words = ref_norm.split()

    hyp_norm = normalize_text(raw_text)
    char_edits = levenshtein_distance(ref_norm, hyp_norm)
    word_edits = levenshtein_distance(ref_words, hyp_norm.split())

    hyp_stripped = normalize_text(_strip_markdown_headings(raw_text))
    stripped_char_edits = levenshtein_distance(ref_norm, hyp_stripped)
    stripped_word_edits = levenshtein_distance(ref_words, hyp_stripped.split())

    return {
        "method": method,
        "page": page.page,
        "condition": page.condition,
        "reference_chars": len(ref_norm),
        "reference_words": len(ref_words),
        "char_edits": char_edits,
        "word_edits": word_edits,
        "cer": char_edits / len(ref_norm),
        "wer": word_edits / len(ref_words),
        "cer_markdown_stripped": stripped_char_edits / len(ref_norm),
        "wer_markdown_stripped": stripped_word_edits / len(ref_words),
        "elapsed_ms": round(elapsed_ms, 2),
        "error": "",
    }


def _evaluate_method(
    method: str,
    images: dict[int, Path],
    work_dir: Path,
    runner: Callable[[PilotPage, Path], str],
) -> list[dict]:
    """Run one OCR method over all synthetic pilot pages with wall-clock timing."""
    text_dir = work_dir / "texts" / method
    text_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for page in PILOT_PAGES:
        image_path = images[page.page]
        started = perf_counter()
        try:
            raw_text = runner(page, image_path)
            elapsed_ms = (perf_counter() - started) * 1000.0
            (text_dir / f"page_{page.page:02d}.txt").write_text(raw_text, encoding="utf-8")
            row = _score_ocr_output(page, raw_text, elapsed_ms, method)
        except Exception as exc:  # pragma: no cover - surfaced explicitly in results/logs
            elapsed_ms = (perf_counter() - started) * 1000.0
            row = {
                "method": method,
                "page": page.page,
                "condition": page.condition,
                "reference_chars": len(normalize_text(page.reference_text)),
                "reference_words": len(normalize_text(page.reference_text).split()),
                "char_edits": "",
                "word_edits": "",
                "cer": "",
                "wer": "",
                "cer_markdown_stripped": "",
                "wer_markdown_stripped": "",
                "elapsed_ms": round(elapsed_ms, 2),
                "error": str(exc),
            }
            print(f"[WARN] {method} page {page.page:02d} failed: {exc}", flush=True)
        else:
            print(
                f"  {method:<32} p{page.page:02d} ({page.condition:<10}) "
                f"CER={row['cer']:.4f} WER={row['wer']:.4f} ({row['elapsed_ms']:.1f} ms)",
                flush=True,
            )
        rows.append(row)
    return rows


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict]) -> None:
    """Write rows to a UTF-8 CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summarize_overall(measurements: list[dict]) -> list[dict]:
    """Aggregate CER, WER, and latency per OCR method."""
    summary: list[dict] = []
    for method in METHODS:
        all_rows = [row for row in measurements if row["method"] == method]
        ok_rows = [row for row in all_rows if not row["error"]]
        err_count = len(all_rows) - len(ok_rows)
        if not ok_rows:
            summary.append(
                {
                    "method": method,
                    "pages_evaluated": 0,
                    "error_count": err_count,
                    "mean_cer": "",
                    "micro_cer": "",
                    "mean_wer": "",
                    "micro_wer": "",
                    "mean_cer_markdown_stripped": "",
                    "mean_wer_markdown_stripped": "",
                    "mean_ms": "",
                    "median_ms": "",
                    "p95_ms": "",
                }
            )
            continue

        total_chars = sum(int(row["reference_chars"]) for row in ok_rows)
        total_words = sum(int(row["reference_words"]) for row in ok_rows)
        total_char_edits = sum(int(row["char_edits"]) for row in ok_rows)
        total_word_edits = sum(int(row["word_edits"]) for row in ok_rows)
        timings = [float(row["elapsed_ms"]) for row in ok_rows]
        summary.append(
            {
                "method": method,
                "pages_evaluated": len(ok_rows),
                "error_count": err_count,
                "mean_cer": round(mean(float(row["cer"]) for row in ok_rows), 6),
                "micro_cer": round(total_char_edits / total_chars, 6),
                "mean_wer": round(mean(float(row["wer"]) for row in ok_rows), 6),
                "micro_wer": round(total_word_edits / total_words, 6),
                "mean_cer_markdown_stripped": round(
                    mean(float(row["cer_markdown_stripped"]) for row in ok_rows), 6
                ),
                "mean_wer_markdown_stripped": round(
                    mean(float(row["wer_markdown_stripped"]) for row in ok_rows), 6
                ),
                "mean_ms": round(mean(timings), 2),
                "median_ms": round(median(timings), 2),
                "p95_ms": round(_percentile_95(timings), 2),
            }
        )
    return summary


def _summarize_by_condition(measurements: list[dict]) -> list[dict]:
    """Aggregate CER, WER, and median latency per method and page condition."""
    rows: list[dict] = []
    for method in METHODS:
        for condition in CONDITIONS:
            ok_rows = [
                row
                for row in measurements
                if row["method"] == method and row["condition"] == condition and not row["error"]
            ]
            if not ok_rows:
                continue
            rows.append(
                {
                    "method": method,
                    "condition": condition,
                    "pages": len(ok_rows),
                    "mean_cer": round(mean(float(row["cer"]) for row in ok_rows), 6),
                    "mean_wer": round(mean(float(row["wer"]) for row in ok_rows), 6),
                    "mean_cer_markdown_stripped": round(
                        mean(float(row["cer_markdown_stripped"]) for row in ok_rows), 6
                    ),
                    "mean_wer_markdown_stripped": round(
                        mean(float(row["wer_markdown_stripped"]) for row in ok_rows), 6
                    ),
                    "median_ms": round(median(float(row["elapsed_ms"]) for row in ok_rows), 2),
                }
            )
    return rows


def _plot_comparison(
    summary_rows: list[dict],
    condition_rows: list[dict],
    output_path: Path,
) -> None:
    """Render a side-by-side CER-by-condition and median-latency comparison chart."""
    fig, (ax_cer, ax_lat) = plt.subplots(1, 2, figsize=(13, 5))

    x_positions = list(range(len(CONDITIONS)))
    bar_width = 0.19
    cond_lookup = {(row["method"], row["condition"]): float(row["mean_cer"]) for row in condition_rows}

    for offset_idx, method in enumerate(METHODS):
        offsets = [x + (offset_idx - 1.5) * bar_width for x in x_positions]
        heights = [cond_lookup.get((method, cond), 0.0) * 100.0 for cond in CONDITIONS]
        ax_cer.bar(offsets, heights, width=bar_width, label=METHOD_LABELS[method])

    ax_cer.set_xticks(x_positions)
    ax_cer.set_xticklabels([cond.capitalize() for cond in CONDITIONS])
    ax_cer.set_ylabel("Ortalama CER (%)")
    ax_cer.set_title("Sayfa Koşuluna Göre Karakter Hata Oranı (Ham)")
    ax_cer.grid(axis="y", linestyle="--", alpha=0.4)
    ax_cer.legend(fontsize=8)

    valid_summary = [row for row in summary_rows if row["median_ms"] != ""]
    labels = [METHOD_LABELS[row["method"]] for row in valid_summary]
    medians = [float(row["median_ms"]) for row in valid_summary]
    bars = ax_lat.barh(labels, medians)
    ax_lat.set_xlabel("Medyan Sayfa Süresi (ms)")
    ax_lat.set_title("Motor Bazında Medyan OCR Gecikmesi")
    ax_lat.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, value in zip(bars, medians, strict=True):
        ax_lat.text(value + max(medians) * 0.02, bar.get_y() + bar.get_height() / 2, f"{value:.0f} ms", va="center", fontsize=8)
    ax_lat.set_xlim(0, max(medians) * 1.2 if medians else 100)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_benchmark(output_dir: Path, work_dir: Path, timeout: float = 60.0) -> tuple[list[dict], list[dict]]:
    """Execute fresh controlled OCR comparison across all 12 synthetic pilot pages."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    pages_dir = work_dir / "pages"
    images = build_pilot_images(pages_dir)

    raw_dir = work_dir / "tesseract_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    quality_dir = work_dir / "tesseract_auto_quality"
    quality_dir.mkdir(parents=True, exist_ok=True)

    def run_tesseract_raw(_: PilotPage, image_path: Path) -> str:
        layout_path = analyze_page(image_path, raw_dir)["json"]
        return _extract_layout_plain_text(layout_path)

    def run_tesseract_quality(_: PilotPage, image_path: Path) -> str:
        analyze_quality_page(image_path, quality_dir)
        layout_path = quality_dir / f"{image_path.stem}_auto_quality_layout.json"
        return _extract_layout_plain_text(layout_path)

    all_measurements: list[dict] = []
    print("Running Tesseract raw (PSM 3)...", flush=True)
    all_measurements.extend(_evaluate_method("tesseract_raw_psm3", images, work_dir, run_tesseract_raw))

    print("Running Tesseract processed (auto_quality)...", flush=True)
    all_measurements.extend(
        _evaluate_method("tesseract_processed_auto_quality", images, work_dir, run_tesseract_quality)
    )

    for method, model in (("evren_dots_ocr", "dots-ocr"), ("evren_deepseek_ocr_2", "deepseek-ocr-2")):
        print(f"Running EVREN {model} on synthetic pilot pages...", flush=True)
        with EvrenOcrClient(model=model, timeout=timeout) as client:
            all_measurements.extend(
                _evaluate_method(
                    method,
                    images,
                    work_dir,
                    lambda _page, image_path, ocr_client=client: ocr_client.recognize(
                        image_path, layout=False
                    ).text,
                )
            )

    summary_rows = _summarize_overall(all_measurements)
    condition_rows = _summarize_by_condition(all_measurements)

    _write_csv(
        output_dir / "measurements.csv",
        (
            "method",
            "page",
            "condition",
            "reference_chars",
            "reference_words",
            "char_edits",
            "word_edits",
            "cer",
            "wer",
            "cer_markdown_stripped",
            "wer_markdown_stripped",
            "elapsed_ms",
            "error",
        ),
        all_measurements,
    )
    _write_csv(
        output_dir / "comparison.csv",
        (
            "method",
            "pages_evaluated",
            "error_count",
            "mean_cer",
            "micro_cer",
            "mean_wer",
            "micro_wer",
            "mean_cer_markdown_stripped",
            "mean_wer_markdown_stripped",
            "mean_ms",
            "median_ms",
            "p95_ms",
        ),
        summary_rows,
    )
    _write_csv(
        output_dir / "by_condition.csv",
        (
            "method",
            "condition",
            "pages",
            "mean_cer",
            "mean_wer",
            "mean_cer_markdown_stripped",
            "mean_wer_markdown_stripped",
            "median_ms",
        ),
        condition_rows,
    )

    tesseract_cmd = find_tesseract()
    protocol = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "synthetic_pilot_12_pages",
        "page_count": len(PILOT_PAGES),
        "conditions": list(CONDITIONS),
        "methods": list(METHODS),
        "evren_base_url": DEFAULT_BASE_URL,
        "timeout_seconds": timeout,
        "tesseract_cmd": tesseract_cmd,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "note": "Only synthetic pilot pages rendered by experiments.pilot_dataset were sent to EVREN /v1/ocr.",
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _plot_comparison(summary_rows, condition_rows, output_dir / "ocr_comparison.png")
    return summary_rows, condition_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled Tesseract vs EVREN OCR benchmark.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/ocr_provider_benchmark"),
        help="Output directory for CSV tables, protocol JSON, and comparison plot.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("data/processed/ocr_provider_benchmark_work"),
        help="Scratch working directory (recreated fresh so timings are never cached).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="EVREN OCR HTTP timeout in seconds.",
    )
    args = parser.parse_args()

    summary_rows, _ = run_benchmark(args.output, args.work_dir, timeout=args.timeout)
    print("\n=== OCR Karşılaştırma Özeti ===", flush=True)
    for row in summary_rows:
        print(row, flush=True)


if __name__ == "__main__":
    main()
