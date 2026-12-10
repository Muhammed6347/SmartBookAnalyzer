"""Measure 15.6 performance optimizations (parallel OCR + cached lang check + Ollama 127.0.0.1)."""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from statistics import median
from time import perf_counter

from book_analyzer.api import MAX_OCR_WORKERS
from book_analyzer.llm import OllamaClient
from book_analyzer.metrics import levenshtein_distance, normalize_text
from book_analyzer.quality_ocr import analyze_quality_page
from experiments.pilot_dataset import PILOT_PAGES, build_pilot_images


def _layout_plain_text(layout_path: Path) -> str:
    data = json.loads(layout_path.read_text(encoding="utf-8-sig"))
    return " ".join(
        " ".join(line["text"].split())
        for block in data.get("blocks", [])
        for paragraph in block.get("paragraphs", [])
        for line in paragraph.get("lines", [])
        if line.get("text", "").strip()
    )


def _mean_cer(pages, output_dir: Path, images: dict[int, Path]) -> float:
    cers = []
    for page in pages:
        layout_path = output_dir / f"{images[page.page].stem}_auto_quality_layout.json"
        ref = normalize_text(page.reference_text)
        hyp = normalize_text(_layout_plain_text(layout_path))
        cers.append(levenshtein_distance(ref, hyp) / len(ref))
    return sum(cers) / len(cers)


def main() -> None:
    pages = PILOT_PAGES[:6]
    work = Path("data/processed/perf_15_6_after")
    if work.exists():
        shutil.rmtree(work)
    images = build_pilot_images(work / "pages")

    seq_dir = work / "ocr_seq"
    seq_dir.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    for page in pages:
        analyze_quality_page(images[page.page], seq_dir)
    seq_ms = (perf_counter() - t0) * 1000.0
    seq_cer = _mean_cer(pages, seq_dir, images)

    par_dir = work / "ocr_par"
    par_dir.mkdir(parents=True, exist_ok=True)
    t1 = perf_counter()
    with ThreadPoolExecutor(max_workers=MAX_OCR_WORKERS) as pool:
        list(pool.map(lambda page: analyze_quality_page(images[page.page], par_dir), pages))
    par_ms = (perf_counter() - t1) * 1000.0
    par_cer = _mean_cer(pages, par_dir, images)

    client = OllamaClient(context_limit=4096)
    schema = {"type": "object", "properties": {"cevap": {"type": "string"}}, "required": ["cevap"]}
    llm_times: list[float] = []
    for _ in range(3):
        started = perf_counter()
        client.chat("Türkçe kısa JSON yanıt ver.", "Toros sediri hangi dağlarda yetişir?", schema=schema)
        llm_times.append(round((perf_counter() - started) * 1000.0, 1))

    out_dir = Path("results/perf_15_6")
    out_dir.mkdir(parents=True, exist_ok=True)
    after = {
        "stage": "after",
        "ocr_6pages_seq_cached_lang_ms": round(seq_ms, 1),
        "ocr_6pages_parallel_4workers_ms": round(par_ms, 1),
        "ocr_seq_mean_cer": round(seq_cer, 6),
        "ocr_par_mean_cer": round(par_cer, 6),
        "ocr_cer_delta": round(abs(par_cer - seq_cer), 6),
        "llm_3calls_ms": llm_times,
    }
    (out_dir / "after.json").write_text(json.dumps(after, indent=2), encoding="utf-8")

    before_path = out_dir / "before.json"
    rows: list[dict] = []
    if before_path.is_file():
        before = json.loads(before_path.read_text(encoding="utf-8"))
        before_ocr = float(before["ocr_6pages_auto_quality_ms"])
        before_llm = median(before["llm_3calls_ms"])
        after_llm = median(llm_times)
        rows = [
            {
                "metric": "ocr_6pages_auto_quality_ms",
                "before_ms": round(before_ocr, 1),
                "after_ms": round(par_ms, 1),
                "speedup_x": round(before_ocr / par_ms, 2),
                "accuracy_note": f"CER seq={seq_cer:.6f}, par={par_cer:.6f}, delta={abs(par_cer - seq_cer):.6f}",
            },
            {
                "metric": "ollama_warm_call_median_ms",
                "before_ms": round(before_llm, 1),
                "after_ms": round(after_llm, 1),
                "speedup_x": round(before_llm / after_llm, 2),
                "accuracy_note": "127.0.0.1 + keep_alive=15m (same qwen3:4b, think=False, num_ctx=4096)",
            },
        ]
        with (out_dir / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=("metric", "before_ms", "after_ms", "speedup_x", "accuracy_note")
            )
            writer.writeheader()
            writer.writerows(rows)

    print(json.dumps({"after": after, "comparison": rows}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
