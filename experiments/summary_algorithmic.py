"""Compare archived summaries and deterministic selection without model calls."""

import argparse
import csv
import json
import re
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from book_analyzer.summarization import (
    _split_excerpts, _unique_sentences, Excerpt, split_sentences, summarize_algorithmically,
)
from experiments.summary_quality import DOCUMENTS, nodes_for


GOLD = {
    "short": [["çatıdaki oluktan toplandı"], ["bez filtreden geçirildi"], ["bahçedeki fidana verildi"]],
    "long": [["su yüksekliğini"], ["koyda tekrarladı"], ["sebebi hakkında bir sonuç çıkarılmadı"]],
    "multi": [["Karton", "pamuk ipiyle"], ["İlk denemede yapı yana eğildi"],
              ["ek ip takıldı"], ["yapı dengede kaldı"], ["çizim defterine işlendi"]],
}
INDEPENDENT = [
    {"id": "thermal", "chapters": [[
        "Dr. Şen 12.05.2026 tarihinde ölçüm yaptı. Sıcaklık 3,14 derece arttı. "
        "Sıcaklık 3,14 derece arttı! Sıcaklık 4,14 derece artmadı. "
        "İkinci kayıt ilk kaydı doğrulamadı."]],
     "gold": [["12.05.2026"], ["3,14 derece arttı"], ["4,14 derece artmadı"],
              ["ilk kaydı doğrulamadı"]]},
    {"id": "bridge", "chapters": [
        ["Köprü modeli ince ahşap çubuklarla kuruldu. " +
         "Ekibin farklı yükleri sırayla koyup kaldırdığı uzun denemede " * 5 +
         "ortadaki bağlantının gevşediği gözlendi."],
        ["Bağlantı pamuk ipiyle güçlendirildi. İkinci denemede model dengede kaldı. "
         "Bağlantı pamuk ipiyle güçlendirildi. Son kayıt arşive kaldırıldı."]],
     "gold": [["ahşap çubuklarla"], ["bağlantının gevşediği"], ["pamuk ipiyle"],
              ["dengede kaldı"], ["arşive kaldırıldı"]]},
]
SENTENCE_LABELS = {
    ("thermal", 1): [
        "Dr. Şen 12.05.2026 tarihinde ölçüm yaptı.", "Sıcaklık 3,14 derece arttı.",
        "Sıcaklık 3,14 derece arttı!", "Sıcaklık 4,14 derece artmadı.",
        "İkinci kayıt ilk kaydı doğrulamadı.",
    ],
    ("bridge", 1): [
        "Köprü modeli ince ahşap çubuklarla kuruldu.",
        "Ekibin farklı yükleri sırayla koyup kaldırdığı uzun denemede " * 5 +
        "ortadaki bağlantının gevşediği gözlendi.",
    ],
    ("bridge", 2): [
        "Bağlantı pamuk ipiyle güçlendirildi.", "İkinci denemede model dengede kaldı.",
        "Bağlantı pamuk ipiyle güçlendirildi.", "Son kayıt arşive kaldırıldı.",
    ],
}


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a new UTF-8 measurement artifact without replacing earlier runs."""
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measure_text(document: dict, texts: list[str], citations: list[dict], gold: list[list[str]]) -> dict:
    """Score exact labelled fact coverage and literal source provenance."""
    combined = " ".join(texts)
    known = [sentence for page, chapter in enumerate(document["chapters"], 1) for paragraph in chapter
             for sentence in SENTENCE_LABELS.get((document["id"], page), split_sentences(paragraph))]
    valid = [any(item["source"] == document["id"] and item["page"] == page
                 and item["text"] in paragraph
                 for page, chapter in enumerate(document["chapters"], 1) for paragraph in chapter)
             for item in citations]
    unique = _unique_sentences([Excerpt(text, "", 1, "") for text in texts])
    return {
        "coverage": sum(all(phrase in combined for phrase in fact) for fact in gold) / len(gold),
        "duplicate_rate": 1 - len(unique) / len(texts) if texts else None,
        "whole_sentence_rate": sum(text in known for text in texts) / len(texts) if texts else None,
        "source_accuracy": sum(valid) / len(valid) if valid else None,
        "words": len(combined.split()),
    }


def run(output: Path) -> None:
    """Reuse old real outputs and evaluate independently labelled synthetic fixtures."""
    output.mkdir(parents=True, exist_ok=False)
    (output / "labels.json").write_text(json.dumps(
        {"reused_gold": GOLD, "independent": INDEPENDENT,
         "sentence_labels": {f"{doc}:{page}": texts for (doc, page), texts in SENTENCE_LABELS.items()}},
        ensure_ascii=False, indent=2), encoding="utf-8")
    old_root = Path("results/summary_13_6")
    archived = [json.loads(line) for line in (old_root / "responses.jsonl").read_text(
        encoding="utf-8",
    ).splitlines() if json.loads(line)["method"] == "baseline"]
    rows, outputs = [], []
    for document in DOCUMENTS + INDEPENDENT:
        split = "independent" if "gold" in document else "reused"
        for mode in ("short", "detailed"):
            started = perf_counter()
            summary = summarize_algorithmically(nodes_for(document), mode=mode)
            seconds = perf_counter() - started
            citations = [asdict(item) for item in summary.excerpts]
            texts = [item.text for item in summary.excerpts]
            rows.append({
                "document": document["id"], "split": split, "mode": mode, "method": "algorithmic",
                **measure_text(document, texts, citations, document.get("gold", GOLD.get(document["id"]))),
                "seconds": seconds, "timing": "local_end_to_end", "model_calls": 0,
            })
            outputs.append({"document": document["id"], "mode": mode, "summary": asdict(summary)})
            if split == "reused":
                old = next(row for row in archived if row["document"] == document["id"] and row["mode"] == mode)
                citations = old["result"]["excerpts"]
                rows.append({
                    "document": document["id"], "split": split, "mode": mode, "method": "archived_baseline",
                    **measure_text(document, [item["text"] for item in citations], citations, GOLD[document["id"]]),
                    "seconds": old["seconds"], "timing": "archived_model_end_to_end",
                    "model_calls": len(old["calls"]),
                })
    # Isolate sentence fragmentation from summary selection on the independent texts.
    splitting = []
    deduplication = []
    for document in INDEPENDENT:
        for page, paragraphs in enumerate(document["chapters"], 1):
            for paragraph in paragraphs:
                expected = SENTENCE_LABELS[document["id"], page]
                unique = _unique_sentences([Excerpt(text, document["id"], page, str(page))
                                            for text in expected])
                deduplication.append({
                    "document": document["id"], "page": page, "before": len(expected),
                    "after": len(unique), "removed": len(expected) - len(unique),
                    "duplicate_rate_before": 1 - len(unique) / len(expected),
                    "duplicate_rate_after": 0.0,
                })
                for name, function in (("legacy_180_bytes", _split_excerpts), ("sentence_aware", split_sentences)):
                    started = perf_counter()
                    parts = function(paragraph)
                    elapsed = perf_counter() - started
                    splitting.append({
                        "document": document["id"], "page": page, "method": name,
                        "parts": len(parts), "complete_parts": sum(part in expected for part in parts),
                        "whole_sentence_rate": sum(part in expected for part in parts) / len(parts),
                        "seconds": elapsed,
                    })
    write_csv(output / "measurements.csv", rows)
    write_csv(output / "splitting.csv", splitting)
    write_csv(output / "deduplication.csv", deduplication)
    comparisons = []
    for split in ("reused", "independent"):
        for method in sorted({row["method"] for row in rows if row["split"] == split}):
            selected = [row for row in rows if row["split"] == split and row["method"] == method]
            comparisons.append({"split": split, "method": method, "runs": len(selected),
                **{field: mean(row[field] for row in selected) for field in
                   ("coverage", "duplicate_rate", "whole_sentence_rate", "source_accuracy", "seconds")}})
    write_csv(output / "comparison.csv", comparisons)
    (output / "outputs.json").write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(comparisons, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
