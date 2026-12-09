"""Six-call summary pilot; independent fixture and real-book outputs remain separate."""

import argparse
import json
import csv
import re
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import Mock
from uuid import NAMESPACE_URL, uuid5

from book_analyzer.grounded_summary import summarize_grounded
from book_analyzer.semantic_hierarchy import build_semantic_hierarchy
from book_analyzer.sentences import split_sentences
from book_analyzer.text_processing import normalize_ocr
from experiments.qa_targeted import PilotClient

DOCUMENT = "095a10bf-c663-4082-9a87-1d1cb5f42fce"
SENTENCES = [
    "Sera denemesinde nem sensörü kuruldu.",
    "Kablo gevşeyince ölçüm durdu ve ekip bağlantıyı yeniledi.",
    "Ölçüm yeniden başladı ve sonuç deftere kaydedildi.",
]


class SummaryClient(PilotClient):
    """Reuse the durable attempt journal with a stricter six-call ceiling."""

    def __init__(self, output):
        super().__init__(output)
        self.context_limit = 8192

    def chat(self, system, prompt, *, schema):
        attempts = self.output / "attempts.jsonl"
        count = len(attempts.read_text().splitlines()) if attempts.exists() else 0
        if count >= 6:
            raise RuntimeError("Altı model çağrısı sınırı doldu.")
        return super().chat(system, prompt, schema=schema)


def run(output: Path):
    output.mkdir(parents=True, exist_ok=False)
    private = output / "private"
    private.mkdir()
    path = private / "synthetic_layout.json"
    path.write_text(json.dumps({"blocks": [{"paragraphs": [
        {"lines": [{"text": "Bölüm 1: Sera", "heading_candidate": True}]},
        {"lines": [{"text": SENTENCES[0], "heading_candidate": False, "confidence": 95}]},
        {"lines": [{"text": "Kablo gevşeyince ölçüm", "heading_candidate": False, "confidence": 95}]},
        {"lines": [{"text": "durdu ve ekip bağlantıyı yeniledi.", "heading_candidate": False, "confidence": 95},
                   {"text": SENTENCES[2], "heading_candidate": False, "confidence": 95}]},
    ]}]}, ensure_ascii=False), encoding="utf-8")
    (output / "synthetic_reference.json").write_text(json.dumps({
        "facts": SENTENCES,
        "reference": "Seraya kurulan nem sensörünün gevşeyen kablosu ölçümü durdurdu. "
                     "Bağlantı yenilenince ölçüm yeniden başladı ve sonuç kaydedildi.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    directory = Path("data/processed/api_documents") / DOCUMENT
    manifest = json.loads((directory / "document.json").read_text(encoding="utf-8"))
    source = directory / "processed/page_001_single_column_gray_layout.json"
    before = {str(path): sha256(path.read_bytes()).hexdigest()
              for path in directory.rglob("*") if path.is_file()}
    real = build_semantic_hierarchy(manifest["title"], {1: source}, DOCUMENT,
                                   lambda text: len(text.encode("utf-8")), max_tokens=4000, overlap_sentences=0)
    synthetic = build_semantic_hierarchy("Sera Kaydı", {1: path}, str(uuid5(NAMESPACE_URL, "summary-15-3")),
                                        lambda text: len(text.encode("utf-8")), max_tokens=4000, overlap_sentences=0)
    conditions = [("real", "short", real), ("real", "detailed", real), ("synthetic", "detailed", synthetic)]
    # Deterministic fallback checks precede all real requests.
    probes = []
    for name, mode, hierarchy in conditions:
        client = Mock()
        client.chat.return_value = "{}"
        probes.append({"case": name, "mode": mode,
                       "result": asdict(summarize_grounded(hierarchy, client, mode=mode))})
    (private / "fallback_probes.json").write_text(json.dumps(probes, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    with (private / "responses.jsonl").open("x", encoding="utf-8") as stream:
        for name, mode, hierarchy in conditions:
            client = SummaryClient(output)
            start = perf_counter()
            row = {"case": name, "mode": mode, "error": ""}
            try:
                result = summarize_grounded(hierarchy, client, mode=mode)
                row["result"] = asdict(result)
            except Exception as error:
                row.update(error=str(error), result=None)
            row.update(seconds=perf_counter() - start, calls=client.calls)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{name} {mode}: {len(client.calls)} çağrı, {row['seconds']:.2f}s", flush=True)
    after = {str(path): sha256(path.read_bytes()).hexdigest()
             for path in directory.rglob("*") if path.is_file()}
    (output / "protocol.json").write_text(json.dumps({
        "model": "qwen3:4b", "context": 8192, "temperature": 0, "think": False,
        "max_output_tokens": 512, "limit": 6,
        "attempts": len((output / "attempts.jsonl").read_text().splitlines()),
        "book_files_unchanged": before == after,
        "conditions": ["real short", "real detailed", "synthetic detailed"],
        "synthetic_short": "not measured with real model",
    }, indent=2), encoding="utf-8")


def report(output: Path):
    """Replay recorded model messages and score formatting without further inference."""
    directory = Path("data/processed/api_documents") / DOCUMENT
    manifest = json.loads((directory / "document.json").read_text(encoding="utf-8"))
    layouts = {
        "real": (manifest["title"], {1: directory / "processed/page_001_single_column_gray_layout.json"}, DOCUMENT),
        "synthetic": ("Sera Kaydı", {1: output / "private/synthetic_layout.json"},
                      str(uuid5(NAMESPACE_URL, "summary-15-3"))),
    }
    hierarchies = {key: build_semantic_hierarchy(
        source, paths, identifier, lambda text: len(text.encode("utf-8")), max_tokens=4000, overlap_sentences=0)
        for key, (source, paths, identifier) in layouts.items()}
    rows, reviews = [], []
    def repeated(chapters, text):
        overview = {normalize_ocr(sentence).text for sentence in split_sentences(text)}
        sentences = [normalize_ocr(sentence).text for _, stage in chapters
                     for sentence in split_sentences(stage["text"])]
        count = sum(sentence in overview for sentence in sentences)
        return count, count / len(sentences) if sentences else 0
    with (output / "private/processed.jsonl").open("x", encoding="utf-8") as processed:
        for line in (output / "private/responses.jsonl").read_text(encoding="utf-8").splitlines():
            saved = json.loads(line)
            client = Mock()
            client.chat.side_effect = [call["content"] for call in saved["calls"]]
            result = summarize_grounded(hierarchies[saved["case"]], client, mode=saved["mode"])
            current = asdict(result)
            assert current["overall"]["text"] == saved["result"]["overall"]["text"]
            processed.write(json.dumps({"case": saved["case"], "mode": saved["mode"],
                                        "result": current}, ensure_ascii=False) + "\n")
            before, _ = repeated(saved["result"]["chapters"], result.overall.text)
            after, rate = repeated(current["chapters"], result.overall.text)
            sentences = split_sentences(result.overall.text)
            original_sources = [
                (node.source, node.page, hierarchies[saved["case"]].origins[node.id].normalized.original)
                for node in hierarchies[saved["case"]].nodes if node.kind == "passage"
            ]
            matched = [any(item.source == source and item.page == page and item.text in raw
                           for source, page, raw in original_sources) for item in result.overall.excerpts]
            coverage = 2 / 3 if saved["case"] == "real" and saved["mode"] == "short" else 1.0
            rows.append({
                "case": saved["case"], "mode": saved["mode"], "strategy": "grounded",
                "full_sentence_form": sum(bool(re.search(r"[.!?]$", sentence))
                                          and not sentence[0].islower() for sentence in sentences) / len(sentences),
                "important_coverage_review": coverage,
                "language_review_0_3": 2 if saved["case"] == "real" else 3,
                "unsupported_claims_review": 0, "source_accuracy": sum(matched) / len(matched),
                "overview_chapter_copies_before": before, "overview_chapter_copies_after": after,
                "overview_chapter_copy_rate": rate, "words": len(result.overall.text.split()),
                "seconds": saved["seconds"], "model_calls": len(saved["calls"]),
                "fallback": result.overall.fallback,
            })
            reviews.append({
                "case": saved["case"], "mode": saved["mode"],
                "coverage_definition": ["Sopa çarpması", "Yaralanma", "Yardıma gelen insanlar"]
                if saved["case"] == "real" else SENTENCES,
                "note": "Kısa gerçek çıktı yardımı kapsamıyor. Ayrıntılı çıktı yardıma gelenleri kapsıyor. "
                        "Gerçek çıktılar kaynak cümlelerini sıralıyor ve beyzbol ayrıntısını açıkça vermiyor."
                        if saved["case"] == "real" else "Neden, müdahale ve sonuç kaynakla uyumlu.",
            })
    with (output / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "reviews.json").open("x", encoding="utf-8") as stream:
        json.dump({"reviewer": "assistant, no independent human review",
                   "old_short": "User-reported incomplete fragment; no new legacy-model call",
                   "old_detailed": "Exact text and timing not measured",
                   "observations": reviews}, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report(args.output)
    else:
        run(args.output)
