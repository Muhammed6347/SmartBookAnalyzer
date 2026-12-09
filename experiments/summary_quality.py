"""Sequential, thirty-call summary pilot with source and reference artifacts."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from book_analyzer.hierarchical_rag import Node
from book_analyzer.summarization import summarize_book, summarize_naturally
from experiments.qa_benchmark import MeasuredClient


DOCUMENTS = [
    {"id": "short", "chapters": [
        ["Yağmur suyu çatıdaki oluktan toplandı. Su bez filtreden geçirildi. Süzülen su bahçedeki fidana verildi."]],
     "reference": "Çatıdan toplanan yağmur suyu bezle süzülüp bahçedeki fidana verildi.",
     "facts": ["çatıdan toplama", "bez filtre", "fidana verme"]},
    {"id": "long", "chapters": [
        ["Gözlem ekibi kıyıdaki sazlığın yanına ahşap bir ölçüm çubuğu yerleştirdi ve her sabah su yüksekliğini aynı noktadan kaydetti. "
         "Rüzgârın güçlü estiği günlerde dalgalar okumayı zorlaştırdığı için ekip ölçümü korunaklı küçük koyda tekrarladı ve iki kaydı defterde ayrı tuttu. "
         "Haftanın sonunda ölçümlerin değiştiği görüldü, ancak yağış kaydı bulunmadığından değişimin sebebi hakkında bir sonuç çıkarılmadı."]],
     "reference": "Ekip sazlıkta su yüksekliğini izledi. Rüzgârlı günlerde koyda ek ölçüm yaptı. Yağış verisi olmadan değişimin nedenini belirlemedi.",
     "facts": ["su yüksekliği", "koyda tekrar", "neden belirsiz"]},
    {"id": "multi", "chapters": [
        ["Karton parçaları kare biçiminde kesildi. Kareler pamuk ipiyle bağlandı. İlk denemede yapı yana eğildi."],
        ["Bağlantılara ek ip takıldı. İkinci denemede yapı dengede kaldı. Sonuçlar çizim defterine işlendi."]],
     "reference": "İple bağlanan karton yapı ilk denemede eğildi. Bağlantılar güçlendirildikten sonra dengede kaldı ve sonuçlar kaydedildi.",
     "facts": ["karton ve ip", "ilk eğilme", "ek ip", "denge", "kayıt"]},
]


def nodes_for(document: dict) -> list[Node]:
    """Create source-labelled hierarchy fixtures independent of OCR."""
    source = document["id"]
    nodes = [Node("book", None, "book", source, source, None)]
    for page, paragraphs in enumerate(document["chapters"], 1):
        chapter, heading = f"c{page}", f"h{page}"
        nodes.extend([Node(chapter, "book", "chapter", f"Bölüm {page}", source, page),
                      Node(heading, chapter, "heading", "Gözlem", source, page)])
        nodes.extend(Node(f"p{page}_{index}", heading, "paragraph", text, source, page, 95)
                     for index, text in enumerate(paragraphs))
    return nodes


class LimitedClient(MeasuredClient):
    """Count all attempts across methods before making each sequential request."""

    attempts = 0

    def __init__(self) -> None:
        super().__init__()
        self.context_limit = 8192

    def chat(self, system: str, prompt: str, *, schema: dict) -> str:
        if LimitedClient.attempts >= 30:
            raise RuntimeError("30 yeni model çağrısı bütçesi tükendi.")
        LimitedClient.attempts += 1
        return super().chat(system, prompt, schema=schema)


def run(output: Path) -> None:
    """Save labels before inference and flush each success or failure immediately."""
    output.mkdir(parents=True, exist_ok=False)
    (output / "dataset.json").write_text(json.dumps(DOCUMENTS, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "responses.jsonl").open("x", encoding="utf-8") as stream:
        for document in DOCUMENTS:
            for mode in ("short", "detailed"):
                for method in ("baseline", "natural"):
                    client = LimitedClient()
                    started = perf_counter()
                    row = {"document": document["id"], "mode": mode, "method": method, "error": ""}
                    try:
                        function = summarize_book if method == "baseline" else summarize_naturally
                        result = function(nodes_for(document), client, mode=mode)
                        row["result"] = asdict(result)
                        row["text"] = (" ".join(item.text for item in result.excerpts)
                                       if method == "baseline" else result.overall.text)
                    except Exception as error:
                        row.update(error=str(error), text="", result=None)
                    row.update(seconds=perf_counter() - started, calls=client.calls,
                               attempted_total=LimitedClient.attempts)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    print(f"{document['id']} {mode} {method}: {row['seconds']:.2f}s "
                          f"calls={LimitedClient.attempts} error={row['error']}", flush=True)
    (output / "protocol.json").write_text(json.dumps({
        "model": "qwen3:4b", "num_ctx": 8192, "num_predict": 512, "temperature": 0,
        "think": False, "calls": LimitedClient.attempts, "limit": 30,
        "repeats": 1, "references": "Authored before inference; single-reviewer evaluation",
    }, indent=2), encoding="utf-8")


def repair(output: Path) -> None:
    """Retry only failed short-mode generations after the schema limit correction."""
    rows = [json.loads(line) for line in (output / "responses.jsonl").read_text(
        encoding="utf-8",
    ).splitlines()]
    LimitedClient.attempts = max(row["attempted_total"] for row in rows)
    with (output / "corrections.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            if row["method"] != "natural" or row["mode"] != "short" or not row["error"]:
                continue
            document = next(item for item in DOCUMENTS if item["id"] == row["document"])
            client = LimitedClient()
            started = perf_counter()
            fixed = {**row, "error": ""}
            try:
                result = summarize_naturally(nodes_for(document), client, mode="short")
                fixed.update(result=asdict(result), text=result.overall.text)
            except Exception as error:
                fixed.update(result=None, text="", error=str(error))
            fixed.update(seconds=perf_counter() - started, calls=client.calls,
                         attempted_total=LimitedClient.attempts)
            stream.write(json.dumps(fixed, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"repair {row['document']} calls={LimitedClient.attempts}: {fixed['error']}", flush=True)


def report(output: Path) -> None:
    """Export reviewed content metrics separately from automatic measurements."""
    import csv
    import re
    from statistics import mean

    rows = [json.loads(line) for line in (output / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
    corrections = output / "corrections.jsonl"
    if corrections.exists():
        replacement = {(row["document"], row["mode"], row["method"]): row for row in
                       map(json.loads, corrections.read_text(encoding="utf-8").splitlines())}
        rows = [replacement.get((row["document"], row["mode"], row["method"]), row) for row in rows]
    reviews = json.loads((output / "reviews.json").read_text(encoding="utf-8"))
    metrics = []
    for row in rows:
        document = next(item for item in DOCUMENTS if item["id"] == row["document"])
        review = reviews[row["document"]][row["mode"]][row["method"]]
        result = row["result"]
        citations = [] if result is None else (
            result["excerpts"] if row["method"] == "baseline" else result["overall"]["excerpts"])
        valid = [any(excerpt["source"] == document["id"] and excerpt["page"] == page
                     and excerpt["text"] in text
                     for page, paragraphs in enumerate(document["chapters"], 1) for text in paragraphs)
                 for excerpt in citations]
        sentences = re.split(r"(?<=[.!?])\s+", row["text"].strip()) if row["text"].strip() else []
        chapter_text = ""
        if result is not None:
            if row["method"] == "baseline":
                chapter_text = " ".join(item["text"] for chapter in result["chapters"] for item in chapter["excerpts"])
            else:
                chapter_text = " ".join(stage["text"] for _, stage in result["chapters"])
        chapter_sentences = set(re.split(r"(?<=[.!?])\s+", chapter_text.strip()))
        metrics.append({
            "document": row["document"], "mode": row["mode"], "method": row["method"],
            "error": row["error"], "coverage_review": review["covered"] / len(document["facts"]),
            "supported_claims_review": review["supported"], "unsupported_claims_review": review["unsupported"],
            "supported_claim_rate_review": review["supported"] / (review["supported"] + review["unsupported"])
            if review["supported"] + review["unsupported"] else None,
            "source_page_accuracy": sum(valid) / len(valid) if valid else None,
            "duplicate_sentence_rate": 1 - len(set(sentences)) / len(sentences) if sentences else None,
            "overall_chapter_exact_overlap": sum(text in chapter_sentences for text in sentences) / len(sentences)
            if sentences else None,
            "words": len(row["text"].split()), "seconds": row["seconds"], "model_calls": len(row["calls"]),
            "prompt_tokens": sum(call.get("prompt_tokens") or 0 for call in row["calls"]),
            "output_tokens": sum(call.get("output_tokens") or 0 for call in row["calls"]),
            "language_review": review["language"], "review_note": review["note"],
        })
    def write(name, values):
        with (output / name).open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    write("measurements.csv", metrics)
    summary = []
    for method in ("baseline", "natural"):
        selected = [row for row in metrics if row["method"] == method]
        summary.append({"method": method, "runs": len(selected),
                        "errors": sum(bool(row["error"]) for row in selected),
                        "mean_coverage": mean(row["coverage_review"] for row in selected),
                        "unsupported_claims": sum(row["unsupported_claims_review"] for row in selected),
                        "mean_words": mean(row["words"] for row in selected),
                        "mean_seconds": mean(row["seconds"] for row in selected),
                        "mean_language_review": mean(row["language_review"] for row in selected)})
    write("comparison.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report(args.output)
    elif args.repair:
        repair(args.output)
    else:
        run(args.output)
