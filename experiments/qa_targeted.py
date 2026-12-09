"""Twelve-call, sequential QA diagnosis using unchanged 15.1 retrieval contexts."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from unittest.mock import Mock

from book_analyzer.hierarchical_rag import HierarchicalResult, Node
from book_analyzer.llm import OllamaClient
from book_analyzer.qa import answer_question, QA_CONTEXT_LIMIT
from book_analyzer.qa import INSUFFICIENT, _retrieve_sources

DOCUMENT = "095a10bf-c663-4082-9a87-1d1cb5f42fce"
SYNTHETIC = [
    ("supported", "Yağmur başlayınca gözlemciler cihazı nereye taşıdı?",
     "Yağmur başlayınca gözlemciler cihazı cam seraya taşıdı."),
    ("unsupported", "Gözlem cihazı kaç liraya satın alındı?",
     "Cihaz cam seraya taşındı. Cihaz için üç yedek pil getirildi. Satın alma bedeli kaydedilmedi."),
]


class PilotClient(OllamaClient):
    """Persist attempts before sending so retries share a durable ceiling."""

    def __init__(self, output: Path) -> None:
        super().__init__(context_limit=QA_CONTEXT_LIMIT)
        self.output = output
        self.calls = []

    def chat(self, system: str, prompt: str, *, schema: dict) -> str:
        attempts = self.output / "attempts.jsonl"
        previous = attempts.read_text(encoding="utf-8").splitlines() if attempts.exists() else []
        if len(previous) >= 12:
            raise RuntimeError("12 sıralı model çağrısı bütçesi tükendi.")
        call = {"number": len(previous) + 1, "system": system, "input": json.loads(prompt)}
        with attempts.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"number": call["number"]}) + "\n")
        started = perf_counter()
        self.calls.append(call)
        try:
            result = self.chat_with_usage(system, prompt, schema=schema)
            call.update(asdict(result))
            return result.content
        except Exception as error:
            call["error"] = str(error)
            raise
        finally:
            call["seconds"] = perf_counter() - started
            with (self.output / "private/calls.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(call, ensure_ascii=False) + "\n")


def cases():
    records = [json.loads(line) for line in Path(
        "results/text_15_1_verified/private/contexts.jsonl",
    ).read_text(encoding="utf-8").splitlines()]
    output = []
    for record in records:
        if record["case"] != DOCUMENT or record["method"] != "word_32_6":
            continue
        hits = [HierarchicalResult(Node(**hit["passage"]), Node(**hit["heading"]),
                                   hit["similarity"], hit["context"])
                for hit in record["production_replay"]]
        output.append(("accident" if "kaza" in record["question"] else "direction",
                       record["question"], hits))
    return output


def run(output: Path, method: str) -> None:
    """Run only unmeasured cases and preserve every intermediate response."""
    if method == "baseline":
        output.mkdir(parents=True, exist_ok=False)
        (output / "private").mkdir()
    elif not output.is_dir():
        raise ValueError("Önce baseline teşhisi çalıştırılmalıdır.")
    path = output / "private" / f"{method}.jsonl"
    if path.exists():
        raise FileExistsError("Bu yöntem zaten çalıştırıldı.")
    selected = cases()
    if method in ("synthetic", "unsupported"):
        selected = []
        for identifier, question, text in SYNTHETIC:
            if method == "unsupported" and identifier != "unsupported":
                continue
            passage = Node(identifier, "paragraph", "passage", text, "Gözlem Defteri", 3)
            heading = Node("heading", "chapter", "heading", "Gözlem", "Gözlem Defteri", 3)
            selected.append((identifier, question, [HierarchicalResult(passage, heading, 1, text)]))
    if method == "candidate_v2":
        selected = [case for case in selected if case[0] == "accident"]
    with path.open("x", encoding="utf-8") as stream:
        for identifier, question, hits in selected:
            retriever = Mock()
            retriever.search.return_value = hits
            client = PilotClient(output)
            started = perf_counter()
            row = {"id": identifier, "method": method, "error": ""}
            try:
                result = answer_question(question, retriever, client,
                                         strict_grounding=method != "baseline")
                row.update(asdict(result))
            except Exception as error:
                row.update(text="", citations=[], error=str(error))
            row.update(seconds=perf_counter() - started, calls=client.calls)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{identifier} {method}: {row['seconds']:.2f}s, {len(client.calls)} çağrı", flush=True)


def report(output: Path) -> None:
    """Score saved observations without making any new model request."""
    reviews = {
        "baseline:accident": (False, False, True, "Kanıt bulundu; uzun ve ilgisiz ek alıntılardan sonra doğrulayıcı reddetti."),
        "baseline:direction": (True, False, False, "Revire yönü birebir alıntıda ve sayfa 1 kaynağında mevcut."),
        "candidate:accident": (False, False, True, "Model alıntıya kaynakta bulunmayan bir parça ekledi; birebir denetim reddetti."),
        "candidate:direction": (True, False, False, "Revire bilgisi doğru; akıcılık tek sözcükle sınırlı."),
        "candidate_v2:accident": (False, True, False, "Sopa bilgisi var; yüzüne çarpma olayı açık anlatılmadığı için kısmi cevap."),
        "unsupported:unsupported": (True, False, False, "Pil sayısı fiyat yerine kullanılmadı; kaynak dışı soru reddedildi."),
    }
    replay_cases = {identifier: (question, hits) for identifier, question, hits in cases()}
    measured, notes = [], []
    for method in ("baseline", "candidate", "candidate_v2", "unsupported"):
        for line in (output / "private" / f"{method}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            correct, partial, false_rejection, note = reviews[f"{method}:{row['id']}"]
            sources = []
            if row["id"] in replay_cases:
                question, hits = replay_cases[row["id"]]
                retriever = Mock()
                retriever.search.return_value = hits
                sources = list(_retrieve_sources(question, retriever, 3, 120).values())
            source_match = all(any(
                citation["source"] == source and citation["page"] == page and citation["quote"] in text
                for source, page, _, text in sources
            ) for citation in row["citations"]) if row["citations"] else None
            measured.append({
                "case": row["id"], "method": method, "correct_full": correct,
                "partial_answer": partial, "false_rejection": false_rejection,
                "correct_rejection": row["id"] == "unsupported" and row["text"] == INSUFFICIENT,
                "source_match": source_match, "unsupported_answer": False,
                "answer": row["text"] if method != "baseline" or not row["citations"]
                          else "Birebir alıntılar private kaydında",
                "pages": ",".join(str(value) for value in sorted({item["page"] for item in row["citations"]})),
                "seconds": row["seconds"], "model_calls": len(row["calls"]), "error": row["error"],
            })
            notes.append({"case": row["id"], "method": method, "note": note})
    with (output / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(measured[0]))
        writer.writeheader()
        writer.writerows(measured)
    with (output / "reviews.json").open("x", encoding="utf-8") as stream:
        json.dump({"reviewer": "assistant, single review; partial answers count as incorrect",
                   "observations": notes,
                   "attempts": len((output / "attempts.jsonl").read_text().splitlines()),
                   "default_enabled": False}, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("baseline", "candidate", "candidate_v2", "synthetic", "unsupported", "report"), required=True)
    args = parser.parse_args()
    if args.method == "report":
        report(args.output)
    else:
        run(args.output, args.method)
