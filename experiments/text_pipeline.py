"""Low-cost OCR normalization and chunk retrieval evaluation, without OCR or LLM calls."""

import argparse
import csv
import json
import re
import sqlite3
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter
from uuid import NAMESPACE_URL, uuid5

from book_analyzer.chunking import Chunk
from book_analyzer.embeddings import E5Embedder
from book_analyzer.hierarchical_rag import HierarchicalRetriever, build_hierarchy
from book_analyzer.retrieval import LocalRetriever
from book_analyzer.semantic_hierarchy import build_semantic_hierarchy
from book_analyzer.semantic_retrieval import SemanticIndex
from book_analyzer.sentences import split_sentences
from experiments.rag_benchmark import fit_context

REAL_IDS = ("095a10bf-c663-4082-9a87-1d1cb5f42fce", "aaa8cb11-4a71-4ded-a353-9c0aadd50bd7")
K = 3
CONTEXT_TOKENS = 128
LONG_FACT = (
    "Rasathanedeki ekip şiddetli rüzgâr sırasında çatıdaki ölçüm düzeneğinin bağlantısı "
    "gevşeyip hafif metal halka yere düştüğü için önce deney alanını boşalttı, ardından "
    "yedek bağlantıyı takarak aynı yükseklikte aynı ölçümü yeniden başlattı ve sonuçları "
    "önceki kayıtlarla karıştırmadan ayrı bir deftere yazdı."
)
SYNTHETIC = [
    {"page": 1, "chapter": "Bölüm 1: Rasathane", "paragraphs": [
        [" ".join(LONG_FACT.split()[:18])], [" ".join(LONG_FACT.split()[18:])],
        ["Gözlem gecesi gökyüzü açık kaldı."]],
     "sentences": [LONG_FACT, "Gözlem gecesi gökyüzü açık kaldı."]},
    {"page": 2, "chapter": "Bölüm 1: Rasathane", "paragraphs": [
        ["Dr. Şen 12.05.2026 tarihinde basıncı 3,14 kPa olarak kaydetti.",
         "Basınç artmadı. Ölçüm tekrarlanmadı."]],
     "sentences": ["Dr. Şen 12.05.2026 tarihinde basıncı 3,14 kPa olarak kaydetti.",
                   "Basınç artmadı.", "Ölçüm tekrarlanmadı."]},
    {"page": 3, "chapter": "Bölüm 2: Atölye", "paragraphs": [
        ["Gölge\u00ad", "lik pencerenin önüne kondu. Ankara-İzmir güzergâhı değişmedi.",
         "Usta ölçüleri değiştirmedi. Kutu kırmızıya boyanmadı."]],
     "sentences": ["Gölgelik pencerenin önüne kondu.", "Ankara-İzmir güzergâhı değişmedi.",
                   "Usta ölçüleri değiştirmedi.", "Kutu kırmızıya boyanmadı."]},
    {"page": 4, "chapter": "Bölüm 2: Atölye", "paragraphs": [
        ["İnce kartondan yapılan kutunun kapağı", "pamuk ipiyle bağlandı ve kutu"],
        ["kuzey duvarındaki rafa kaldırıldı.", "Kapak tekrar açılmadı."]],
     "sentences": ["İnce kartondan yapılan kutunun kapağı pamuk ipiyle bağlandı ve kutu "
                   "kuzey duvarındaki rafa kaldırıldı.", "Kapak tekrar açılmadı."]},
]
QUESTIONS = [
    ("s1", "Rasathanede düzenek bozulunca ekip hangi işlemleri yaptı?", [(1, LONG_FACT)]),
    ("s2", "Basınç hangi tarihte ve kaç kPa olarak kaydedildi?",
     [(2, SYNTHETIC[1]["sentences"][0])]),
    ("s3", "Gölgelik nereye kondu?", [(3, SYNTHETIC[2]["sentences"][0])]),
    ("s4", "Kutu neyle bağlandı ve nerede saklandı?", [(4, SYNTHETIC[3]["sentences"][0])]),
    ("s5", "Basınç arttı mı ve kutu kırmızıya boyandı mı?",
     [(2, "Basınç artmadı."), (3, "Kutu kırmızıya boyanmadı.")]),
    ("s6", "Rasathanenin sonucu nasıl kaydedildi ve kutu nereye kaldırıldı?",
     [(1, LONG_FACT), (4, SYNTHETIC[3]["sentences"][0])]),
]
# Reviewed OCR span labels are data for the two user-supplied regression questions.
# They are never used by normalization, chunking or search.
REAL_QUESTIONS = [
    ("accident", "Anlatıcının başına hangi kaza gelmiştir?", 0, 137, 193),
    ("direction", "Öğretmeni anlatıcıyla nereye doğru yürüdü?", 5, 63, 127),
]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read_index(directory: Path, *, database: Path | None = None) -> list[dict]:
    """Read stored document metadata using SQLite mode=ro, without starting Chroma."""
    database = database or directory / "index/chroma.sqlite3"
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        records = {}
        for identifier, key, text, integer, floating in connection.execute(
            "SELECT id,key,string_value,int_value,float_value FROM embedding_metadata ORDER BY id"
        ):
            records.setdefault(identifier, {})[key] = text if text is not None else (
                integer if integer is not None else floating)
    return list(records.values())


def layouts_for(directory: Path) -> tuple[dict, dict[int, Path]]:
    manifest = json.loads((directory / "document.json").read_text(encoding="utf-8"))
    result = {}
    for page in manifest["pages"]:
        stem = f"page_{page['page']:03}"
        if manifest.get("ocr_strategy") == "auto_quality":
            stem += "_auto_quality"
        elif manifest.get("ocr_profile") == "single_column_gray":
            stem += "_single_column_gray"
        elif page["perspective_corrected"]:
            stem += "_rectified"
        result[page["page"]] = directory / "processed" / f"{stem}_layout.json"
    return manifest, result


def full_sentence_rate(texts: list[str], references: list[str]) -> float:
    """Require that each passage starts and ends on an annotated sentence boundary."""
    canonical = " ".join(references)
    starts, ends, offset = set(), set(), 0
    for sentence in references:
        starts.add(offset)
        ends.add(offset + len(sentence))
        offset += len(sentence) + 1
    correct = 0
    for text in texts:
        found = canonical.find(text)
        correct += found in starts and found + len(text) in ends
    return correct / len(texts) if texts else 0.0


def source_word_overlap(origins) -> float:
    """Measure repeated source-word coverage, including original wrapped word pieces."""
    covered = {}
    total = 0
    for origin in origins:
        left, right = origin.normalized.original_span(origin.start, origin.end)
        key = (origin.document_id, origin.paragraph_ids)
        touched = {index for index, match in enumerate(re.finditer(r"\S+", origin.normalized.original))
                   if match.start() < right and match.end() > left}
        covered.setdefault(key, set()).update(touched)
        total += len(touched)
    return 1 - sum(map(len, covered.values())) / total if total else 0.0


def evaluate_case(name, split, source, layouts, document_id, questions, output, embedder,
                  passage_rows, retrieval_rows, private, references=None):
    tokenizer = embedder._model.tokenizer
    def count(text):
        return len(tokenizer("passage: " + text, add_special_tokens=True,
                             truncation=False, verbose=False)["input_ids"])
    start = perf_counter()
    legacy = build_hierarchy(source, layouts)
    legacy_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    candidate = build_semantic_hierarchy(source, layouts, document_id, count)
    candidate_ms = (perf_counter() - start) * 1000
    roots = {node.id: node for node in legacy}
    legacy_passages = [node for node in legacy if node.kind == "passage"]
    candidate_passages = [node for node in candidate.nodes if node.kind == "passage"]
    full_references = references or [
        sentence for node in candidate.nodes if node.kind == "paragraph"
        for sentence in split_sentences(node.text)
    ]
    reference_sentences = [sentence for values in full_references.values() for sentence in values] if (
        isinstance(full_references, dict)) else full_references
    raw_words = sum(len(node.text.split()) for node in legacy if node.kind == "paragraph")
    for method, passages, elapsed in (
        ("word_32_6", legacy_passages, legacy_ms),
        ("sentence_128", candidate_passages, candidate_ms),
    ):
        texts = [node.text for node in passages]
        if method == "word_32_6":
            covered = set()
            duplicates = 0
            for parent in [node for node in legacy if node.kind == "paragraph"]:
                original_words = parent.text.split()
                for index in range(0, len(original_words), 26):
                    for position in range(index, min(index + 32, len(original_words))):
                        key = (parent.id, position)
                        duplicates += key in covered
                        covered.add(key)
                    if index + 32 >= len(original_words):
                        break
            loss = 1 - len(covered) / raw_words if raw_words else 0
            provenance = sum(node.text in roots[node.parent_id].text for node in passages) / len(passages)
            overlap = duplicates / sum(len(text.split()) for text in texts)
        else:
            groups = {}
            total_chars = 0
            for node in passages:
                origin = candidate.origins[node.id]
                key = (node.page, origin.paragraph_ids)
                groups.setdefault(key, (origin.normalized, set()))[1].update(range(origin.start, origin.end))
                total_chars += sum(not char.isspace() for char in node.text)
            covered_chars = sum(sum(not norm.text[index].isspace() for index in indices)
                                for norm, indices in groups.values())
            all_chars = sum(sum(not char.isspace() for char in norm.text) for norm, _ in groups.values())
            loss = 1 - covered_chars / all_chars if all_chars else 0
            overlap = source_word_overlap(candidate.origins.values())
            provenance = mean(bool(candidate.origins[node.id].line_ids)
                              and bool(candidate.origins[node.id].original_text) for node in passages)
        passage_rows.append({
            "case": name, "split": split, "method": method, "passages": len(passages),
            "mean_words": mean(len(text.split()) for text in texts),
            "full_sentence_rate": full_sentence_rate(texts, reference_sentences),
            "fragment_rate": 1 - full_sentence_rate(texts, reference_sentences),
            "unexplained_loss": loss, "overlap_rate": overlap, "source_match": provenance,
            "max_embedding_tokens": max(count(text) for text in texts), "processing_ms": elapsed,
            "boundary_labels": "annotated" if references else "OCR_sentence_proxy",
        })
    index_dir = private / name
    flat = LocalRetriever(index_dir, embedder)
    flat.index([Chunk(node.text, node.source, node.page, index) for index, node in enumerate(legacy_passages)])
    semantic = SemanticIndex(index_dir, embedder)
    semantic.index(candidate)
    # Production hierarchical behavior is replayed only on a new experimental index.
    production = HierarchicalRetriever(index_dir, embedder)
    production.index(legacy)
    for identifier, question, evidence in questions:
        for method in ("word_32_6", "sentence_128"):
            started = perf_counter()
            if method == "word_32_6":
                hits = flat.search(question, top_k=K)
                items = [(hit.chunk.source, hit.chunk.page, hit.chunk.text) for hit in hits]
            else:
                hits = semantic.search(question, top_k=K)
                items = [(hit.metadata["source"], hit.metadata["page"], hit.text) for hit in hits]
            retrieval_ms = (perf_counter() - started) * 1000
            context, tokens = fit_context(items, tokenizer, CONTEXT_TOKENS)
            relevant_pages = {page for page, text in evidence}
            hit_pages = {page for _, page, _ in items}
            evidence_hits = sum(any(page == number and text in body for _, number, body in items)
                                for page, text in evidence) / len(evidence)
            coverage = sum(any(page == row["page"] and text in row["text"] for row in context)
                           for page, text in evidence) / len(evidence)
            retrieval_rows.append({
                "case": name, "split": split, "question": identifier, "method": method,
                "k": K, "context_budget": CONTEXT_TOKENS,
                "recall_at_k": len(relevant_pages & hit_pages) / len(relevant_pages),
                "evidence_in_passage": evidence_hits, "context_evidence": coverage,
                "context_tokens": tokens, "retrieval_ms": retrieval_ms,
            })
            # Book text remains private. Public measurements contain only IDs and numbers.
            with (private / "contexts.jsonl").open("a", encoding="utf-8") as stream:
                replay = production.search(question, top_k=K, context_words=120) if method == "word_32_6" else []
                stream.write(json.dumps({"case": name, "question": question, "method": method,
                    "context": context, "production_replay": [asdict(hit) for hit in replay]},
                    ensure_ascii=False) + "\n")


def run(output: Path):
    output.mkdir(parents=True, exist_ok=False)
    private = output / "private"
    private.mkdir()
    synthetic_dir = private / "layouts"
    synthetic_dir.mkdir()
    layouts = {}
    for page in SYNTHETIC:
        paragraphs = [{"lines": [{"text": page["chapter"], "heading_candidate": True}]}]
        paragraphs += [{"lines": [{"text": line, "heading_candidate": False, "confidence": 95}
                                  for line in paragraph]} for paragraph in page["paragraphs"]]
        layouts[page["page"]] = synthetic_dir / f"{page['page']}.json"
        layouts[page["page"]].write_text(json.dumps({"blocks": [{"paragraphs": paragraphs}]},
                                                  ensure_ascii=False), encoding="utf-8")
    (output / "synthetic_labels.json").write_text(json.dumps(
        {"pages": SYNTHETIC, "questions": QUESTIONS}, ensure_ascii=False, indent=2), encoding="utf-8")
    embedder = E5Embedder()
    passage_rows, retrieval_rows, diagnostics = [], [], []
    evaluate_case("synthetic", "independent", "Rasathane ve Atölye", layouts,
                  str(uuid5(NAMESPACE_URL, "text-15-1-independent")), QUESTIONS, output, embedder,
                  passage_rows, retrieval_rows, private,
                  references={page["page"]: page["sentences"] for page in SYNTHETIC})
    for identifier in REAL_IDS:
        directory = Path("data/processed/api_documents") / identifier
        manifest, paths = layouts_for(directory)
        protected = list(directory.rglob("*"))
        before = {str(path): digest(path) for path in protected if path.is_file()}
        stored = read_index(directory)
        nodes = build_hierarchy(manifest["title"], paths)
        actual = sorted(row["chroma:document"] for row in stored)
        reproduced = sorted(node.text for node in nodes if node.kind == "passage")
        paragraphs = [node for node in nodes if node.kind == "paragraph"]
        questions = [(key, question, [(paragraphs[index].page, paragraphs[index].text[start:end])])
                     for key, question, index, start, end in REAL_QUESTIONS]
        evaluate_case(identifier, "real_regression", manifest["title"], paths, identifier,
                      questions, output, embedder, passage_rows, retrieval_rows, private)
        diagnostics.append({
            "document_id": identifier, "layout_files": [path.name for path in paths.values()],
            "stored_passages": len(stored), "reproduced_matches_stored": actual == reproduced,
            "all_files_unchanged": before == {str(path): digest(path) for path in directory.rglob("*") if path.is_file()},
            "layout_sha256": {path.name: digest(path) for path in paths.values()},
            "database_read": "SQLite URI mode=ro; no production Chroma client",
        })
    write_csv(output / "passages.csv", passage_rows)
    write_csv(output / "retrieval.csv", retrieval_rows)
    (output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    summary = []
    for split in ("independent", "real_regression"):
        for method in ("word_32_6", "sentence_128"):
            selected = [row for row in retrieval_rows if row["split"] == split and row["method"] == method]
            summary.append({"split": split, "method": method, "questions": len(selected),
                **{field: mean(row[field] for row in selected) for field in
                   ("recall_at_k", "evidence_in_passage", "context_evidence", "context_tokens", "retrieval_ms")}})
    write_csv(output / "comparison.csv", summary)
    save_inspection(output)
    print(json.dumps(summary, indent=2))


def save_inspection(output: Path) -> None:
    """Derive diagnostics from saved retrieval calls, without a new model request."""
    rows, statistics = [], []
    for line in (output / "private/contexts.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["case"] == "synthetic" or record["method"] != "word_32_6":
            continue
        directory = Path("data/processed/api_documents") / record["case"]
        manifest, paths = layouts_for(directory)
        paragraphs = [node for node in build_hierarchy(manifest["title"], paths) if node.kind == "paragraph"]
        key, _, index, start, end = next(row for row in REAL_QUESTIONS if row[1] == record["question"])
        evidence = paragraphs[index].text[start:end]
        rows.append({
            "document_id": record["case"], "question_id": key,
            "evidence_present": any(evidence in hit["context"] for hit in record["production_replay"]),
            "context_words": sum(len(hit["context"].split()) for hit in record["production_replay"]),
        })
    for identifier in REAL_IDS:
        _, paths = layouts_for(Path("data/processed/api_documents") / identifier)
        for path in paths.values():
            payload = json.loads(path.read_text(encoding="utf-8"))
            paragraphs = [paragraph for block in payload["blocks"] for paragraph in block["paragraphs"]]
            lines = [line for paragraph in paragraphs for line in paragraph["lines"]]
            words = [word for line in lines for word in line["words"]]
            statistics.append({
                "document_id": identifier, "layout": path.name, "width": payload["width"],
                "height": payload["height"], "language": payload["language"],
                "ocr_config": payload.get("ocr_config"), "blocks": len(payload["blocks"]),
                "paragraphs": len(paragraphs), "lines": len(lines), "word_count": len(words),
                "mean_word_confidence": mean(word["confidence"] for word in words),
            })
    write_csv(output / "production_replay.csv", rows)
    with (output / "layout_diagnostics.json").open("x", encoding="utf-8") as stream:
        json.dump(statistics, stream, ensure_ascii=False, indent=2)
    with (output / "protocol.json").open("x", encoding="utf-8") as stream:
        json.dump({
            "embedding": "intfloat/multilingual-e5-small", "device": "cpu", "download": False,
            "llm_calls": 0, "ocr_calls": 0, "top_k": K, "context_tokens": CONTEXT_TOKENS,
            "baseline": "original hierarchy, word size=32 overlap=6",
            "candidate": "NFC + conservative wrap handling, 128 E5 input tokens, 1 sentence overlap",
            "retrieval": "shared passage-level cosine ranking and fit_context word-boundary budget",
            "real_labels": REAL_QUESTIONS, "repeats": 1,
        }, stream, ensure_ascii=False, indent=2)


def rescore_overlap(output: Path) -> None:
    """Recompute comparable source-word overlap from saved ranges without embedding calls."""
    from dataclasses import replace
    with (output / "passages.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if row["method"] != "sentence_128":
            continue
        name = row["case"]
        if name == "synthetic":
            source = "Rasathane ve Atölye"
            layouts = {page["page"]: output / "private/layouts" / f"{page['page']}.json" for page in SYNTHETIC}
            identifier = str(uuid5(NAMESPACE_URL, "text-15-1-independent"))
        else:
            manifest, layouts = layouts_for(Path("data/processed/api_documents") / name)
            source, identifier = manifest["title"], name
        # No tokenizer/model is needed to reconstruct normalization maps for entire groups.
        hierarchy = build_semantic_hierarchy(source, layouts, identifier, len, max_tokens=10**9)
        groups = {origin.paragraph_ids: origin for origin in hierarchy.origins.values()}
        records = read_index(output, database=output / "private" / name / "chroma.sqlite3")
        ranges = [
            replace(groups[tuple(json.loads(record["paragraph_ids"]))],
                    start=record["normalized_start"], end=record["normalized_end"])
            for record in records if "original_text" in record
        ]
        row["overlap_rate"] = source_word_overlap(ranges)
    write_csv(output / "passages_rescored.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rescore-overlap", action="store_true")
    args = parser.parse_args()
    if args.rescore_overlap:
        rescore_overlap(args.output)
    else:
        run(args.output)
