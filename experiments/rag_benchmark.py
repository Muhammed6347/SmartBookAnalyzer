"""Compare existing flat and parent-child retrieval with labeled synthetic Turkish sources."""

import argparse
import csv
import json
import platform
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from book_analyzer.chunking import chunk_page
from book_analyzer.embeddings import E5Embedder, MODEL_NAME
from book_analyzer.hierarchical_rag import HierarchicalRetriever, build_hierarchy
from book_analyzer.retrieval import LocalRetriever

TOPICS = (
    ("Su Günlüğü", (
        ("Yağmur kabı", "Yağmur ölçüm kabı her sabah saat sekizde boşaltılır.", "Yağmur kabı ne zaman boşaltılır?"),
        ("Tohum deneyi", "Mercimek tohumları çimlenme deneyi için nemli pamukta tutulur.", "Mercimek tohumları hangi ortamda tutulur?"),
        ("Sulama", "Bahçedeki fideler gün batımında damla yöntemiyle sulanır.", "Fideler ne zaman ve hangi yöntemle sulanır?"),
        ("Su saklama", "Toplanan yağmur suyu ışık geçirmeyen kapalı depoda saklanır.", "Yağmur suyu nasıl bir depoda saklanır?"),
    )),
    ("Atölye Defteri", (
        ("Kâğıt uçak", "Geniş kanatlı kâğıt uçak otuz santimetre yüksekliğindeki çizgiden bırakılır.", "Geniş kanatlı uçak hangi yükseklikten bırakılır?"),
        ("Kil kap", "Kil kaplar çatlamamaları için gölgeli rafta yavaşça kurutulur.", "Kil kaplar neden gölgeli rafta kurutulur?"),
        ("Boya", "Doğal boya elde etmek için soğan kabukları yirmi dakika kaynatılır.", "Boya için soğan kabukları kaç dakika kaynatılır?"),
        ("Ölçüm", "Tahta çubuğun uzunluğu metal cetvelle milimetre biriminde ölçülür.", "Tahta çubuk hangi araçla ve birimle ölçülür?"),
    )),
    ("Kıyı Gözlemleri", (
        ("Kuş sayımı", "Kıyıdaki kuş sayımı gün doğumundan hemen sonra yapılır.", "Kıyıdaki kuş sayımı ne zaman yapılır?"),
        ("Kum izleri", "Kumdaki yengeç izleri akşam yükselen dalgalarla silinir.", "Kumdaki yengeç izleri nasıl silinir?"),
        ("Rüzgâr", "Rüzgâr yönü kırmızı kumaş şeridin uzandığı yöne bakılarak belirlenir.", "Rüzgâr yönü hangi işaretle belirlenir?"),
        ("Tuz deneyi", "Deniz suyu buharlaştığında cam tabağın üzerinde tuz kristalleri kalır.", "Deniz suyu buharlaşınca ne kalır?"),
    )),
)
FILLER = (
    "Gözlemler aynı deftere tarih sırasıyla yazılır. Kullanılan araçlar işlemden önce kontrol edilir.",
    "Çalışma sırasında hava durumu ve ortam koşulları da kaydedilir. Sonuçlar başka günlerin kayıtlarıyla karıştırılmaz.",
    "Her işlem bitince malzemeler temizlenir ve yerlerine bırakılır. Yeni ölçüm öncesinde aynı yönergeler okunur.",
)


def dataset() -> tuple[list[dict], list[dict]]:
    """Author exact evidence labels before retrieval, including distant-page questions."""
    pages, questions = [], []
    for document, topics in TOPICS:
        for number, (heading, fact, question) in enumerate(topics, 1):
            # Document size is assigned explicitly, independent of the question labels.
            repetitions = 0 if document == TOPICS[0][0] else (2 if document == TOPICS[1][0] else 5)
            paragraphs = [FILLER[i % len(FILLER)] for i in range(repetitions)]
            paragraphs.insert(min(number - 1, len(paragraphs)), fact)
            pages.append({"source": document, "page": number, "chapter": f"Bölüm {1 if number <= 2 else 2}",
                          "heading": heading, "paragraphs": paragraphs,
                          "length": ("short" if repetitions == 0 else "long" if repetitions == 2 else "multi_section")})
            questions.append({"id": f"q{len(questions)+1:02}", "kind": "detail", "question": question,
                              "answers": [{"source": document, "page": number, "quote": fact}]})
        for first, last in ((1, 4), (2, 3)):
            a, b = topics[first - 1], topics[last - 1]
            questions.append({
                "id": f"q{len(questions)+1:02}", "kind": "cross_section",
                "question": f"{document} belgesinde {a[0].lower()} ve {b[0].lower()} için verilen bilgileri birlikte belirt.",
                "answers": [{"source": document, "page": first, "quote": a[1]},
                            {"source": document, "page": last, "quote": b[1]}],
            })
        questions.append({
            "id": f"q{len(questions)+1:02}", "kind": "overview",
            "question": f"{document} belgesinin ilk ve son bölümündeki uygulamaları anlat.",
            "answers": [{"source": document, "page": 1, "quote": topics[0][1]},
                        {"source": document, "page": 4, "quote": topics[3][1]}],
        })
    return pages, questions


def ranked_metrics(ranked: list[tuple[str, int]], relevant: set[tuple[str, int]], k: int) -> dict:
    """Score unique page citations; missing result slots count as precision misses."""
    if k < 1 or not relevant:
        raise ValueError("Pozitif K ve etiketli ilgili kaynak gerekir.")
    unique = list(dict.fromkeys(ranked))[:k]
    hits = [i for i, item in enumerate(unique, 1) if item in relevant]
    return {"recall": len(hits) / len(relevant), "precision": len(hits) / k,
            "mrr": 1 / hits[0] if hits else 0.0, "hit_rate": float(bool(hits))}


def fit_context(items: list[tuple[str, int, str]], tokenizer, budget: int) -> tuple[list[dict], int]:
    """Use one E5 tokenizer budget for text and citation labels, without padding."""
    if budget < 1:
        raise ValueError("Token bütçesi pozitif olmalıdır.")
    entries = []
    def count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"])
    def serialize(rows: list[dict]) -> str:
        return "\n\n".join(f"[{r['source']}, s. {r['page']}] {r['text']}" for r in rows)
    for source, page, text in items:
        accepted = ""
        for word in text.split():
            trial = (accepted + " " + word).strip()
            if count(serialize(entries + [{"source": source, "page": page, "text": trial}])) > budget:
                break
            accepted = trial
        if accepted:
            entries.append({"source": source, "page": page, "text": accepted})
        if accepted != " ".join(text.split()):
            break
    return entries, count(serialize(entries))


def prepare(pages: list[dict], directory: Path, embedder):
    directory.mkdir()
    flat = LocalRetriever(directory / "chroma", embedder)
    hierarchy = HierarchicalRetriever(directory / "chroma", embedder)
    chunks, nodes = [], []
    for source, _ in TOPICS:
        layouts = {}
        for page in (p for p in pages if p["source"] == source):
            lines = [
                {"text": page["chapter"], "heading_candidate": True},
                {"text": page["heading"], "heading_candidate": True},
            ]
            paragraphs = [{"lines": lines}] + [
                {"lines": [{"text": text, "heading_candidate": False}]} for text in page["paragraphs"]
            ]
            path = directory / f"layout_{len(list(directory.glob('layout_*.json'))):02}.json"
            path.write_text(json.dumps({"blocks": [{"paragraphs": paragraphs}]}, ensure_ascii=False), encoding="utf-8")
            layouts[page["page"]] = path
            text = " ".join([page["chapter"], page["heading"], *page["paragraphs"]])
            chunks.extend(chunk_page(text, source, page["page"], size=32, overlap=6))
        nodes.extend(build_hierarchy(source, layouts, size=32, overlap=6))
    flat.index(chunks)
    hierarchy.index(nodes)
    return flat, hierarchy, len(chunks), sum(n.kind == "passage" for n in nodes)


def run(output: Path, repeats: int) -> None:
    if repeats < 1:
        raise ValueError("Tekrar sayısı pozitif olmalıdır.")
    output.mkdir(parents=True, exist_ok=False)
    pages, questions = dataset()
    (output / "dataset.json").write_text(json.dumps({"pages": pages, "questions": questions},
        ensure_ascii=False, indent=2), encoding="utf-8")
    embedder = E5Embedder()
    flat, hierarchy, flat_count, child_count = prepare(pages, output / "index", embedder)
    tokenizer = embedder._model.tokenizer
    # One unrecorded warm-up for both methods.
    flat.search(questions[0]["question"], top_k=3)
    hierarchy.search(questions[0]["question"], top_k=3, context_words=2000)
    rows, contexts = [], []
    for question in questions:
        relevant = {(a["source"], a["page"]) for a in question["answers"]}
        for k in (1, 3, 5):
            for budget in (128, 256):
                for repeat in range(1, repeats + 1):
                    methods = ("flat", "hierarchical") if repeat % 2 else ("hierarchical", "flat")
                    for method in methods:
                        start = perf_counter()
                        if method == "flat":
                            hits = flat.search(question["question"], top_k=flat_count)
                            unique = {}
                            for h in hits:
                                unique.setdefault((h.chunk.source, h.chunk.page), h.chunk.text)
                            items = [(s, p, text) for (s, p), text in list(unique.items())[:k]]
                        else:
                            hits = hierarchy.search(question["question"], top_k=k, context_words=2000)
                            items = [(h.passage.source, h.passage.page, h.context) for h in hits]
                        retrieval_ms = (perf_counter() - start) * 1000
                        entries, tokens = fit_context(items, tokenizer, budget)
                        total_ms = (perf_counter() - start) * 1000
                        ranked = [(s, p) for s, p, _ in items]
                        context_ranked = [(e["source"], e["page"]) for e in entries]
                        coverage = sum(
                            any(e["source"] == a["source"] and e["page"] == a["page"]
                                and a["quote"] in e["text"] for e in entries)
                            for a in question["answers"]
                        ) / len(question["answers"])
                        rows.append({
                            "question_id": question["id"], "kind": question["kind"], "method": method,
                            "k": k, "token_budget": budget, "repeat": repeat,
                            **ranked_metrics(ranked, relevant, k),
                            "context_recall": ranked_metrics(context_ranked, relevant, k)["recall"],
                            "evidence_coverage": coverage, "context_tokens": tokens,
                            "retrieval_ms": retrieval_ms, "context_ms": total_ms,
                        })
                        if repeat == 1:
                            contexts.append({"question_id": question["id"], "method": method, "k": k,
                                             "token_budget": budget, "ranked": ranked, "context": entries})
        print(question["id"], "tamamlandı", flush=True)
    write_csv(output / "measurements.csv", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], row["k"], row["token_budget"]].append(row)
    summary = []
    for (method, k, budget), values in groups.items():
        summary.append({"method": method, "k": k, "token_budget": budget,
            **{metric: mean(r[metric] for r in values) for metric in
               ("recall", "precision", "mrr", "hit_rate", "context_recall", "evidence_coverage", "context_tokens")},
            "median_retrieval_ms": median(r["retrieval_ms"] for r in values),
            "median_context_ms": median(r["context_ms"] for r in values)})
    write_csv(output / "comparison.csv", summary)
    (output / "contexts.json").write_text(json.dumps(contexts, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "run.json").write_text(json.dumps({
        "dataset": "synthetic", "documents": 3, "pages": len(pages), "questions": len(questions),
        "repeats": repeats, "flat_chunks": flat_count, "child_chunks": child_count,
        "model": MODEL_NAME, "device": str(embedder._model.device),
        "python": platform.python_version(), "chromadb": version("chromadb"),
        "sentence_transformers": version("sentence-transformers"), "rows": len(rows),
        "real_documents": "Doğrulanmış cevap/kaynak etiketleri yok; ölçülmedi.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(output, summary)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(output: Path, summary: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for budget in (128, 256):
        figure, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
        for ax, metric in zip(axes.flat, ("recall", "precision", "mrr", "hit_rate",
                                         "evidence_coverage", "median_retrieval_ms"), strict=True):
            for method, label in (("flat", "Klasik"), ("hierarchical", "Hiyerarşik")):
                data = sorted((r for r in summary if r["method"] == method and r["token_budget"] == budget),
                              key=lambda r: r["k"])
                ax.plot([r["k"] for r in data], [r[metric] for r in data], marker="o", label=label)
            ax.set_title(metric)
            ax.set_xticks([1, 3, 5])
            ax.set_xlabel("K")
            ax.grid(alpha=.2)
            if metric != "median_retrieval_ms":
                ax.set_ylim(0, 1.05)
        axes[0, 0].legend()
        figure.suptitle(f"Sentetik Türkçe retrieval | token üst sınırı {budget}")
        figure.savefig(output / f"comparison_{budget}.png", dpi=150)
        plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Klasik ve hiyerarşik RAG retrieval deneyi")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    run(args.output, args.repeats)

