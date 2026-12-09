"""Demonstrate grounded and insufficient-evidence answers with local Ollama."""

import argparse
from pathlib import Path

from hierarchical_rag_demo import QUERY, SOURCE, create_layouts

from book_analyzer.embeddings import E5Embedder
from book_analyzer.hierarchical_rag import HierarchicalRetriever, build_hierarchy
from book_analyzer.llm import OllamaClient, OllamaError
from book_analyzer.qa import answer_question

UNSUPPORTED_QUERY = "Sentetik Doğa Kitabı'na göre İstanbul'da 2025 nüfusu kaç kişiydi?"


def main() -> None:
    """Prepare synthetic sources and ask the real model two questions."""
    parser = argparse.ArgumentParser(description="Yerel Ollama ile kaynaklı soru-cevap denemesi.")
    parser.add_argument("--work-dir", type=Path, default=Path("data/index/hierarchical_demo"))
    parser.add_argument("--timeout", type=float, default=120, help="Ollama zaman aşımı, saniye")
    args = parser.parse_args()
    try:
        client = OllamaClient(args.timeout)
        layouts = create_layouts(args.work_dir / "layout")
        retriever = HierarchicalRetriever(args.work_dir / "chroma", E5Embedder())
        retriever.index(build_hierarchy(SOURCE, layouts, size=24, overlap=4))
        for question in (QUERY, UNSUPPORTED_QUERY):
            answer = answer_question(question, retriever, client)
            print(f"Soru: {question}\n{answer.text}\n")
    except (OllamaError, OSError, ValueError) as error:
        parser.exit(1, f"Hata: {error}\n")


if __name__ == "__main__":
    main()
