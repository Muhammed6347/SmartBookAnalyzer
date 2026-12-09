"""Summarize the synthetic book with the local Ollama model."""

import argparse
from pathlib import Path

from hierarchical_rag_demo import SOURCE, create_layouts

from book_analyzer.hierarchical_rag import build_hierarchy
from book_analyzer.llm import OllamaClient, OllamaError
from book_analyzer.summarization import Excerpt, SummarySelectionError, summarize_book


def print_excerpts(excerpts: tuple[Excerpt, ...]) -> None:
    for excerpt in excerpts:
        print(f"- {excerpt.text} [{excerpt.source}, s. {excerpt.page}]")


def main() -> None:
    """Run a real local extractive summary for both synthetic chapters."""
    parser = argparse.ArgumentParser(description="Sentetik kitabı yerel Ollama ile özetle.")
    parser.add_argument("--mode", choices=("short", "detailed"), default="short")
    parser.add_argument("--work-dir", type=Path, default=Path("data/index/hierarchical_demo"))
    parser.add_argument("--timeout", type=float, default=120, help="Ollama zaman aşımı, saniye")
    args = parser.parse_args()
    try:
        client = OllamaClient(args.timeout)
        pages = create_layouts(args.work_dir / "layout")
        summary = summarize_book(build_hierarchy(SOURCE, pages), client, mode=args.mode)
    except (OSError, ValueError, OllamaError, SummarySelectionError) as error:
        parser.exit(1, f"Hata: {error}\n")
    for chapter in summary.chapters:
        print(chapter.chapter.text)
        print_excerpts(chapter.excerpts)
    print("\nGenel kitap özeti")
    print_excerpts(summary.excerpts)


if __name__ == "__main__":
    main()
