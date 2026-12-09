"""Run a local Turkish retrieval demo with synthetic source pages."""

import argparse
from pathlib import Path

from book_analyzer.chunking import chunk_page
from book_analyzer.embeddings import E5Embedder
from book_analyzer.retrieval import LocalRetriever

PAGES = [
    ("Fen Notları", 1, "Arılar çiçekler arasında dolaşırken polen taşır. Bu olaya tozlaşma denir. "
     "Tozlaşma birçok bitkinin tohum ve meyve üretmesini sağlar."),
    ("Yer Bilimleri", 2, "Akarsular, taşıdıkları kum ve çakılı akışın yavaşladığı yerlerde biriktirir. "
     "Nehir denize ulaştığında biriken tortular zamanla delta oluşturabilir."),
    ("Gökyüzü Rehberi", 3, "Ay kendi ışığını üretmez. Güneş ışığını yansıtır. "
     "Ay'ın Dünya çevresindeki konumu değiştikçe aydınlık bölümünü farklı biçimlerde görürüz."),
]
DEFAULT_QUERY = "Arılar bitkilerin çoğalmasına nasıl yardımcı olur?"


def main() -> None:
    """Index the synthetic corpus and show ranked results with their sources."""
    parser = argparse.ArgumentParser(description="Sentetik Türkçe sayfalarda yerel arama yap.")
    parser.add_argument("--index-dir", type=Path, default=Path("data/index/retrieval_demo"))
    parser.add_argument("--download-model", action="store_true", help="E5 model indirmesine izin ver.")
    parser.add_argument("--query", default=DEFAULT_QUERY, help="Aranacak Türkçe soru")
    args = parser.parse_args()

    embedder = E5Embedder(download=args.download_model)
    retriever = LocalRetriever(args.index_dir, embedder)
    chunks = [chunk for source, page, text in PAGES
              for chunk in chunk_page(text, source, page, size=18, overlap=5)]
    retriever.index(chunks)
    print(f"Sorgu: {args.query}")
    for rank, result in enumerate(retriever.search(args.query), start=1):
        chunk = result.chunk
        print(f"{rank}. {chunk.source}, s. {chunk.page} | kosinüs: {result.similarity:.4f}")
        print(f"   {chunk.text}")


if __name__ == "__main__":
    main()
