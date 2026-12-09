"""Compare flat and hierarchical search over the same synthetic layout pages."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from book_analyzer.chunking import chunk_page
from book_analyzer.embeddings import E5Embedder
from book_analyzer.hierarchical_rag import HierarchicalRetriever, build_hierarchy
from book_analyzer.layout import analyze_page
from book_analyzer.retrieval import LocalRetriever

SOURCE = "Sentetik Doğa Kitabı"
QUERY = "Arılar bitkilerin çoğalmasına nasıl yardımcı olur?"
BUDGET = 60
PAGE_CONTENT = {
    1: (
        "Bölüm 1: Canlılar", "Çiçeklerde Tozlaşma",
        ("Arılar çiçekler arasında dolaşırken polen taşır.",
         "Polen başka bir çiçeğe ulaştığında tozlaşma gerçekleşebilir.",
         "Tozlaşma birçok bitkide tohum ve meyve oluşumunu sağlar."),
    ),
    2: (
        "Bölüm 2: Yeryüzü", "Akarsular ve Deltalar",
        ("Akarsular akış hızı düşünce kum ve çakıl biriktirir.",
         "Nehir denize ulaştığında biriken tortular delta oluşturabilir.",
         "Deltaların biçimi akıntılara ve kıyı koşullarına bağlıdır."),
    ),
}


def create_layouts(directory: Path) -> dict[int, Path]:
    """Generate synthetic Turkish pages and run real Tesseract layout analysis."""
    directory.mkdir(parents=True, exist_ok=True)
    fonts = Path("C:/Windows/Fonts")
    chapter_font = ImageFont.truetype(str(fonts / "arialbd.ttf"), 66)
    heading_font = ImageFont.truetype(str(fonts / "arialbd.ttf"), 56)
    body_font = ImageFont.truetype(str(fonts / "arial.ttf"), 32)
    paths = {}
    for page, (chapter, heading, body) in PAGE_CONTENT.items():
        stem = f"sentetik_sayfa_{page:02}"
        layout_path = directory / f"{stem}_layout.json"
        if not layout_path.is_file():
            image = Image.new("RGB", (1400, 800), "white")
            draw = ImageDraw.Draw(image)
            draw.text((700, 100), chapter, anchor="mm", font=chapter_font, fill="black")
            draw.text((700, 225), heading, anchor="mm", font=heading_font, fill="black")
            for y, text in zip((355, 420, 485), body, strict=True):
                draw.text((95, y), text, font=body_font, fill="black")
            source = directory / f"{stem}.png"
            with source.open("xb") as output:
                image.save(output, format="PNG")
            layout_path = analyze_page(source, directory)["json"]
        paths[page] = layout_path
    return paths


def main() -> None:
    """Index identical recognized text and compare top-one results."""
    parser = argparse.ArgumentParser(description="İki yerel bilgi getirme yöntemini karşılaştır.")
    parser.add_argument("--work-dir", type=Path, default=Path("data/index/hierarchical_demo"))
    args = parser.parse_args()

    pages = create_layouts(args.work_dir / "layout")
    nodes = build_hierarchy(SOURCE, pages, size=24, overlap=4)
    flat_chunks = []
    for page in pages:
        # Replay each OCR line once: headings and paragraphs are both visible to the flat method.
        # Multi-page nodes belong to the page where the layout detected the text.
        text = " ".join(
            node.text for node in nodes
            if node.page == page and node.kind in ("chapter", "heading", "paragraph")
        )
        flat_chunks.extend(chunk_page(text, SOURCE, page, size=24, overlap=4))

    embedder = E5Embedder()
    database = args.work_dir / "chroma"
    flat = LocalRetriever(database, embedder)
    hierarchical = HierarchicalRetriever(database, embedder)
    flat.index(flat_chunks)
    hierarchical.index(nodes)

    print(f"Sorgu: {QUERY}")
    print(f"Her yöntem için bağlam: en çok {BUDGET} sözcük, bir sonuç")
    print(f"İndekslenen parça sayısı: düz={len(flat_chunks)}, "
          f"hiyerarşik={sum(node.kind == 'passage' for node in nodes)}")
    for result in flat.search(QUERY, top_k=1):
        chunk = result.chunk
        context = " ".join(chunk.text.split()[:BUDGET])
        print(f"Düz | {chunk.source}, s. {chunk.page} | {result.similarity:.4f}")
        print(f"  {context}")
    for result in hierarchical.search(QUERY, top_k=1, context_words=BUDGET):
        print(f"Hiyerarşik | {result.passage.source}, s. {result.passage.page} "
              f"| {result.similarity:.4f}")
        print(f"  {result.context}")


if __name__ == "__main__":
    main()
