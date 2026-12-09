"""Build and search a parent-child index from book page layout JSON."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import chromadb
from chromadb.config import Settings

from .chunking import chunk_page
from .embeddings import E5Embedder

COLLECTION_NAME = "multilingual-e5-small-hierarchical-cosine"
DEFAULT_CHAPTER = "Bölüm belirtilmemiş"
DEFAULT_HEADING = "Başlık belirtilmemiş"
CHAPTER_START = re.compile(r"^(?:Bölüm\s+\d+|\d+\.\s*Bölüm)(?:\b|$)", re.IGNORECASE)


@dataclass(frozen=True)
class Node:
    """One hierarchy node, with a page for text originating from the layout."""

    id: str
    parent_id: str | None
    kind: str
    text: str
    source: str
    page: int | None
    ocr_confidence: float | None = None
    ocr_spans: tuple[tuple[int, int, float], ...] = ()


@dataclass(frozen=True)
class HierarchicalResult:
    """A matched passage and its heading context within the search budget."""

    passage: Node
    heading: Node
    similarity: float
    context: str


def build_hierarchy(
    source: str, layouts: dict[int, Path], *, size: int = 32, overlap: int = 6
) -> list[Node]:
    """Build a book tree using recognized headings in page and reading order."""
    source = source.strip()
    if not source or not layouts or any(number < 1 for number in layouts):
        raise ValueError("Kaynak adı ve pozitif numaralı en az bir sayfa gereklidir.")
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Parça boyutu pozitif, örtüşme ise 0 ile boyut arasında olmalıdır.")

    paragraphs = []
    for page, path in sorted(layouts.items()):
        try:
            with path.open(encoding="utf-8-sig") as stream:
                layout = json.load(stream)
            for block in layout["blocks"]:
                for paragraph in block["paragraphs"]:
                    lines = []
                    for line in paragraph["lines"]:
                        text = " ".join(line["text"].split())
                        if text:
                            lines.append((text, line["heading_candidate"] is True, line.get("confidence")))
                    if lines:
                        paragraphs.append((page, lines))
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Layout JSON yapısı geçersiz: {path}") from error

    identity = json.dumps(
        [source, size, overlap, [(page, [(text, flag) for text, flag, _ in lines])
                                for page, lines in paragraphs]], ensure_ascii=False,
    )
    book_id = sha256(identity.encode("utf-8")).hexdigest()
    nodes: list[Node] = []

    def add(
        kind: str, text: str, parent: Node | None, page: int | None,
        ocr_confidence: float | None = None,
        ocr_spans: tuple[tuple[int, int, float], ...] = (),
    ) -> Node:
        node = Node(
            f"{book_id}:{len(nodes)}", parent.id if parent else None, kind, text, source, page,
            ocr_confidence, ocr_spans
        )
        nodes.append(node)
        return node

    book = add("book", source, None, None)
    chapter = None
    heading = None
    for page, lines in paragraphs:
        body = []
        scores = []
        spans = []
        offset = 0
        for text, is_heading, confidence in [*lines, ("", True, None)]:
            if not is_heading:
                body.append(text)
                if type(confidence) in (int, float) and 0 <= confidence <= 100:
                    scores.append((confidence, len(text.split())))
                    spans.append((offset, offset + len(text), float(confidence)))
                offset += len(text) + 1
                continue
            if body:
                if chapter is None:
                    chapter = add("chapter", DEFAULT_CHAPTER, book, None)
                if heading is None:
                    heading = add("heading", DEFAULT_HEADING, chapter, None)
                mean = (
                    sum(score * weight for score, weight in scores) / sum(weight for _, weight in scores)
                    if scores else None
                )
                paragraph = add("paragraph", " ".join(body), heading, page, mean, tuple(spans))
                for chunk in chunk_page(paragraph.text, source, page, size=size, overlap=overlap):
                    add("passage", chunk.text, paragraph, page)
                body.clear()
                scores.clear()
                spans.clear()
                offset = 0
            if not text:
                continue
            if CHAPTER_START.match(text):
                chapter = add("chapter", text, book, page)
                heading = None
            else:
                if chapter is None:
                    chapter = add("chapter", DEFAULT_CHAPTER, book, None)
                heading = add("heading", text, chapter, page)
    return nodes


class HierarchicalRetriever:
    """Store child vectors and their recoverable parent context in Chroma."""

    def __init__(self, index_dir: Path, embedder: E5Embedder) -> None:
        self._embedder = embedder
        client = chromadb.PersistentClient(
            path=str(index_dir), settings=Settings(anonymized_telemetry=False),
        )
        self._collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
        if self._collection.configuration["hnsw"]["space"] != "cosine":
            raise ValueError("Chroma koleksiyonu kosinüs uzaklığıyla yapılandırılmalıdır.")

    def index(self, nodes: list[Node]) -> None:
        """Upsert only searchable passages, retaining their ancestor IDs and context."""
        by_id = {node.id: node for node in nodes}
        if len(by_id) != len(nodes):
            raise ValueError("Hiyerarşide yinelenen düğüm ID'si var.")
        passages = [node for node in nodes if node.kind == "passage"]
        if not passages:
            return

        siblings: dict[tuple[str | None, int | None], list[Node]] = {}
        for node in nodes:
            if node.kind == "paragraph":
                siblings.setdefault((node.parent_id, node.page), []).append(node)

        metadata = []
        for passage in passages:
            paragraph = by_id[passage.parent_id]
            heading = by_id[paragraph.parent_id]
            chapter = by_id[heading.parent_id]
            neighbors = siblings[(heading.id, passage.page)]
            position = neighbors.index(paragraph)
            nearby = list(reversed(neighbors[:position])) + neighbors[position + 1:]
            metadata.append({
                "source": passage.source,
                "page": passage.page,
                "parent_id": paragraph.id,
                "heading_id": heading.id,
                "heading_text": heading.text,
                "heading_page": heading.page or 0,
                "chapter_id": chapter.id,
                "chapter_text": chapter.text,
                "book_id": chapter.parent_id,
                "nearby_text": "\n".join(node.text for node in nearby),
            })
        documents = [passage.text for passage in passages]
        self._collection.upsert(
            ids=[passage.id for passage in passages],
            embeddings=self._embedder.encode(documents, role="passage"),
            documents=documents,
            metadatas=metadata,
        )

    def search(
        self, query: str, *, top_k: int = 3, context_words: int = 120
    ) -> list[HierarchicalResult]:
        """Return unique page citations and cap the total returned context in words."""
        if top_k < 1 or context_words < 1:
            raise ValueError("Sonuç sayısı ve bağlam bütçesi pozitif olmalıdır.")
        if not query.strip():
            raise ValueError("Arama sorgusu boş olamaz.")
        count = self._collection.count()
        if not count:
            return []

        matches = self._collection.query(
            query_embeddings=self._embedder.encode([query], role="query"),
            n_results=count,
            include=["documents", "metadatas", "distances"],
        )
        selected: list[tuple[Node, Node, float, list[str], str]] = []
        seen: set[tuple[str, int]] = set()
        seen_headings = set()
        remaining = context_words
        for identifier, text, metadata, distance in zip(
            matches["ids"][0], matches["documents"][0], matches["metadatas"][0],
            matches["distances"][0], strict=True,
        ):
            citation = (metadata["source"], metadata["page"])
            if citation in seen:
                continue
            heading = Node(
                metadata["heading_id"], metadata["chapter_id"], "heading",
                metadata["heading_text"], citation[0], metadata["heading_page"] or None,
            )
            heading_words = heading.text.split() if heading.id not in seen_headings else []
            if remaining <= len(heading_words):
                continue
            passage_words = text.split()
            base = (heading_words + passage_words)[:remaining]
            passage = Node(identifier, metadata["parent_id"], "passage", text, *citation)
            selected.append((passage, heading, 1.0 - distance, base, metadata["nearby_text"]))
            remaining -= len(base)
            seen.add(citation)
            seen_headings.add(heading.id)
            if not remaining or len(selected) == top_k:
                break

        results = []
        for passage, heading, similarity, base, nearby in selected:
            extra = nearby.split()[:remaining] if remaining else []
            remaining -= len(extra)
            results.append(HierarchicalResult(passage, heading, similarity, " ".join(base + extra)))
        return results
