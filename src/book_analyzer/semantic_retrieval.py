"""Explicit experimental Chroma collection exposing normalized and original text separately."""

import json
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings

from .embeddings import E5Embedder
from .semantic_hierarchy import SemanticHierarchy

COLLECTION_NAME = "multilingual-e5-small-sentence-15-1"


@dataclass(frozen=True)
class SemanticMatch:
    """A search representation and its unchanged, explicitly separate OCR evidence."""

    id: str
    text: str
    original_text: str
    metadata: dict
    similarity: float

    def original_quote(self, start: int, end: int) -> str:
        """Resolve a normalized substring to unchanged OCR, which may differ visibly."""
        if not 0 <= start < end <= len(self.text):
            raise ValueError("Alıntı aralığı geçersiz.")
        ranges = json.loads(self.metadata["char_ranges"])
        return self.original_text[ranges[start][0]:ranges[end - 1][1]]


class SemanticIndex:
    """Index candidate passages in an experiment directory, never an existing book index."""

    def __init__(self, directory: Path, embedder: E5Embedder) -> None:
        if any(part.casefold() == "api_documents" for part in directory.resolve().parts):
            raise ValueError("Aday indeks mevcut kitap klasöründe oluşturulamaz.")
        self.embedder = embedder
        client = chromadb.PersistentClient(path=str(directory), settings=Settings(anonymized_telemetry=False))
        self.collection = client.get_or_create_collection(
            COLLECTION_NAME, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None,
        )

    def index(self, hierarchy: SemanticHierarchy) -> None:
        """Persist identity and raw evidence with each normalized embedding."""
        by_id = {node.id: node for node in hierarchy.nodes}
        passages = [node for node in hierarchy.nodes if node.kind == "passage"]
        if not passages:
            return
        metadata = []
        for node in passages:
            origin = hierarchy.origins[node.id]
            paragraph = by_id[node.parent_id]
            heading = by_id[paragraph.parent_id]
            chapter = by_id[heading.parent_id]
            left, _ = origin.normalized.original_span(origin.start, origin.end)
            metadata.append({
                "source": node.source, "page": node.page, "document_id": origin.document_id,
                "parent_id": node.parent_id, "heading_id": heading.id, "chapter_id": chapter.id,
                "chapter_text": chapter.text, "heading_text": heading.text,
                "original_text": origin.original_text,
                "line_ids": json.dumps(origin.line_ids), "paragraph_ids": json.dumps(origin.paragraph_ids),
                "normalized_start": origin.start, "normalized_end": origin.end,
                "complete": origin.complete, "edits": json.dumps(origin.normalized.edits),
                "low_confidence": origin.low_confidence,
                "char_ranges": json.dumps([(start - left, end - left)
                    for start, end in origin.normalized.origins[origin.start:origin.end]]),
            })
        self.collection.upsert(
            ids=[node.id for node in passages], documents=[node.text for node in passages],
            embeddings=self.embedder.encode([node.text for node in passages], role="passage"),
            metadatas=metadata,
        )

    def search(self, question: str, *, top_k: int = 3) -> list[SemanticMatch]:
        """Return both representations without presenting normalized text as a raw quote."""
        if not question.strip() or top_k < 1:
            raise ValueError("Soru boş olamaz ve sonuç sayısı pozitif olmalıdır.")
        count = self.collection.count()
        if not count:
            return []
        result = self.collection.query(
            query_embeddings=self.embedder.encode([question], role="query"),
            n_results=min(top_k, count), include=["documents", "metadatas", "distances"],
        )
        return [SemanticMatch(identifier, text, metadata["original_text"], metadata, 1 - distance)
                for identifier, text, metadata, distance in zip(
                    result["ids"][0], result["documents"][0], result["metadatas"][0],
                    result["distances"][0], strict=True)]
