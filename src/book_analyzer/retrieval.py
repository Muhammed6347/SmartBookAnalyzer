"""Index and retrieve page chunks from a local cosine Chroma collection."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import chromadb
from chromadb.config import Settings

from .chunking import Chunk
from .embeddings import E5Embedder

COLLECTION_NAME = "multilingual-e5-small-cosine"


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk and its cosine similarity to the query."""

    chunk: Chunk
    similarity: float


class LocalRetriever:
    """Persist E5 vectors and page metadata in a local Chroma index."""

    def __init__(self, index_dir: Path, embedder: E5Embedder) -> None:
        self._embedder = embedder
        client = chromadb.PersistentClient(
            path=str(index_dir), settings=Settings(anonymized_telemetry=False),
        )
        self._collection = client.get_or_create_collection(
            name=COLLECTION_NAME, configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
        if self._collection.configuration["hnsw"]["space"] != "cosine":
            raise ValueError("Chroma koleksiyonu kosinüs uzaklığıyla yapılandırılmalıdır.")

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Store chunks with deterministic IDs so repeated inserts are idempotent."""
        unique = {}
        for chunk in chunks:
            key = json.dumps([chunk.source, chunk.page, chunk.index, chunk.text], ensure_ascii=False)
            unique[sha256(key.encode("utf-8")).hexdigest()] = chunk
        if not unique:
            return

        documents = [chunk.text for chunk in unique.values()]
        vectors = self._embedder.encode(documents, role="passage")
        self._collection.upsert(
            ids=list(unique), embeddings=vectors, documents=documents,
            metadatas=[
                {"source": chunk.source, "page": chunk.page, "index": chunk.index}
                for chunk in unique.values()
            ],
        )

    def search(self, query: str, *, top_k: int = 3) -> list[SearchResult]:
        """Return the closest chunks in Chroma's cosine-distance order."""
        if top_k < 1:
            raise ValueError("Sonuç sayısı en az 1 olmalıdır.")
        if not query.strip():
            raise ValueError("Arama sorgusu boş olamaz.")
        count = self._collection.count()
        if count == 0:
            return []
        result = self._collection.query(
            query_embeddings=self._embedder.encode([query], role="query"),
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        return [
            SearchResult(
                Chunk(text, metadata["source"], metadata["page"], metadata["index"]),
                1.0 - distance,
            )
            for text, metadata, distance in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True,
            )
        ]
