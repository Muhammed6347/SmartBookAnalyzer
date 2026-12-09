"""Wrap hierarchical retrieval with an optional second-stage reranker."""

from collections.abc import Sequence
from time import perf_counter
from typing import Protocol

from .evren import RerankResult
from .hierarchical_rag import HierarchicalResult, HierarchicalRetriever, Node


class Reranker(Protocol):
    """Protocol satisfied by document rerankers such as EvrenReranker."""

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankResult]:
        """Rank candidate documents by relevance to the query."""


def _split_candidate_body(candidate: HierarchicalResult) -> str:
    """Recover the passage plus nearby text without any leading heading prefix."""
    text = candidate.context.strip()
    heading_prefix = candidate.heading.text.strip() + " "
    if text.startswith(heading_prefix):
        text = text[len(heading_prefix):].strip()
    passage_text = candidate.passage.text.strip()
    if text.startswith(passage_text):
        return text[len(passage_text):].strip()
    return ""


def _budget_results(
    ordered: Sequence[tuple[HierarchicalResult, float]],
    *,
    top_k: int,
    context_words: int,
) -> list[HierarchicalResult]:
    """Re-apply heading deduplication and the global word budget in reranked order."""
    selected: list[tuple[Node, Node, float, list[str], str]] = []
    seen_citations: set[tuple[str, int | None]] = set()
    seen_headings: set[str] = set()
    remaining = context_words

    for candidate, score in ordered:
        citation = (candidate.passage.source, candidate.passage.page)
        if citation in seen_citations:
            continue
        heading = candidate.heading
        heading_words = heading.text.split() if heading.id not in seen_headings else []
        if remaining <= len(heading_words):
            continue
        passage_words = candidate.passage.text.split()
        base = (heading_words + passage_words)[:remaining]
        extra = _split_candidate_body(candidate)
        selected.append((candidate.passage, heading, score, base, extra))
        remaining -= len(base)
        seen_citations.add(citation)
        seen_headings.add(heading.id)
        if not remaining or len(selected) == top_k:
            break

    results: list[HierarchicalResult] = []
    for passage, heading, score, base, nearby in selected:
        extra_words = nearby.split()[:remaining] if remaining and nearby else []
        remaining -= len(extra_words)
        results.append(HierarchicalResult(passage, heading, score, " ".join(base + extra_words)))
    return results


class RerankedHierarchicalRetriever:
    """Fetch top-N unique-page candidates from Chroma and rerank them to top-K."""

    def __init__(
        self,
        base: HierarchicalRetriever,
        reranker: Reranker,
        *,
        candidate_k: int = 10,
    ) -> None:
        if type(candidate_k) is not int or candidate_k < 1:
            raise ValueError("Aday sonuç sayısı (candidate_k) pozitif bir tam sayı olmalıdır.")
        self._base = base
        self._reranker = reranker
        self._candidate_k = candidate_k
        self.last_base_retrieval_ms: float = 0.0
        self.last_rerank_ms: float = 0.0

    def index(self, nodes: list[Node]) -> None:
        """Delegate indexing to the underlying hierarchical retriever."""
        self._base.index(nodes)

    def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        context_words: int = 120,
    ) -> list[HierarchicalResult]:
        """Retrieve candidate passages, rerank them, and cap total context words."""
        if top_k < 1 or context_words < 1:
            raise ValueError("Sonuç sayısı ve bağlam bütçesi pozitif olmalıdır.")
        if not query.strip():
            raise ValueError("Arama sorgusu boş olamaz.")

        candidate_limit = max(self._candidate_k, top_k)
        candidate_budget = max(context_words * candidate_limit, 2000)

        t0 = perf_counter()
        candidates = self._base.search(query, top_k=candidate_limit, context_words=candidate_budget)
        self.last_base_retrieval_ms = (perf_counter() - t0) * 1000.0
        self.last_rerank_ms = 0.0

        if not candidates:
            return []
        if len(candidates) == 1:
            return _budget_results(
                [(candidates[0], candidates[0].similarity)],
                top_k=top_k,
                context_words=context_words,
            )

        t1 = perf_counter()
        ranked = self._reranker.rerank(
            query,
            [candidate.context for candidate in candidates],
            top_n=min(top_k, len(candidates)),
        )
        self.last_rerank_ms = (perf_counter() - t1) * 1000.0

        ordered: list[tuple[HierarchicalResult, float]] = []
        seen_indices: set[int] = set()
        for item in ranked:
            if not (0 <= item.index < len(candidates)) or item.index in seen_indices:
                continue
            seen_indices.add(item.index)
            ordered.append((candidates[item.index], float(item.score)))

        return _budget_results(ordered, top_k=top_k, context_words=context_words)
