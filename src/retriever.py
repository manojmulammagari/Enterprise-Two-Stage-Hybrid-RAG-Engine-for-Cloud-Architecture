"""Two-stage hybrid retrieval: ChromaDB + BM25 -> RRF (k=60) -> Cross-Encoder."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import numpy as np

from src.config import (
    DENSE_TOP_K,
    HYBRID_TOP_K,
    LIGHTWEIGHT_MODE,
    RERANK_THRESHOLD,
    RERANK_TOP_N,
    RERANKER_MODEL,
    RRF_K,
    SPARSE_TOP_K,
)
from src.ingestion import DocumentChunk

if TYPE_CHECKING:
    from chromadb import Collection
    from rank_bm25 import BM25Okapi
    from sentence_transformers import CrossEncoder

_reranker: CrossEncoder | None = None


class RetrievedChunk(TypedDict, total=False):
    """Structured candidate chunk returned across retrieval and rerank stages."""

    chunk_id: str
    rrf_score: float
    rerank_score: float | None
    page: int
    pillar: str
    text: str


def _get_reranker() -> CrossEncoder:
    """Lazy-load the Cross-Encoder once so lightweight mode uses zero PyTorch RAM."""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def dense_retrieve(
    query: str,
    collection: Collection | None,
    top_k: int = DENSE_TOP_K,
) -> list[str]:
    """Return top-k chunk IDs by cosine similarity from ChromaDB."""
    if collection is None or top_k <= 0 or not query.strip():
        return []
    total_docs = collection.count()
    if total_docs == 0:
        return []
    results = collection.query(query_texts=[query], n_results=min(top_k, total_docs))
    return list(results["ids"][0])


def sparse_retrieve(
    query: str,
    bm25_index: BM25Okapi | None,
    chunks: list[DocumentChunk],
    top_k: int = SPARSE_TOP_K,
) -> list[str]:
    """Return top-k chunk IDs with positive BM25Okapi keyword overlap."""
    query_tokens = query.lower().split()
    if bm25_index is None or not chunks or top_k <= 0 or not query_tokens:
        return []

    scores = bm25_index.get_scores(query_tokens)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[int(idx)].chunk_id for idx in top_indices if scores[int(idx)] > 0]


def reciprocal_rank_fusion(
    dense_ids: list[str],
    sparse_ids: list[str],
    rrf_k: int = RRF_K,
) -> dict[str, float]:
    """Merge dense and sparse rankings with RRF: score(d) = sum(1 / (k + rank_m(d)))."""
    rrf_scores: dict[str, float] = {}
    for ranked_ids in (dense_ids, sparse_ids):
        for rank, chunk_id in enumerate(ranked_ids):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (
                rrf_k + rank + 1
            )
    return rrf_scores


def hybrid_rrf_retrieve(
    query: str,
    collection: Collection | None,
    bm25_index: BM25Okapi | None,
    chunks: list[DocumentChunk],
    top_k: int = HYBRID_TOP_K,
) -> list[RetrievedChunk]:
    """Stage 1: Run dense + sparse retrieval and fuse candidates using RRF."""
    if top_k <= 0:
        return []

    dense_ids = dense_retrieve(query, collection)
    sparse_ids = sparse_retrieve(query, bm25_index, chunks)
    rrf_scores = reciprocal_rank_fusion(dense_ids, sparse_ids)

    sorted_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
    chunk_map = {c.chunk_id: c for c in chunks}

    return [
        RetrievedChunk(
            chunk_id=chunk_map[cid].chunk_id,
            rrf_score=round(rrf_scores[cid], 6),
            page=chunk_map[cid].page,
            pillar=chunk_map[cid].pillar,
            text=chunk_map[cid].text,
        )
        for cid in sorted_ids
        if cid in chunk_map
    ]


def rerank_candidates(
    query: str,
    candidates: list[RetrievedChunk],
    top_n: int = RERANK_TOP_N,
    threshold: float = RERANK_THRESHOLD,
    lightweight: bool = LIGHTWEIGHT_MODE,
) -> list[RetrievedChunk]:
    """Stage 2: Score (query, chunk) pairs with a Cross-Encoder, or bypass in lightweight mode."""
    if not candidates or top_n <= 0:
        return []

    if lightweight:
        return [
            RetrievedChunk(**candidate, rerank_score=None)
            for candidate in candidates[:top_n]
        ]

    reranker = _get_reranker()
    pairs = [[query, c["text"]] for c in candidates]
    scores = reranker.predict(pairs)

    scored: list[RetrievedChunk] = []
    for candidate, score in zip(candidates, scores, strict=True):
        updated = RetrievedChunk(**candidate)
        updated["rerank_score"] = float(score)
        scored.append(updated)

    reranked = sorted(
        scored,
        key=lambda item: (
            item["rerank_score"] if item["rerank_score"] is not None else float("-inf")
        ),
        reverse=True,
    )
    filtered = [
        c for c in reranked if c["rerank_score"] is not None and c["rerank_score"] >= threshold
    ]
    return (filtered or reranked[:1])[:top_n]
