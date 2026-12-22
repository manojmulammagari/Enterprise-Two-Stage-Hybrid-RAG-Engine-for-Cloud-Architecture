"""Production FastAPI REST backend for the Two-Stage Hybrid RAG Engine."""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Literal, TypedDict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src import config
from src.generator import (
    MISSING_API_KEY_MSG,
    extract_citations,
    generate_grounded_answer,
)
from src.ingestion import DocumentChunk, build_indexes
from src.retriever import RetrievedChunk, hybrid_rrf_retrieve, rerank_candidates

logger = logging.getLogger(__name__)
PREVIEW_MAX_CHARS = 240


class IndexState(TypedDict):
    """In-memory index handles populated during application startup."""

    collection: object | None
    bm25_index: object | None
    chunks: list[DocumentChunk] | None


_state: IndexState = {
    "collection": None,
    "bm25_index": None,
    "chunks": None,
}


# ---------------------------------------------------------------------------
# Pydantic request / response schemas
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: Literal["ok"]
    mode: Literal["lightweight", "full"]


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Cloud architecture question.")
    top_k: int = Field(default=config.RERANK_TOP_N, ge=1, le=20)
    debug: bool = Field(default=False, description="Include retrieval scores when true.")


class LatencyMetrics(BaseModel):
    retrieval_ms: float
    generation_ms: float
    total_ms: float


class DebugChunk(BaseModel):
    chunk_id: str
    pillar: str
    page: int
    rrf_score: float
    rerank_score: float | None = None
    text_preview: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    latency_ms: LatencyMetrics
    debug_scores: list[DebugChunk] | None = None


# ---------------------------------------------------------------------------
# Application lifecycle (indexes default PDF once on startup)
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Build retrieval indexes on startup unless SKIP_STARTUP_INDEX=true."""
    skip_index = os.getenv("SKIP_STARTUP_INDEX", "false").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    if skip_index:
        logger.info("SKIP_STARTUP_INDEX=true; skipping startup PDF indexing.")
    elif os.path.exists(config.DEFAULT_PDF_PATH):
        start = time.perf_counter()
        collection, bm25_index, chunks = build_indexes(
            config.DEFAULT_PDF_PATH,
            lightweight=config.LIGHTWEIGHT_MODE,
        )
        _state["collection"] = collection
        _state["bm25_index"] = bm25_index
        _state["chunks"] = chunks
        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
        logger.info(
            "Startup indexing complete: %d chunks (mode=%s) in %.1f ms.",
            len(chunks),
            "lightweight" if config.LIGHTWEIGHT_MODE else "full",
            elapsed_ms,
        )
    else:
        logger.warning("Default PDF not found at '%s'.", config.DEFAULT_PDF_PATH)
    yield


app = FastAPI(
    title="Enterprise Two-Stage Hybrid RAG API",
    description=(
        "Citation-enforced AWS Well-Architected RAG API powered by "
        "ChromaDB + BM25 + RRF (k=60) + Cross-Encoder + LangChain Gemini."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service health and active memory mode ('lightweight' or 'full')."""
    mode: Literal["lightweight", "full"] = (
        "lightweight" if config.LIGHTWEIGHT_MODE else "full"
    )
    return HealthResponse(status="ok", mode=mode)


def _format_debug_scores(chunks: list[RetrievedChunk]) -> list[DebugChunk]:
    """Convert retrieved chunks into compact debug payloads for API inspection."""
    return [
        DebugChunk(
            chunk_id=chunk["chunk_id"],
            pillar=chunk["pillar"],
            page=chunk["page"],
            rrf_score=chunk["rrf_score"],
            rerank_score=chunk.get("rerank_score"),
            text_preview=chunk["text"][:PREVIEW_MAX_CHARS],
        )
        for chunk in chunks
    ]


@app.post("/query", response_model=QueryResponse, tags=["RAG"])
def query_architecture(payload: QueryRequest) -> QueryResponse:
    """Run two-stage hybrid retrieval, grounded LangChain generation, and citation parsing."""
    if _state["chunks"] is None:
        raise HTTPException(
            status_code=503,
            detail="Document index is not loaded. Ensure the source PDF exists at startup.",
        )

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be blank.")

    # Stage 1 (Hybrid RRF) + Stage 2 (Cross-Encoder or lightweight pass-through)
    retrieval_start = time.perf_counter()
    candidates = hybrid_rrf_retrieve(
        query=question,
        collection=_state["collection"],
        bm25_index=_state["bm25_index"],
        chunks=_state["chunks"],
        top_k=max(config.HYBRID_TOP_K, payload.top_k),
    )
    top_chunks = rerank_candidates(
        query=question,
        candidates=candidates,
        top_n=payload.top_k,
        lightweight=config.LIGHTWEIGHT_MODE,
    )
    retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000, 2)

    # Stage 3: Grounded generation via LangChain LCEL
    generation_start = time.perf_counter()
    answer = generate_grounded_answer(question, top_chunks)
    generation_ms = round((time.perf_counter() - generation_start) * 1000, 2)

    if answer == MISSING_API_KEY_MSG:
        raise HTTPException(status_code=503, detail=answer)
    if answer.startswith("ERROR:"):
        raise HTTPException(status_code=502, detail=answer)

    return QueryResponse(
        answer=answer,
        citations=extract_citations(answer),
        latency_ms=LatencyMetrics(
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=round(retrieval_ms + generation_ms, 2),
        ),
        debug_scores=_format_debug_scores(top_chunks) if payload.debug else None,
    )
