"""Fast unit tests for retrieval fusion, citations, guardrails, and FastAPI endpoints."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api
from src import config
from src.generator import (
    INSUFFICIENT_CONTEXT_MSG,
    MISSING_API_KEY_MSG,
    extract_citations,
    generate_grounded_answer,
)
from src.ingestion import PDF_HEADER_ARTIFACT, DocumentChunk, clean_page_text
from src.retriever import RetrievedChunk, reciprocal_rank_fusion, sparse_retrieve


def test_clean_page_text_strips_pdf_artifact() -> None:
    """PDF subtitle artifact (inline or line-wrapped) is removed and whitespace collapsed."""
    raw = (
        f"AWS Well-Architected Framework (2023-04-10) {PDF_HEADER_ARTIFACT}\n"
        f"  Security\t\n***Unable to locate \nsubtitle***   pillar guidance."
    )

    assert clean_page_text(raw) == (
        "AWS Well-Architected Framework (2023-04-10) Security pillar guidance."
    )


def test_reciprocal_rank_fusion_ordering() -> None:
    """RRF (k=60) ranks documents appearing high in both dense and sparse lists highest."""
    dense_ids = ["c_dense_only", "c_both", "c_third"]
    sparse_ids = ["c_both", "c_sparse_only", "c_third"]

    scores = reciprocal_rank_fusion(dense_ids, sparse_ids, rrf_k=60)

    expected_both = (1.0 / 62) + (1.0 / 61)
    assert scores["c_both"] == pytest.approx(expected_both, rel=1e-6)

    ordered = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    assert ordered[0] == "c_both"
    assert ordered[1] == "c_third"


def test_sparse_retrieve_filters_zero_scores() -> None:
    """BM25 sparse retrieval excludes zero-score chunks and handles blank queries."""
    chunks = [
        DocumentChunk(text="AWS S3 encryption", page=10, pillar="Security", chunk_id="c1"),
        DocumentChunk(text="EC2 auto scaling", page=20, pillar="Reliability", chunk_id="c2"),
    ]

    class FakeBM25:
        def get_scores(self, _tokens: list[str]) -> np.ndarray:
            return np.array([2.5, 0.0])

    assert sparse_retrieve("s3", FakeBM25(), chunks, top_k=5) == ["c1"]
    assert sparse_retrieve("   ", FakeBM25(), chunks, top_k=5) == []


def test_extract_citations() -> None:
    """Citation regex extracts unique [Pillar: <Name>, Page: <Num>] tags in order."""
    text = (
        "Enable MFA on the root user [Pillar: Security, Page: 42]. "
        "Automate recovery testing [Pillar: Reliability, Page: 108]. "
        "Duplicate tag [Pillar: Security, Page: 42] and invalid [Page: 99]."
    )

    citations = extract_citations(text)

    assert citations == [
        "[Pillar: Security, Page: 42]",
        "[Pillar: Reliability, Page: 108]",
    ]


def test_generate_grounded_answer_insufficient_context() -> None:
    """Empty retrieved context triggers INSUFFICIENT_CONTEXT without calling the LLM."""
    result = generate_grounded_answer("How do I configure Azure Cosmos DB?", [])

    assert result == INSUFFICIENT_CONTEXT_MSG
    assert result.startswith("INSUFFICIENT_CONTEXT:")


def test_api_health_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """GET /health returns status ok and reflects LIGHTWEIGHT_MODE."""
    monkeypatch.setenv("SKIP_STARTUP_INDEX", "true")
    monkeypatch.setattr(config, "LIGHTWEIGHT_MODE", True)

    with TestClient(api.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "mode": "lightweight"}


def test_api_query_endpoint_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /query validates response schema, citations, latency_ms, and debug_scores."""
    monkeypatch.setenv("SKIP_STARTUP_INDEX", "true")
    monkeypatch.setattr(config, "LIGHTWEIGHT_MODE", True)

    sample_chunk = DocumentChunk(
        text="Block public access on Amazon S3 buckets and enforce SSE-KMS encryption.",
        page=88,
        pillar="Security",
        chunk_id="p88_c12",
    )
    monkeypatch.setitem(api._state, "collection", None)
    monkeypatch.setitem(api._state, "bm25_index", object())
    monkeypatch.setitem(api._state, "chunks", [sample_chunk])

    mock_candidates: list[RetrievedChunk] = [
        RetrievedChunk(
            chunk_id="p88_c12",
            rrf_score=0.032787,
            page=88,
            pillar="Security",
            text=sample_chunk.text,
        )
    ]
    mock_reranked: list[RetrievedChunk] = [
        RetrievedChunk(
            chunk_id="p88_c12",
            rrf_score=0.032787,
            rerank_score=8.42,
            page=88,
            pillar="Security",
            text=sample_chunk.text,
        )
    ]

    monkeypatch.setattr(api, "hybrid_rrf_retrieve", lambda **_kwargs: mock_candidates)
    monkeypatch.setattr(api, "rerank_candidates", lambda **_kwargs: mock_reranked)
    monkeypatch.setattr(
        api,
        "generate_grounded_answer",
        lambda _q, _chunks: (
            "Enable S3 Block Public Access and SSE-KMS [Pillar: Security, Page: 88]."
        ),
    )

    with TestClient(api.app) as client:
        res_normal = client.post(
            "/query",
            json={"question": "How do I secure S3 buckets?", "top_k": 5, "debug": False},
        )
        res_debug = client.post(
            "/query",
            json={"question": "How do I secure S3 buckets?", "top_k": 5, "debug": True},
        )

    assert res_normal.status_code == 200
    body_normal = res_normal.json()
    assert body_normal["citations"] == ["[Pillar: Security, Page: 88]"]
    assert set(body_normal["latency_ms"].keys()) == {
        "retrieval_ms",
        "generation_ms",
        "total_ms",
    }
    assert body_normal["debug_scores"] is None

    assert res_debug.status_code == 200
    body_debug = res_debug.json()
    assert len(body_debug["debug_scores"]) == 1
    assert body_debug["debug_scores"][0]["chunk_id"] == "p88_c12"
    assert body_debug["debug_scores"][0]["rerank_score"] == pytest.approx(8.42)


def test_api_query_error_status_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing API key returns HTTP 503; upstream LLM failure returns HTTP 502."""
    monkeypatch.setenv("SKIP_STARTUP_INDEX", "true")
    monkeypatch.setattr(config, "LIGHTWEIGHT_MODE", True)

    sample_chunk = DocumentChunk(
        text="Use IAM least privilege.",
        page=12,
        pillar="Security",
        chunk_id="p12_c1",
    )
    monkeypatch.setitem(api._state, "collection", None)
    monkeypatch.setitem(api._state, "bm25_index", object())
    monkeypatch.setitem(api._state, "chunks", [sample_chunk])
    monkeypatch.setattr(api, "hybrid_rrf_retrieve", lambda **_kwargs: [])
    monkeypatch.setattr(api, "rerank_candidates", lambda **_kwargs: [])

    monkeypatch.setattr(
        api, "generate_grounded_answer", lambda _q, _chunks: MISSING_API_KEY_MSG
    )
    with TestClient(api.app) as client:
        assert client.post("/query", json={"question": "IAM best practices?"}).status_code == 503

    monkeypatch.setattr(
        api,
        "generate_grounded_answer",
        lambda _q, _chunks: "ERROR: Gemini API call failed (TimeoutError: timed out).",
    )
    with TestClient(api.app) as client:
        assert client.post("/query", json={"question": "IAM best practices?"}).status_code == 502
