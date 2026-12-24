"""Unit tests for Streamlit UI helper functions (no server or network required)."""

from __future__ import annotations

import httpx
import pytest

import app


def test_normalize_url() -> None:
    assert app.normalize_url("  http://127.0.0.1:8000/// ") == "http://127.0.0.1:8000"


def test_format_answer_markdown_wraps_citations() -> None:
    raw = "Enforce MFA [Pillar: Security, Page: 42] and back up data [Pillar: Reliability, Page: 108]."
    formatted = app.format_answer_markdown(raw)

    assert "`[Pillar: Security, Page: 42]`" in formatted
    assert "`[Pillar: Reliability, Page: 108]`" in formatted


def test_format_latency() -> None:
    summary = app.format_latency(
        {"retrieval_ms": 14.2, "generation_ms": 642.8, "total_ms": 657.0}
    )
    assert summary == "657 ms total · 14.2 ms retrieval · 643 ms gen"


def test_check_health_success_and_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_ok(url: str, timeout: float) -> httpx.Response:
        assert timeout > 0
        return httpx.Response(
            200,
            json={"status": "ok", "mode": "lightweight"},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx, "get", fake_ok)
    assert app.check_health("http://localhost:8000/") == {
        "status": "ok",
        "mode": "lightweight",
    }

    def fake_down(_url: str, timeout: float) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "get", fake_down)
    assert app.check_health("http://localhost:8000") is None


def test_ask_api_success(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_response = {
        "answer": "Enable Block Public Access [Pillar: Security, Page: 88].",
        "citations": ["[Pillar: Security, Page: 88]"],
        "latency_ms": {"retrieval_ms": 10.5, "generation_ms": 200.0, "total_ms": 210.5},
        "debug_scores": [],
    }

    def fake_post(url: str, json: dict[str, object], timeout: float) -> httpx.Response:
        assert url == "http://localhost:8000/query"
        assert json == {"question": "Secure S3?", "top_k": 5, "debug": True}
        assert timeout > 0
        return httpx.Response(200, json=sample_response)

    monkeypatch.setattr(httpx, "post", fake_post)
    data, err = app.ask_api("http://localhost:8000", "  Secure S3?  ", top_k=5, debug=True)

    assert err is None
    assert data == sample_response


def test_ask_api_error_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_503(_url: str, json: dict[str, object], timeout: float) -> httpx.Response:
        return httpx.Response(503, json={"detail": "GEMINI_API_KEY missing."})

    monkeypatch.setattr(httpx, "post", fake_503)
    data, err = app.ask_api("http://localhost:8000", "IAM?")
    assert data is None
    assert err == "GEMINI_API_KEY missing."

    def fake_connect(_url: str, json: dict[str, object], timeout: float) -> httpx.Response:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", fake_connect)
    data, err = app.ask_api("http://localhost:8000", "IAM?")
    assert data is None
    assert err is not None and "uvicorn api:app --reload" in err

    def fake_timeout(_url: str, json: dict[str, object], timeout: float) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(httpx, "post", fake_timeout)
    data, err = app.ask_api("http://localhost:8000", "IAM?", timeout=30.0)
    assert data is None
    assert err is not None and "timed out" in err
