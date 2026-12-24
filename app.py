"""Streamlit frontend for the Two-Stage Hybrid RAG FastAPI backend."""

from __future__ import annotations

import html
import os
import re
from typing import Any

import httpx
import streamlit as st

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
HEALTH_TIMEOUT_SEC = 2.5
QUERY_TIMEOUT_SEC = 90.0  # Covers Render free-tier cold starts (~50s) + LLM call
DEFAULT_TOP_K = 5
MIN_TOP_K = 1
MAX_TOP_K = 20

CITATION_RE = re.compile(r"\[Pillar:\s*[^,\]]+,\s*Page:\s*\d+\]")

SAMPLE_QUESTIONS: list[str] = [
    "How should we protect IAM root user credentials and enforce MFA?",
    "How should organizations manage AWS KMS keys and encrypt data at rest?",
    "What does the Reliability pillar recommend for automated recovery and backups?",
    "How do I configure Azure Cosmos DB multi-region failover?",
]

CUSTOM_CSS = """<style>
.block-container {
  max-width: 820px;
  padding-top: 2.2rem;
  padding-bottom: 5rem;
}
.app-header {
  padding-bottom: 0.9rem;
  margin-bottom: 1.25rem;
  border-bottom: 1px solid #E2E8F0;
}
.app-title {
  font-size: 1.55rem;
  font-weight: 650;
  color: #0F172A;
  margin: 0 0 0.25rem 0;
  letter-spacing: -0.02em;
}
.app-subtitle {
  font-size: 0.94rem;
  color: #475569;
  margin: 0;
}
.status-row {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.85rem;
  color: #334155;
  padding: 0.45rem 0.65rem;
  border: 1px solid #E2E8F0;
  border-radius: 6px;
  background: #FFFFFF;
  margin-bottom: 0.75rem;
}
.status-dot {
  width: 8px;
  height: 8px;
  border-radius: 999px;
  display: inline-block;
  flex-shrink: 0;
}
.status-ok { background: #15803D; }
.status-off { background: #B91C1C; }
.meta-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-top: 0.65rem;
  padding-top: 0.55rem;
  border-top: 1px solid #F1F5F9;
  font-size: 0.78rem;
  color: #64748B;
}
.chip-group {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
}
.cite-chip {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.74rem;
  color: #92400E;
  background: #FFFBEB;
  border: 1px solid #FDE68A;
  padding: 0.12rem 0.45rem;
  border-radius: 4px;
}
.latency-text {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.75rem;
  color: #64748B;
}
.source-card {
  border: 1px solid #E2E8F0;
  border-radius: 6px;
  padding: 0.7rem 0.85rem;
  margin-bottom: 0.55rem;
  background: #F8FAFC;
}
.source-top {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 0.4rem;
  margin-bottom: 0.35rem;
  font-size: 0.8rem;
}
.source-label {
  font-weight: 600;
  color: #0F172A;
}
.source-id {
  font-weight: 400;
  color: #64748B;
}
.source-scores {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.76rem;
  color: #475569;
}
.source-preview {
  font-size: 0.85rem;
  line-height: 1.48;
  color: #334155;
  margin: 0;
}
.sample-hint {
  font-size: 0.8rem;
  color: #64748B;
  margin-top: 0.35rem;
}
</style>"""


# ---------------------------------------------------------------------------
# API helpers (kept pure for easy unit testing)
# ---------------------------------------------------------------------------


def normalize_url(url: str) -> str:
    """Strip whitespace and trailing slashes from an API base URL."""
    return url.strip().rstrip("/")


def check_health(api_url: str, timeout: float = HEALTH_TIMEOUT_SEC) -> dict[str, Any] | None:
    """Return the parsed /health response, or None if the backend is unreachable."""
    base = normalize_url(api_url)
    if not base:
        return None
    try:
        response = httpx.get(f"{base}/health", timeout=timeout)
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else None
    except (httpx.HTTPError, ValueError):
        return None


def _extract_error_detail(response: httpx.Response) -> str:
    """Pull a readable error message from a FastAPI error response."""
    try:
        payload = response.json()
    except ValueError:
        return f"API returned HTTP {response.status_code}."

    detail = payload.get("detail")
    if isinstance(detail, str) and detail.strip():
        return detail.strip()
    return f"API returned HTTP {response.status_code}."


def ask_api(
    api_url: str,
    question: str,
    top_k: int = DEFAULT_TOP_K,
    debug: bool = True,
    timeout: float = QUERY_TIMEOUT_SEC,
) -> tuple[dict[str, Any] | None, str | None]:
    """Call POST /query and return (payload, error_message)."""
    base = normalize_url(api_url)
    if not base:
        return None, "Set a valid API base URL in the sidebar."

    try:
        response = httpx.post(
            f"{base}/query",
            json={"question": question.strip(), "top_k": top_k, "debug": debug},
            timeout=timeout,
        )
    except httpx.TimeoutException:
        return (
            None,
            (
                f"Request timed out after {timeout:.0f}s. "
                "If the backend is waking up from idle, try again in a moment."
            ),
        )
    except httpx.ConnectError:
        return (
            None,
            f"Could not connect to {base}. Start the API with: uvicorn api:app --reload",
        )
    except httpx.HTTPError as exc:
        return None, f"Network error: {exc}"

    if response.status_code >= 400:
        return None, _extract_error_detail(response)

    try:
        data = response.json()
    except ValueError:
        return None, "Received an invalid JSON response from the API."

    if not isinstance(data, dict):
        return None, "Unexpected response format from the API."
    return data, None


def format_answer_markdown(answer: str) -> str:
    """Render inline [Pillar: ..., Page: ...] citations as clean monospace spans."""
    return CITATION_RE.sub(lambda m: f"`{m.group(0)}`", answer)


def format_latency(latency: dict[str, Any]) -> str:
    """Format per-stage latency dictionary into a compact single-line summary."""
    total = float(latency.get("total_ms", 0.0))
    retrieval = float(latency.get("retrieval_ms", 0.0))
    generation = float(latency.get("generation_ms", 0.0))
    return f"{total:.0f} ms total · {retrieval:.1f} ms retrieval · {generation:.0f} ms gen"


# ---------------------------------------------------------------------------
# UI rendering helpers
# ---------------------------------------------------------------------------


@st.cache_data(ttl=10, show_spinner=False)
def _cached_health(api_url: str) -> dict[str, Any] | None:
    return check_health(api_url)


def render_sidebar() -> tuple[str, int, bool]:
    """Render connection and retrieval controls in the sidebar."""
    with st.sidebar:
        st.subheader("Settings")

        api_url = st.text_input(
            "API base URL",
            value=st.session_state.get("api_url", DEFAULT_API_URL),
            placeholder="http://127.0.0.1:8000",
        )
        st.session_state["api_url"] = api_url

        health = _cached_health(api_url)
        if health and health.get("status") == "ok":
            mode = html.escape(str(health.get("mode", "unknown")))
            st.markdown(
                '<div class="status-row">'
                '<span class="status-dot status-ok"></span>'
                f"<span>API online · {mode} mode</span>"
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-row">'
                '<span class="status-dot status-off"></span>'
                "<span>API offline</span>"
                "</div>",
                unsafe_allow_html=True,
            )
            if st.button("Retry connection", use_container_width=True):
                _cached_health.clear()
                st.rerun()

        top_k = st.slider(
            "Top chunks (k)",
            min_value=MIN_TOP_K,
            max_value=MAX_TOP_K,
            value=DEFAULT_TOP_K,
        )
        show_debug = st.toggle("Show retrieved chunks", value=True)

        if st.session_state.get("messages"):
            st.divider()
            if st.button("Clear chat", use_container_width=True):
                st.session_state["messages"] = []
                st.rerun()

        st.divider()
        st.caption(
            "Pipeline: ChromaDB + BM25 → RRF (k=60) → Cross-Encoder → LLM. "
            "In lightweight mode, retrieval runs BM25 + RRF without PyTorch weights."
        )

    return api_url, top_k, show_debug


def render_meta_bar(citations: list[str], latency: dict[str, Any]) -> None:
    """Render citation tags and latency metrics underneath an answer."""
    chips = "".join(
        f'<span class="cite-chip">{html.escape(tag)}</span>' for tag in citations
    )
    chip_html = f'<div class="chip-group">{chips}</div>' if chips else "<div></div>"
    latency_html = (
        f'<span class="latency-text">{html.escape(format_latency(latency))}</span>'
    )
    st.markdown(
        f'<div class="meta-bar">{chip_html}{latency_html}</div>',
        unsafe_allow_html=True,
    )


def render_sources(chunks: list[dict[str, Any]]) -> None:
    """Render retrieved chunks and their scores inside a collapsible expander."""
    with st.expander(f"Retrieved sources ({len(chunks)})"):
        for chunk in chunks:
            pillar = html.escape(str(chunk.get("pillar", "Unknown")))
            page = html.escape(str(chunk.get("page", "?")))
            chunk_id = html.escape(str(chunk.get("chunk_id", "")))
            rrf = float(chunk.get("rrf_score", 0.0))
            rerank = chunk.get("rerank_score")
            score_parts = [f"RRF {rrf:.4f}"]
            if rerank is not None:
                score_parts.append(f"Rerank {float(rerank):.2f}")
            preview = html.escape(str(chunk.get("text_preview", "")))

            scores = " · ".join(score_parts)
            st.markdown(
                f'<div class="source-card">'
                f'<div class="source-top">'
                f'<span class="source-label">{pillar} · p.{page} '
                f'<span class="source-id">({chunk_id})</span></span>'
                f'<span class="source-scores">{scores}</span>'
                f"</div>"
                f'<p class="source-preview">{preview}</p>'
                f"</div>",
                unsafe_allow_html=True,
            )


def render_assistant_entry(entry: dict[str, Any]) -> None:
    """Render a saved assistant response or error message."""
    if entry.get("error"):
        st.error(entry["error"])
        return

    answer = str(entry.get("answer", ""))
    if answer.startswith("INSUFFICIENT_CONTEXT:"):
        st.warning(answer)
    else:
        st.markdown(format_answer_markdown(answer))

    citations = entry.get("citations") or []
    latency = entry.get("latency_ms")
    if isinstance(latency, dict):
        render_meta_bar(citations, latency)

    debug_scores = entry.get("debug_scores")
    if debug_scores:
        render_sources(debug_scores)


def render_empty_state() -> str | None:
    """Show starter questions when the conversation is empty."""
    st.markdown("Try a sample question:")
    cols = st.columns(2)
    picked: str | None = None
    for idx, prompt in enumerate(SAMPLE_QUESTIONS):
        with cols[idx % 2]:
            if st.button(prompt, key=f"sample_{idx}", use_container_width=True):
                picked = prompt
    st.markdown(
        '<p class="sample-hint">'
        "The last question is out of domain and should trigger an INSUFFICIENT_CONTEXT refusal."
        "</p>",
        unsafe_allow_html=True,
    )
    return picked


def main() -> None:
    st.set_page_config(
        page_title="AWS Well-Architected RAG",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    api_url, top_k, show_debug = render_sidebar()

    st.markdown(
        '<div class="app-header">'
        '<h1 class="app-title">AWS Well-Architected RAG</h1>'
        '<p class="app-subtitle">'
        "Grounded answers with page-level citations from the Two-Stage Hybrid RAG API."
        "</p></div>",
        unsafe_allow_html=True,
    )

    messages: list[dict[str, Any]] = st.session_state["messages"]

    for msg in messages:
        avatar = ":material/person:" if msg["role"] == "user" else ":material/layers:"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_assistant_entry(msg)

    chosen_sample: str | None = None
    if not messages:
        chosen_sample = render_empty_state()

    typed_prompt = st.chat_input("Ask about IAM, KMS, S3, reliability, cost, or sustainability...")
    new_question = typed_prompt or chosen_sample

    if new_question:
        messages.append({"role": "user", "content": new_question})
        st.rerun()

    # Fetch answer once after the user message has been added to history.
    if messages and messages[-1]["role"] == "user":
        question = str(messages[-1]["content"])
        with st.chat_message("assistant", avatar=":material/layers:"):
            with st.spinner("Searching and generating answer..."):
                data, err = ask_api(
                    api_url=api_url,
                    question=question,
                    top_k=top_k,
                    debug=show_debug,
                )

            if err:
                entry: dict[str, Any] = {"role": "assistant", "error": err}
            else:
                assert data is not None
                entry = {
                    "role": "assistant",
                    "answer": data.get("answer", ""),
                    "citations": data.get("citations", []),
                    "latency_ms": data.get("latency_ms"),
                    "debug_scores": data.get("debug_scores"),
                }

        messages.append(entry)
        st.rerun()


if __name__ == "__main__":
    main()
