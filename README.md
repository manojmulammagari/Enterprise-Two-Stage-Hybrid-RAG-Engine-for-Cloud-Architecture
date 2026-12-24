# Enterprise Two-Stage Hybrid RAG Engine for Cloud Architecture

[![CI](https://github.com/manojmulammagari/Enterprise-Two-Stage-Hybrid-RAG-Engine-for-Cloud-Architecture/actions/workflows/ci.yml/badge.svg)](https://github.com/manojmulammagari/Enterprise-Two-Stage-Hybrid-RAG-Engine-for-Cloud-Architecture/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-LCEL-1C3C3C?logo=langchain&logoColor=white)](https://python.langchain.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit_App-FF4B4B?logo=streamlit&logoColor=white)](https://enterprise-two-stage-hybrid-rag-engine-for-cloud-architecture.streamlit.app/)
[![Live API](https://img.shields.io/badge/Live_API-Swagger_Docs-46E3B7?logo=render&logoColor=black)](https://hybrid-rag-api-3aq7.onrender.com/docs)

A production FastAPI, LangChain, and Streamlit RAG system built over the **850+ page AWS Well-Architected Framework**. It pairs dense semantic search, sparse BM25 keyword matching, Reciprocal Rank Fusion (`k=60`), and Cross-Encoder re-ranking to reduce vocabulary mismatch and context dilution. Every response enforces `[Pillar: <Name>, Page: <Num>]` inline citations, returns `INSUFFICIENT_CONTEXT` on out-of-domain queries, and reports per-stage retrieval and generation latency in milliseconds.

---

## Try It Live

| Surface | URL |
|---|---|
| **Chat UI (Streamlit)** | [enterprise-two-stage-hybrid-rag-engine-for-cloud-architecture.streamlit.app](https://enterprise-two-stage-hybrid-rag-engine-for-cloud-architecture.streamlit.app/) |
| **API Docs (Swagger UI)** | [hybrid-rag-api-3aq7.onrender.com/docs](https://hybrid-rag-api-3aq7.onrender.com/docs) |
| **Health Check** | [hybrid-rag-api-3aq7.onrender.com/health](https://hybrid-rag-api-3aq7.onrender.com/health) |
| **API Base URL** | `https://hybrid-rag-api-3aq7.onrender.com` |

**Example query to try immediately:**
> `How should we protect IAM root user credentials and enforce MFA?`

> **Cold-start note:** The Render free-tier API spins down after inactivity. The first request after idle takes **~50 seconds** to wake up; subsequent queries respond quickly.

---

## Why Two-Stage Hybrid RAG?

Single bi-encoder vector search struggles on dense technical documentation for three predictable reasons:

| Failure Mode | Why It Happens | How This Engine Solves It |
|---|---|---|
| **Vocabulary Mismatch** | Dense embeddings blur exact acronyms (`IAM`, `KMS`, `SCP`, `S3`) into broad concepts | `BM25Okapi` sparse retrieval boosts exact lexical matches alongside `ChromaDB` semantic search |
| **Scale Mismatch & Noise** | Raw cosine distances and unbounded BM25 scores cannot be added directly | **Reciprocal Rank Fusion (RRF, `k=60`)** normalizes both lists purely by rank |
| **Context Dilution** | Unranked chunks waste tokens and degrade LLM grounding | A **Cross-Encoder** (`ms-marco-MiniLM-L-6-v2`) attends over `(query, chunk)` pairs to keep only the top `k` chunks |

---

## System Architecture

```mermaid
flowchart TD
    UI["Streamlit Chat UI (app.py)"] --> Q["FastAPI Backend (POST /query)"]
    Q --> D["Dense Retrieval: ChromaDB (all-MiniLM-L6-v2, Top 25)"]
    Q --> S["Sparse Retrieval: BM25Okapi (Acronyms & Keywords, Score > 0, Top 25)"]
    D --> RRF["Stage 1: Reciprocal Rank Fusion (RRF, k=60, Top 10)"]
    S --> RRF
    RRF --> MODE{"LIGHTWEIGHT_MODE?"}
    MODE -- "false (Full)" --> CE["Stage 2: Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2, Top K)"]
    MODE -- "true (512 MB Render)" --> PASS["Pass-Through Top K (Skip PyTorch Weights)"]
    CE --> LCEL["Stage 3: LangChain LCEL (ChatPromptTemplate | LLM | StrOutputParser)"]
    PASS --> LCEL
    LCEL --> OUT["Grounded Answer + Extracted Citations + Latency Metrics"]
```

**How scoring and grounding work:**
1. **PDF Ingestion:** Pages are extracted with known header artifacts stripped (`***Unable to locate subtitle***`) and chunked with a pillar-aware sliding window (`CHUNK_SIZE=900`, `CHUNK_OVERLAP=150`).
2. **Stage 1 (Recall):** Both retrieval legs return ranked candidate IDs. RRF fuses them with $\text{score}(d) = \sum_{m \in \{\text{dense},\text{sparse}\}} \frac{1}{60 + \text{rank}_m(d)}$. Zero-score BM25 hits are discarded so unrelated text never enters the candidate pool.
3. **Stage 2 (Precision):** In full mode, the Cross-Encoder re-scores the top-10 RRF candidates jointly with the query and filters chunks below `RERANK_THRESHOLD` (`-5.0`). If every chunk falls below the threshold, the single highest-scoring chunk is retained as a fallback.
4. **Stage 3 (Grounded Synthesis):** A deterministic (`temperature=0.0`) LangChain LCEL chain (`prompt | llm | StrOutputParser`) instructs the LLM (Gemini by default, Groq optional) to answer strictly from retrieved excerpts and end each claim with `[Pillar: <Name>, Page: <Num>]`. Empty contexts immediately return `INSUFFICIENT_CONTEXT` without calling the LLM.

---

## Evaluation & Benchmark Results

The LLM-as-a-Judge A/B benchmark in [`src/evaluator.py`](src/evaluator.py) compares **Naive vector-only RAG** against **Two-Stage Hybrid RAG** over the 20 questions in [`data/eval_benchmark.json`](data/eval_benchmark.json) (15 in-domain AWS Well-Architected questions + 5 out-of-domain traps).

**Verified Results** (`data/wellarchitected-framework-2023-04-10.pdf`, `LIGHTWEIGHT_MODE=false`, LLM & judge via Groq `openai/gpt-oss-120b`):

| Evaluation Metric | Naive RAG (Baseline) | Hybrid RAG (This Engine) | Δ Impact |
|---|:---:|:---:|---|
| Citation Compliance | 0% | **67%** | +67 pts |
| Context Grounding Score | 68.5 / 100 | **70.0 / 100** | +1.6 pts |
| Out-of-Domain Refusal Rate | 0% | **100%** | +100 pts |

To reproduce the benchmark locally:

```bash
# Recommended for full benchmark runs to avoid Gemini's 20 requests/day free-tier limit:
export LLM_PROVIDER=groq
export GROQ_API_KEY=your-groq-api-key-here
export GROQ_MODEL=openai/gpt-oss-120b

python -m src.evaluator
```

Outputs are written to `data/benchmark_results.csv` and `data/benchmark_results.md` (gitignored).

---

## API Reference

### `GET /health`
Returns service readiness and active memory mode.

```json
{"status": "ok", "mode": "lightweight"}
```

### `POST /query`
Executes hybrid retrieval, optional Cross-Encoder re-ranking, and grounded answer generation.

**Request**
```json
{
  "question": "How should we protect IAM root user credentials and enforce MFA?",
  "top_k": 5,
  "debug": true
}
```

**Response (`200 OK`)**
```json
{
  "answer": "Lock away root user access keys and enforce MFA for the root user [Pillar: Security, Page: 88].",
  "citations": ["[Pillar: Security, Page: 88]"],
  "latency_ms": {
    "retrieval_ms": 14.2,
    "generation_ms": 642.8,
    "total_ms": 657.0
  },
  "debug_scores": [
    {
      "chunk_id": "p88_c12",
      "pillar": "Security",
      "page": 88,
      "rrf_score": 0.032787,
      "rerank_score": 8.42,
      "text_preview": "Secure AWS account root user access and enable MFA..."
    }
  ]
}
```

*When `debug` is `false`, `debug_scores` is `null`.*

**Error Responses**

| Status | Meaning |
|---|---|
| `422` | Empty/whitespace `question` or `top_k` outside `1..20` |
| `502` | Upstream LLM API error (network timeout, quota, SDK failure) |
| `503` | Document index not loaded or required LLM API key not configured |

### `curl` Smoke Tests

**Live Render API:**
```bash
curl https://hybrid-rag-api-3aq7.onrender.com/health

curl -X POST https://hybrid-rag-api-3aq7.onrender.com/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How should we protect IAM root user credentials and enforce MFA?", "top_k": 5, "debug": true}'
```

**Local API:**
```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How should we protect IAM root user credentials and enforce MFA?", "top_k": 5, "debug": true}'
```

---

## Quickstart (Local `.venv`, FastAPI & Streamlit)

```bash
# 1. Clone and enter the repository
git clone https://github.com/manojmulammagari/Enterprise-Two-Stage-Hybrid-RAG-Engine-for-Cloud-Architecture.git
cd Enterprise-Two-Stage-Hybrid-RAG-Engine-for-Cloud-Architecture

# 2. Create and activate a Python 3.11+ virtual environment
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

# 3. Install dependencies (API, RAG, Streamlit UI, and test/lint)
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env   # Windows CMD: copy .env.example .env
# Edit .env and set GEMINI_API_KEY (or LLM_PROVIDER=groq and GROQ_API_KEY)

# 5. Start the FastAPI server
uvicorn api:app --reload

# 6. In a second terminal, start the Streamlit chat UI
streamlit run app.py
```

- Local OpenAPI / Swagger UI: `http://127.0.0.1:8000/docs`
- Local Streamlit UI: `http://localhost:8501` (connects to `API_BASE_URL`, defaulting to `http://127.0.0.1:8000`; configurable in the sidebar)

---

## Configuration & Memory Modes

All configuration lives in [`.env.example`](.env.example) and [`src/config.py`](src/config.py):

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | Active LLM backend (`gemini` or `groq`) |
| `GEMINI_API_KEY` | *(required for Gemini)* | Google AI Studio API key (`GOOGLE_API_KEY` also supported) |
| `GEMINI_MODEL` | `gemini-2.5-flash-lite` | Gemini model identifier |
| `GROQ_API_KEY` | *(optional)* | Groq API key when `LLM_PROVIDER=groq` |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model identifier |
| `LIGHTWEIGHT_MODE` | `false` | Set `true` to skip loading local PyTorch embedding and Cross-Encoder weights |
| `SKIP_STARTUP_INDEX` | `false` | Set `true` in unit tests/CI to skip indexing the PDF at startup |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Backend URL used by the Streamlit frontend (`app.py`) |

| Mode | Retrieval Pipeline | Memory Footprint | Recommended Environment |
|---|---|---|---|
| `LIGHTWEIGHT_MODE=false` (Full) | ChromaDB (`all-MiniLM-L6-v2`) + BM25 + RRF + Cross-Encoder | ~1–2 GB RAM | Local dev, Docker |
| `LIGHTWEIGHT_MODE=true` (Lightweight) | BM25 (positive scores only) + RRF pass-through | Low (< 512 MB RAM) | Render Free Tier |

---

## Deployment

### Render Free Tier (`render.yaml`)
- Blueprint in [`render.yaml`](render.yaml) sets `PYTHON_VERSION=3.11.11`, `LIGHTWEIGHT_MODE=true`, health check `/health`, and start command `uvicorn api:app --host 0.0.0.0 --port $PORT`.
- Live deployment: [https://hybrid-rag-api-3aq7.onrender.com/docs](https://hybrid-rag-api-3aq7.onrender.com/docs)

### Streamlit Community Cloud
- Entry point: [`app.py`](app.py) with theme configuration in [`.streamlit/config.toml`](.streamlit/config.toml).
- Set `API_BASE_URL=https://hybrid-rag-api-3aq7.onrender.com` in app secrets/environment variables.
- Live deployment: [https://enterprise-two-stage-hybrid-rag-engine-for-cloud-architecture.streamlit.app/](https://enterprise-two-stage-hybrid-rag-engine-for-cloud-architecture.streamlit.app/)

### Docker (Full Two-Stage Pipeline)
```bash
docker build -t hybrid-rag-api .
docker run -p 8000:8000 --env-file .env hybrid-rag-api
```
Includes a built-in container `HEALTHCHECK` polling `http://127.0.0.1:8000/health`.

---

## Testing & CI

```bash
ruff check api.py app.py src tests
pytest -v
```

Unit tests run fully offline with mocks (zero API calls, zero model downloads, zero PDF re-indexing):
- [`tests/test_rag.py`](tests/test_rag.py): PDF header artifact stripping, RRF (`k=60`) ordering, BM25 zero-score filtering, `[Pillar: <Name>, Page: <Num>]` citation extraction, `INSUFFICIENT_CONTEXT` guardrail, and FastAPI `/health` + `/query` contracts (`200`, `502`, `503`).
- [`tests/test_app.py`](tests/test_app.py): Streamlit helper tests for URL normalization, inline citation formatting, latency formatting, `/health` polling, and `/query` error handling.

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs `py_compile`, `ruff check`, and `pytest -v` on Python 3.11 for every push and pull request to `main`.

---

## Repository Structure

```text
Enterprise-Two-Stage-Hybrid-RAG-Engine-for-Cloud-Architecture/
├── .github/workflows/
│   └── ci.yml                 # Python 3.11 syntax, lint & pytest CI workflow
├── .streamlit/
│   └── config.toml            # Light technical-docs theme for the Streamlit UI
├── data/
│   ├── eval_benchmark.json    # 20-question A/B evaluation suite (15 in-domain, 5 OOD)
│   └── wellarchitected-framework-2023-04-10.pdf
├── notebooks/
│   └── AWS_Well_Architected_RAG.ipynb  # Exploratory research notebook (outputs cleared)
├── src/
│   ├── __init__.py
│   ├── config.py              # Central config, .env loading & LIGHTWEIGHT_MODE flag
│   ├── ingestion.py           # Artifact-cleaned, pillar-aware chunking & dual indexes
│   ├── retriever.py           # ChromaDB + BM25 + RRF (k=60) + Cross-Encoder
│   ├── generator.py           # LangChain LCEL grounded synthesis & citation parser
│   └── evaluator.py           # LLM-as-a-Judge A/B benchmark runner
├── tests/
│   ├── test_app.py            # Unit tests for Streamlit API/formatting helpers
│   └── test_rag.py            # Fast mocked unit tests (no network or model downloads)
├── api.py                     # Production FastAPI REST backend (/health, /query)
├── app.py                     # Streamlit Q&A frontend calling the FastAPI backend
├── Dockerfile                 # python:3.11-slim image with health check
├── .dockerignore
├── render.yaml                # Render free-tier web service blueprint
├── requirements.txt           # Unified dependencies file (API, RAG, UI, test/lint)
├── .env.example               # Environment variable template
├── .gitignore
└── README.md
```
