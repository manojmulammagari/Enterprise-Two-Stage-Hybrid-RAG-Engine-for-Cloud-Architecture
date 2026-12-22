"""Central configuration for the Two-Stage Hybrid RAG Engine."""

import os

try:
    from dotenv import load_dotenv

    # Load .env before reading feature flags so CLI scripts and API stay in sync.
    load_dotenv()
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Deployment mode
# ---------------------------------------------------------------------------
# Set LIGHTWEIGHT_MODE=true on Render's 512 MB free tier to skip loading local
# PyTorch embedding and Cross-Encoder weights into memory.
LIGHTWEIGHT_MODE: bool = os.getenv("LIGHTWEIGHT_MODE", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}

# ---------------------------------------------------------------------------
# Data paths (standardized to lowercase data/)
# ---------------------------------------------------------------------------
DATA_DIR = "data"
DEFAULT_PDF_PATH = os.path.join(DATA_DIR, "wellarchitected-framework-2023-04-10.pdf")
BENCHMARK_FILE = os.path.join(DATA_DIR, "eval_benchmark.json")
RESULTS_CSV = os.path.join(DATA_DIR, "benchmark_results.csv")
RESULTS_MD = os.path.join(DATA_DIR, "benchmark_results.md")

# ---------------------------------------------------------------------------
# PDF chunking parameters
# ---------------------------------------------------------------------------
CHUNK_SIZE = 900      # ~150-200 tokens per chunk for self-contained AWS guidance
CHUNK_OVERLAP = 150   # Overlap prevents cutting recommendations across boundaries
MIN_CHUNK_LEN = 80    # Discard tiny remnants such as lone page headers

# ---------------------------------------------------------------------------
# Embedding, vector store, and reranker models
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHROMA_COLLECTION_NAME = "aws_well_architected"

# ---------------------------------------------------------------------------
# Two-stage hybrid retrieval hyperparameters
# ---------------------------------------------------------------------------
DENSE_TOP_K = 25         # Candidates fetched from ChromaDB cosine similarity
SPARSE_TOP_K = 25        # Candidates fetched from BM25Okapi lexical scoring
RRF_K = 60               # Standard Reciprocal Rank Fusion smoothing constant
HYBRID_TOP_K = 10        # Top RRF-fused candidates passed to Stage 2 reranking
RERANK_TOP_N = 5         # Final high-precision chunks sent to the LLM
RERANK_THRESHOLD = -5.0  # Minimum raw Cross-Encoder logit to keep a chunk

# ---------------------------------------------------------------------------
# AWS Well-Architected Pillar taxonomy
# ---------------------------------------------------------------------------
AWS_PILLARS: tuple[str, ...] = (
    "Operational Excellence",
    "Security",
    "Reliability",
    "Performance Efficiency",
    "Cost Optimization",
    "Sustainability",
)
DEFAULT_PILLAR = "General Overview"

# ---------------------------------------------------------------------------
# LLM provider settings (Gemini default; optional Groq via langchain-groq)
# ---------------------------------------------------------------------------
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GEMINI_TEMPERATURE = 0.0  # Deterministic output for reliable inline citations
