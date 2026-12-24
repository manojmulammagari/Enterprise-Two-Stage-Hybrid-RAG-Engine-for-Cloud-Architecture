"""PDF loading, pillar-aware sliding-window chunking, and dual-index build."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pypdf import PdfReader

from src.config import (
    AWS_PILLARS,
    CHROMA_COLLECTION_NAME,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_PDF_PATH,
    DEFAULT_PILLAR,
    EMBEDDING_MODEL,
    LIGHTWEIGHT_MODE,
    MIN_CHUNK_LEN,
)

if TYPE_CHECKING:
    from chromadb import Collection
    from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)
CHROMA_BATCH_SIZE = 100  # Avoids ChromaDB internal batch payload limits
PDF_HEADER_ARTIFACT = "***Unable to locate subtitle***"


@dataclass(slots=True)
class DocumentChunk:
    """A single PDF text chunk tagged with its source page and AWS pillar."""

    text: str
    page: int
    pillar: str
    chunk_id: str


def clean_page_text(raw_text: str) -> str:
    """Strip known PDF header artifacts (even when line-wrapped) and normalize whitespace."""
    normalized = re.sub(r"\s+", " ", raw_text)
    without_artifact = normalized.replace(PDF_HEADER_ARTIFACT, " ")
    return re.sub(r"\s+", " ", without_artifact).strip()


def detect_pillar(page_text: str, current_pillar: str) -> str:
    """Return the updated AWS pillar if this page introduces a pillar section."""
    for pillar in AWS_PILLARS:
        if re.search(rf"\b{re.escape(pillar)}\s+pillar\b", page_text, re.IGNORECASE):
            return pillar
    return current_pillar


def extract_and_chunk_pdf(
    pdf_file_path: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Parse a PDF page-by-page and split text using a sliding character window."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")
    if not os.path.exists(pdf_file_path):
        raise FileNotFoundError(f"PDF not found at: '{pdf_file_path}'")

    reader = PdfReader(pdf_file_path)
    step = chunk_size - chunk_overlap
    chunks: list[DocumentChunk] = []
    active_pillar = DEFAULT_PILLAR
    chunk_counter = 0

    for page_idx, page in enumerate(reader.pages):
        page_num = page_idx + 1
        cleaned_text = clean_page_text(page.extract_text() or "")
        if not cleaned_text:
            continue

        active_pillar = detect_pillar(cleaned_text, active_pillar)

        start = 0
        while start < len(cleaned_text):
            chunk_text = cleaned_text[start : start + chunk_size].strip()
            if len(chunk_text) >= MIN_CHUNK_LEN:
                chunks.append(
                    DocumentChunk(
                        text=chunk_text,
                        page=page_num,
                        pillar=active_pillar,
                        chunk_id=f"p{page_num}_c{chunk_counter}",
                    )
                )
                chunk_counter += 1
            start += step

    return chunks


def build_indexes(
    pdf_file_path: str = DEFAULT_PDF_PATH,
    lightweight: bool = LIGHTWEIGHT_MODE,
) -> tuple[Collection | None, BM25Okapi, list[DocumentChunk]]:
    """Build sparse BM25 and (unless lightweight=True) dense ChromaDB indexes."""
    from rank_bm25 import BM25Okapi

    chunks = extract_and_chunk_pdf(pdf_file_path)
    if not chunks:
        raise ValueError(f"No extractable text found in PDF: '{pdf_file_path}'")

    tokenized_corpus = [chunk.text.lower().split() for chunk in chunks]
    bm25_index = BM25Okapi(tokenized_corpus)

    # In lightweight mode (512 MB Render tier), skip loading local PyTorch embeddings.
    if lightweight:
        logger.info("Indexed %d chunks in lightweight mode (BM25 only).", len(chunks))
        return None, bm25_index, chunks

    import chromadb
    from chromadb.utils import embedding_functions

    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    chroma_client = chromadb.Client()
    existing_names = {col.name for col in chroma_client.list_collections()}
    if CHROMA_COLLECTION_NAME in existing_names:
        chroma_client.delete_collection(name=CHROMA_COLLECTION_NAME)

    collection = chroma_client.create_collection(
        name=CHROMA_COLLECTION_NAME,
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"},
    )

    for i in range(0, len(chunks), CHROMA_BATCH_SIZE):
        batch = chunks[i : i + CHROMA_BATCH_SIZE]
        collection.add(
            documents=[c.text for c in batch],
            metadatas=[
                {"page": c.page, "pillar": c.pillar, "chunk_id": c.chunk_id}
                for c in batch
            ],
            ids=[c.chunk_id for c in batch],
        )

    logger.info("Indexed %d chunks in full mode (ChromaDB + BM25).", len(chunks))
    return collection, bm25_index, chunks
