"""Grounded answer generation using LangChain LCEL and Gemini."""

from __future__ import annotations

import logging
import os
import re
from typing import TYPE_CHECKING

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from src import config
from src.retriever import RetrievedChunk

if TYPE_CHECKING:
    from chromadb import Collection
    from langchain_core.language_models.chat_models import BaseChatModel

logger = logging.getLogger(__name__)

CITATION_PATTERN = re.compile(r"\[Pillar:\s*[^,\]]+,\s*Page:\s*\d+\]")

INSUFFICIENT_CONTEXT_MSG = (
    "INSUFFICIENT_CONTEXT: The provided whitepaper excerpts do not contain "
    "sufficient evidence to answer this question."
)
MISSING_API_KEY_MSG = (
    "ERROR: Gemini API key is not configured. "
    "Set GEMINI_API_KEY in .env or environment variables."
)

SYSTEM_INSTRUCTION = """\
You are an expert AWS Solutions Architect assistant.
Your task is to answer user technical architecture queries ONLY using the \
provided AWS Well-Architected Framework document excerpts.

STRICT GROUNDING RULES:
1. Answer ONLY using direct facts present in the excerpts below. \
Do NOT extrapolate, hallucinate, or assume anything beyond the text.
2. Every recommendation, design principle, or claim MUST end with an inline \
citation formatted EXACTLY as: [Pillar: <Pillar Name>, Page: <Page Number>].
3. If the excerpts partially address the question, synthesise the verified \
details that ARE present and cite each one.
4. If the excerpts contain ZERO relevant information about the topic \
(e.g., non-AWS services, out-of-domain questions like Azure or GCP), \
output ONLY this exact phrase and nothing else:
INSUFFICIENT_CONTEXT: The provided whitepaper excerpts do not contain \
sufficient evidence to answer this question."""

GROUNDED_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_INSTRUCTION),
        (
            "human",
            (
                "CONTEXT EXCERPTS:\n{context}\n\n"
                "USER QUERY: {question}\n\n"
                "DETAILED ANSWER WITH INLINE CITATIONS:"
            ),
        ),
    ]
)

NAIVE_PROMPT = ChatPromptTemplate.from_messages(
    [("human", "Context:\n{context}\n\nQuestion: {question}\nAnswer:")]
)


def extract_citations(text: str) -> list[str]:
    """Extract unique [Pillar: <Name>, Page: <Num>] citations while preserving order."""
    return list(dict.fromkeys(CITATION_PATTERN.findall(text)))


def get_llm(temperature: float = config.GEMINI_TEMPERATURE) -> BaseChatModel | None:
    """Create a chat model for the configured LLM_PROVIDER ('gemini' or 'groq')."""
    if config.LLM_PROVIDER == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            return None
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=config.GROQ_MODEL,
            temperature=temperature,
            api_key=api_key,
        )

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return None
    return ChatGoogleGenerativeAI(
        model=config.GEMINI_MODEL,
        temperature=temperature,
        google_api_key=api_key,
    )


def format_context(top_chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with Pillar and Page headers for citation grounding."""
    blocks = [
        (
            f"--- DOCUMENT EXCERPT {i} ---\n"
            f"Pillar: {chunk['pillar']}\n"
            f"Page Number: {chunk['page']}\n"
            f"Content:\n{chunk['text']}\n"
        )
        for i, chunk in enumerate(top_chunks, start=1)
    ]
    return "\n".join(blocks)


def generate_grounded_answer(query: str, top_chunks: list[RetrievedChunk]) -> str:
    """Generate a cited answer via LCEL (`prompt | llm | StrOutputParser`)."""
    if not top_chunks:
        return INSUFFICIENT_CONTEXT_MSG

    llm = get_llm()
    if llm is None:
        return MISSING_API_KEY_MSG

    chain = GROUNDED_PROMPT | llm | StrOutputParser()
    try:
        return chain.invoke({"context": format_context(top_chunks), "question": query})
    except Exception as exc:
        logger.exception("Gemini grounded generation failed.")
        return f"ERROR: Gemini API call failed ({type(exc).__name__}: {exc})."


def naive_rag_answer(query: str, collection: Collection | None) -> str:
    """Baseline vector-only RAG (top-3, no BM25, no reranking, no citation rules)."""
    if collection is None:
        return "ERROR: Dense ChromaDB collection is required for the naive baseline."

    llm = get_llm()
    if llm is None:
        return MISSING_API_KEY_MSG

    try:
        results = collection.query(query_texts=[query], n_results=min(3, collection.count()))
        context = "\n\n".join(results["documents"][0])
        chain = NAIVE_PROMPT | llm | StrOutputParser()
        return chain.invoke({"context": context, "question": query})
    except Exception as exc:
        logger.exception("Naive RAG baseline generation failed.")
        return f"ERROR: {type(exc).__name__}: {exc}"
