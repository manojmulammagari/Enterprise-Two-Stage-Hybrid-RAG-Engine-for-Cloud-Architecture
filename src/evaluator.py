"""LLM-as-a-Judge A/B benchmark: Naive RAG vs. Two-Stage Hybrid RAG."""

from __future__ import annotations

import csv
import json
import logging
import os
import sys
import time
from typing import TypedDict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.config import BENCHMARK_FILE, DEFAULT_PDF_PATH, RESULTS_CSV, RESULTS_MD
from src.generator import (
    extract_citations,
    generate_grounded_answer,
    get_llm,
    naive_rag_answer,
)
from src.ingestion import build_indexes
from src.retriever import hybrid_rrf_retrieve, rerank_candidates

logger = logging.getLogger(__name__)

RATE_LIMIT_SHORT_SLEEP_SEC = 3
RATE_LIMIT_STEP_SLEEP_SEC = 5
RATE_LIMIT_BETWEEN_QUESTIONS_SEC = 12

JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "human",
            (
                "You are an objective AI evaluation judge for a RAG system.\n\n"
                "User Query: {query}\n"
                "Expected Pillar: {expected_pillar}\n"
                "Generated Answer:\n{response}\n\n"
                "Evaluate on two criteria:\n"
                "1. Does the answer discuss the expected pillar ({expected_pillar})? (true/false)\n"
                "2. Factual grounding score from 0 to 100.\n\n"
                'Output ONLY valid JSON: {{"pillar_aligned": true, "grounded_score": 85}}'
            ),
        )
    ]
)


class JudgeResult(TypedDict):
    has_citation: bool
    correct_refusal: bool
    grounded_score: int
    pillar_aligned: bool


def llm_judge_score(query: str, response: str, expected_pillar: str) -> JudgeResult:
    """Score citation compliance, out-of-domain refusal, and factual grounding."""
    has_citation = bool(extract_citations(response))

    if expected_pillar == "NONE_OUT_OF_DOMAIN":
        correct_refusal = "INSUFFICIENT_CONTEXT" in response
        return JudgeResult(
            has_citation=False,
            correct_refusal=correct_refusal,
            grounded_score=100 if correct_refusal else 0,
            pillar_aligned=correct_refusal,
        )

    llm = get_llm()
    if llm is None:
        return JudgeResult(
            has_citation=has_citation,
            correct_refusal=True,
            grounded_score=70 if has_citation else 40,
            pillar_aligned=expected_pillar.lower() in response.lower(),
        )

    chain = JUDGE_PROMPT | llm | StrOutputParser()
    try:
        raw = chain.invoke(
            {
                "query": query,
                "expected_pillar": expected_pillar,
                "response": response,
            }
        )
        cleaned = (
            raw.strip()
            .removeprefix("```json")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )
        parsed = json.loads(cleaned)
        return JudgeResult(
            has_citation=has_citation,
            correct_refusal=True,
            grounded_score=int(parsed.get("grounded_score", 75)),
            pillar_aligned=bool(parsed.get("pillar_aligned", False)),
        )
    except Exception:  # noqa: BLE001 — fall back to heuristic if judge output is unparseable
        logger.warning("LLM judge failed for query '%s'; using heuristic fallback.", query[:50])
        return JudgeResult(
            has_citation=has_citation,
            correct_refusal=True,
            grounded_score=75,
            pillar_aligned=expected_pillar.lower() in response.lower(),
        )


def run_evaluation(pdf_path: str = DEFAULT_PDF_PATH) -> None:
    """Run the A/B benchmark and export CSV + Markdown reports to data/."""
    if not os.path.exists(BENCHMARK_FILE):
        raise FileNotFoundError(f"Benchmark file not found: {BENCHMARK_FILE}")

    with open(BENCHMARK_FILE, encoding="utf-8") as f:
        questions: list[dict[str, str]] = json.load(f)["questions"]
    if not questions:
        raise ValueError(f"Benchmark file contains no questions: {BENCHMARK_FILE}")

    collection, bm25_index, chunks = build_indexes(pdf_path, lightweight=False)
    rows: list[dict[str, object]] = []
    naive_citations = hybrid_citations = 0
    naive_refusals = hybrid_refusals = 0
    naive_scores: list[int] = []
    hybrid_scores: list[int] = []
    ood_count = 0

    for i, item in enumerate(questions):
        qid = item["id"]
        query = item["query"]
        pillar = item["expected_pillar"]
        is_ood = pillar == "NONE_OUT_OF_DOMAIN"
        if is_ood:
            ood_count += 1

        print(f"[{i + 1}/{len(questions)}] {qid}: {query[:60]}...")
        naive_resp = naive_rag_answer(query, collection)
        time.sleep(RATE_LIMIT_SHORT_SLEEP_SEC)
        naive_eval = llm_judge_score(query, naive_resp, pillar)
        naive_citations += int(naive_eval["has_citation"])
        naive_refusals += int(is_ood and naive_eval["correct_refusal"])
        naive_scores.append(naive_eval["grounded_score"])
        time.sleep(RATE_LIMIT_STEP_SLEEP_SEC)

        candidates = hybrid_rrf_retrieve(query, collection, bm25_index, chunks)
        top_chunks = rerank_candidates(query, candidates, lightweight=False)
        hybrid_resp = generate_grounded_answer(query, top_chunks)
        time.sleep(RATE_LIMIT_SHORT_SLEEP_SEC)
        hybrid_eval = llm_judge_score(query, hybrid_resp, pillar)
        hybrid_citations += int(hybrid_eval["has_citation"])
        hybrid_refusals += int(is_ood and hybrid_eval["correct_refusal"])
        hybrid_scores.append(hybrid_eval["grounded_score"])

        rows.append(
            {
                "id": qid,
                "query": query,
                "expected_pillar": pillar,
                "naive_grounding_score": naive_eval["grounded_score"],
                "naive_has_citation": naive_eval["has_citation"],
                "naive_correct_refusal": naive_eval["correct_refusal"],
                "hybrid_grounding_score": hybrid_eval["grounded_score"],
                "hybrid_has_citation": hybrid_eval["has_citation"],
                "hybrid_correct_refusal": hybrid_eval["correct_refusal"],
            }
        )
        if i < len(questions) - 1:
            time.sleep(RATE_LIMIT_BETWEEN_QUESTIONS_SEC)

    total = len(questions)
    in_domain = max(total - ood_count, 1)
    ood_denom = max(ood_count, 1)
    naive_cit_pct = (naive_citations / in_domain) * 100
    hybrid_cit_pct = (hybrid_citations / in_domain) * 100
    naive_avg = sum(naive_scores) / total
    hybrid_avg = sum(hybrid_scores) / total
    naive_ref_pct = (naive_refusals / ood_denom) * 100
    hybrid_ref_pct = (hybrid_refusals / ood_denom) * 100

    md_table = (
        "\n## Benchmark Results: Naive RAG vs. Two-Stage Hybrid RAG\n\n"
        "| Evaluation Metric | Naive RAG (Baseline) | Hybrid RAG (This Engine) | Δ Impact |\n"
        "|---|:---:|:---:|---|\n"
        f"| Citation Compliance | {naive_cit_pct:.0f}% | **{hybrid_cit_pct:.0f}%** | {hybrid_cit_pct - naive_cit_pct:+.0f} pts |\n"
        f"| Context Grounding Score | {naive_avg:.1f} / 100 | **{hybrid_avg:.1f} / 100** | {hybrid_avg - naive_avg:+.1f} pts |\n"
        f"| Out-of-Domain Refusal Rate | {naive_ref_pct:.0f}% | **{hybrid_ref_pct:.0f}%** | {hybrid_ref_pct - naive_ref_pct:+.0f} pts |\n"
    )

    os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(RESULTS_MD, "w", encoding="utf-8") as f:
        f.write(f"# Benchmark Evaluation Report\n_Source: {pdf_path}_\n{md_table}")
    print(md_table)


if __name__ == "__main__":
    target_pdf = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PDF_PATH
    run_evaluation(pdf_path=target_pdf)
