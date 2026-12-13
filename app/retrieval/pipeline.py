
"""Complete document retrieval pipeline with configurable relevance gates."""

import math
import os

import numpy as np

from app.ingestion.embedder import embed_query
from app.retrieval.question_rewriter import rewrite_question
from app.retrieval.search import hybrid_search
from app.retrieval.reranker import rerank_chunks
from app.retrieval.gate import check_relevance


# Experimental thresholds derived from the 30-question calibration set.
DEFAULT_BM25_THRESHOLD = 2.07566
DEFAULT_RERANKER_THRESHOLD = -3.57613


async def retrieve(
    question: str,
    chunks: list[dict],
    vectors: np.ndarray,
    history: list[dict] | None = None,
    relevance_threshold: float | None = None,
) -> dict:
    """Rewrite, retrieve, rerank and check document relevance."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    # An explicitly supplied threshold preserves the original
    # reranker-only behavior. This is used by calibration scripts.
    if relevance_threshold is not None:
        gate_mode = "reranker"
        reranker_threshold = float(relevance_threshold)
    else:
        gate_mode = os.getenv(
            "RELEVANCE_GATE_MODE",
            "multisignal_or",
        ).strip().lower()

        reranker_threshold = float(
            os.getenv(
                "RERANKER_THRESHOLD",
                str(DEFAULT_RERANKER_THRESHOLD),
            )
        )

    if gate_mode not in {"reranker", "multisignal_or"}:
        raise ValueError(
            "RELEVANCE_GATE_MODE must be "
            "'reranker' or 'multisignal_or'."
        )

    bm25_threshold = float(
        os.getenv(
            "BM25_THRESHOLD",
            str(DEFAULT_BM25_THRESHOLD),
        )
    )

    if not math.isfinite(reranker_threshold):
        raise ValueError("RERANKER_THRESHOLD must be finite.")

    if not math.isfinite(bm25_threshold):
        raise ValueError("BM25_THRESHOLD must be finite.")

    # 1. Rewrite follow-up questions using conversation history.
    rewritten = await rewrite_question(
        question,
        history,
    )

    # 2. Generate the query embedding.
    query_vector = await embed_query(rewritten)

    # 3. Hybrid retrieval: BM25 + vector search + RRF.
    candidates = hybrid_search(
        question=rewritten,
        chunks=chunks,
        vectors=vectors,
        query_vector=query_vector,
        top_k=20,
    )

    if not candidates:
        return {
            "question": rewritten,
            "found": False,
            "best_score": None,
            "bm25_score": None,
            "gate_mode": gate_mode,
            "chunks": [],
        }

    # 4. Rerank candidates and retain the best five.
    reranked = await rerank_chunks(
        question=rewritten,
        chunks=candidates,
        top_k=5,
    )

    if not reranked:
        return {
            "question": rewritten,
            "found": False,
            "best_score": None,
            "bm25_score": None,
            "gate_mode": gate_mode,
            "chunks": [],
        }

    # 5. Calculate the signals from the reranked candidates.
    best_score = float(reranked[0].get("rerank_score", float("nan")))

    bm25_scores = []

    for chunk in reranked:
        try:
            score = float(chunk["bm25_score"])
        except (KeyError, TypeError, ValueError):
            continue

        if math.isfinite(score):
            bm25_scores.append(score)

    bm25_score = max(bm25_scores) if bm25_scores else None

    # 6. Apply the selected relevance gate.
    if gate_mode == "reranker":
        found, best_score = check_relevance(
            reranked_chunks=reranked,
            threshold=reranker_threshold,
        )

    else:
        reranker_pass = (
            math.isfinite(best_score)
            and best_score >= reranker_threshold
        )

        bm25_pass = (
            bm25_score is not None
            and bm25_score >= bm25_threshold
        )

        found = bm25_pass or reranker_pass

    # 7. Return evidence only if it passes the gate.
    return {
        "question": rewritten,
        "found": found,
        "best_score": best_score if math.isfinite(best_score) else None,
        "bm25_score": bm25_score,
        "gate_mode": gate_mode,
        "chunks": reranked if found else [],
    }
