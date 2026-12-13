
"""Complete document retrieval pipeline."""

import os

import numpy as np

from app.ingestion.embedder import embed_query
from app.retrieval.question_rewriter import rewrite_question
from app.retrieval.search import hybrid_search
from app.retrieval.reranker import rerank_chunks
from app.retrieval.gate import check_relevance


async def retrieve(
    question: str,
    chunks: list[dict],
    vectors: np.ndarray,
    history: list[dict] | None = None,
    relevance_threshold: float | None = None,
) -> dict:
    """Rewrite, retrieve, rerank and check document relevance."""

    # 1. Validate the question.
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    # 2. Load the configured relevance threshold.
    if relevance_threshold is None:
        relevance_threshold = float(
            os.getenv("RELEVANCE_THRESHOLD", "-3.573017")
        )

    # 3. Rewrite follow-up questions using conversation history.
    rewritten = await rewrite_question(
        question,
        history,
    )

    # 4. Generate the query embedding.
    query_vector = await embed_query(rewritten)

    # 5. Hybrid retrieval: BM25 + vector search + RRF.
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
            "chunks": [],
        }

    # 6. Rerank candidates and retain the best five.
    reranked = await rerank_chunks(
        question=rewritten,
        chunks=candidates,
        top_k=5,
    )

    # 7. Apply the relevance gate.
    found, best_score = check_relevance(
        reranked_chunks=reranked,
        threshold=relevance_threshold,
    )

    # 8. Return evidence only if it passes the gate.
    return {
        "question": rewritten,
        "found": found,
        "best_score": best_score,
        "chunks": reranked if found else [],
    }
