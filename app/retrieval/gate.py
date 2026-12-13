
"""Relevance gate for preventing unsupported answers."""

import math


def check_relevance(
    reranked_chunks: list[dict],
    threshold: float,
) -> tuple[bool, float | None]:
    """
    Check whether the highest-scoring reranked chunk passes
    the configured relevance threshold.

    Returns:
        (found, best_score)

    Invalid or non-finite scores are rejected safely.
    """

    if not reranked_chunks:
        return False, None

    try:
        best_score = float(
            reranked_chunks[0]["rerank_score"]
        )
        threshold = float(threshold)

    except (KeyError, TypeError, ValueError):
        return False, None

    if not math.isfinite(best_score):
        return False, None

    if not math.isfinite(threshold):
        return False, best_score

    return best_score >= threshold, best_score
