
"""Hybrid retrieval using BM25, vector similarity and RRF."""

import re

import numpy as np
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b\w+\b", text.lower())


def cosine_similarity(
    query_vector: np.ndarray,
    document_vectors: np.ndarray,
) -> np.ndarray:
    """Calculate cosine similarity between a query and all chunks."""

    query_norm = np.linalg.norm(query_vector)
    document_norms = np.linalg.norm(
        document_vectors,
        axis=1,
    )

    if query_norm == 0 or np.any(document_norms == 0):
        raise ValueError("Cannot compare zero-length vectors.")

    return (
        document_vectors @ query_vector
    ) / (document_norms * query_norm)


def reciprocal_rank_fusion(
    rankings: list[list[int]],
    k: int = 60,
) -> list[tuple[int, float]]:
    """Combine ranked result lists using RRF."""

    scores = {}

    for ranking in rankings:
        for rank, chunk_index in enumerate(ranking, start=1):
            scores[chunk_index] = (
                scores.get(chunk_index, 0)
                + 1 / (k + rank)
            )

    return sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )


def hybrid_search(
    question: str,
    chunks: list[dict],
    vectors: np.ndarray,
    query_vector: np.ndarray,
    top_k: int = 20,
) -> list[dict]:
    """Retrieve relevant chunks using BM25 and vector search."""

    if not chunks:
        return []

    if len(chunks) != len(vectors):
        raise ValueError(
            "Chunk count and vector count do not match."
        )

    if query_vector.shape != (vectors.shape[1],):
        raise ValueError("Query vector has an invalid dimension.")

    tokenized_chunks = [
        tokenize(chunk["content"])
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_chunks)
    keyword_scores = bm25.get_scores(
        tokenize(question)
    )

    keyword_ranking = np.argsort(
        keyword_scores
    )[::-1].tolist()

    semantic_scores = cosine_similarity(
        query_vector,
        vectors,
    )

    semantic_ranking = np.argsort(
        semantic_scores
    )[::-1].tolist()

    fused = reciprocal_rank_fusion(
        [keyword_ranking, semantic_ranking]
    )

    results = []

    for chunk_index, rrf_score in fused[:top_k]:
        result = chunks[chunk_index].copy()

        result["rrf_score"] = float(rrf_score)
        result["vector_score"] = float(
            semantic_scores[chunk_index]
        )
        result["bm25_score"] = float(
            keyword_scores[chunk_index]
        )

        results.append(result)

    return results
