
"""Rerank retrieved chunks using NVIDIA Nemotron."""

import os

import httpx

# Import configuration so the existing .env is loaded.
import app.config


RERANK_MODEL = os.getenv(
    "RERANK_MODEL",
    "nvidia/nemotron-3.5-rerank-1b",
)

RERANK_URL = (
    "https://ai.api.nvidia.com/v1/retrieval/"
    "nvidia/nemotron-3.5-rerank-1b/reranking"
)

TOP_K = 5


async def rerank_chunks(
    question: str,
    chunks: list[dict],
    top_k: int = TOP_K,
) -> list[dict]:
    """Score and reorder candidate chunks by relevance."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if not chunks:
        return []

    api_key = os.getenv("NVIDIA_API_KEY")

    if not api_key:
        raise ValueError("NVIDIA_API_KEY is missing.")

    payload = {
        "model": RERANK_MODEL,
        "query": {
            "text": question
        },
        "passages": [
            {"text": chunk["content"]}
            for chunk in chunks
        ],
        "truncate": "END",
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            RERANK_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )

        response.raise_for_status()
        data = response.json()

    rankings = data.get("rankings", [])

    if len(rankings) != len(chunks):
        raise ValueError(
            "Reranker returned an unexpected number of results."
        )

    results = []

    for item in rankings:
        index = item["index"]

        if not isinstance(index, int) or not 0 <= index < len(chunks):
            raise ValueError("Invalid passage index from reranker.")

        result = chunks[index].copy()
        result["rerank_score"] = float(item["logit"])
        results.append(result)

    results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True,
    )

    return results[:top_k]
