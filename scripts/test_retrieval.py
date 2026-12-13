
import asyncio
import json

import numpy as np

from app.ingestion.embedder import embed_query
from app.retrieval.search import hybrid_search


async def main():
    # Load the precomputed document index.
    with open("data/chunks.json", encoding="utf-8") as file:
        chunks = json.load(file)

    vectors = np.load("data/vectors.npy")

    # Test question.
    question = "What did participants say about page references?"

    # Convert question into a vector.
    query_vector = await embed_query(question)

    # Search using BM25 + vector similarity + RRF.
    results = hybrid_search(
        question=question,
        chunks=chunks,
        vectors=vectors,
        query_vector=query_vector,
        top_k=20,
    )

    print("=" * 55)
    print("HYBRID RETRIEVAL RESULTS")
    print("=" * 55)
    print("Question:", question)
    print("Results:", len(results))

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print("Page:", result["page"])
        print("Section:", result["section"])
        print("RRF score:", round(result["rrf_score"], 5))
        print("Vector score:", round(result["vector_score"], 5))
        print("BM25 score:", round(result["bm25_score"], 5))
        print("Content:", result["text"][:350])


if __name__ == "__main__":
    asyncio.run(main())
