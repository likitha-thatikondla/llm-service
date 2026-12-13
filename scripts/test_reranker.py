
import asyncio
import json

import numpy as np

from app.ingestion.embedder import embed_query
from app.retrieval.search import hybrid_search
from app.retrieval.reranker import rerank_chunks


async def main():
    with open("data/chunks.json", encoding="utf-8") as file:
        chunks = json.load(file)

    vectors = np.load("data/vectors.npy")

    question = "What did participants say about page references?"

    # Generate query embedding.
    query_vector = await embed_query(question)

    # Retrieve candidate chunks.
    candidates = hybrid_search(
        question,
        chunks,
        vectors,
        query_vector,
        top_k=20,
    )

    # Rerank candidates and retain top five.
    results = await rerank_chunks(
        question,
        candidates,
        top_k=5,
    )

    print("=" * 55)
    print("RERANKING RESULTS")
    print("=" * 55)

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print("Page:", result["page"])
        print("Section:", result["section"])
        print("Rerank score:", result["rerank_score"])
        print("Content:", result["text"][:350])


if __name__ == "__main__":
    asyncio.run(main())
