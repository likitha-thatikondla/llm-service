
import asyncio
import json

import numpy as np

from app.retrieval.pipeline import retrieve


async def main():
    with open("data/chunks.json", encoding="utf-8") as file:
        chunks = json.load(file)

    vectors = np.load("data/vectors.npy")

    question = "What did participants say about page references?"

    # Temporary permissive threshold for testing pipeline wiring.
    # This is NOT the final production threshold.
    result = await retrieve(
        question=question,
        chunks=chunks,
        vectors=vectors,
        relevance_threshold=-999.0,
    )

    print("=" * 55)
    print("COMPLETE RETRIEVAL PIPELINE")
    print("=" * 55)

    print("Original question:", question)
    print("Rewritten question:", result["question"])
    print("Found:", result["found"])
    print("Best reranker score:", result["best_score"])
    print("Returned chunks:", len(result["chunks"]))

    for rank, chunk in enumerate(result["chunks"], start=1):
        print(f"\nRank: {rank}")
        print("Page:", chunk["page"])
        print("Score:", chunk["rerank_score"])
        print("Content:", chunk["text"][:250])


if __name__ == "__main__":
    asyncio.run(main())
