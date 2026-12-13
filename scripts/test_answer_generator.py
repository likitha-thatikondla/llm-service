
import asyncio
import json

from app.ingestion.embedder import embed_query
from app.retrieval.pipeline import retrieve
from app.retrieval.answer_generator import generate_answer


async def main():
    with open("data/chunks.json", encoding="utf-8") as file:
        chunks = json.load(file)

    import numpy as np
    vectors = np.load("data/vectors.npy")

    question = (
        "What did participants say about page references?"
    )

    # Retrieve relevant evidence.
    retrieval = await retrieve(
        question=question,
        chunks=chunks,
        vectors=vectors,
    )

    if not retrieval["found"]:
        print("No relevant evidence found.")
        return

    # Generate a grounded answer.
    result = await generate_answer(
        question=retrieval["question"],
        chunks=retrieval["chunks"],
    )

    print("=" * 55)
    print("GROUNDED ANSWER")
    print("=" * 55)

    print("Question:", question)
    print("Answer:", result["answer"])
    print("Found:", result["found"])
    print("\nCitations:")

    for citation in result["citations"]:
        print(citation)


if __name__ == "__main__":
    asyncio.run(main())
