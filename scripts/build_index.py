
import asyncio
import json

from app.ingestion.chunker import build_chunks
from app.ingestion.embedder import (
    CHUNKS_PATH,
    build_index,
)


async def main():
    # Generate chunks from the source PDF.
    chunks = build_chunks("data/source.pdf")

    # Save chunks.
    with CHUNKS_PATH.open("w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=2, ensure_ascii=False)

    print(f"Generated {len(chunks)} chunks.")

    # Generate and save embeddings.
    await build_index()


if __name__ == "__main__":
    asyncio.run(main())
