
"""Generate and save NVIDIA embeddings for document chunks."""

import asyncio
import json
import os
from pathlib import Path

import numpy as np

from app.config import PROVIDERS
from app.providers import create_client


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"

CHUNKS_PATH = DATA_DIR / "chunks.json"
VECTORS_PATH = DATA_DIR / "vectors.npy"
METADATA_PATH = DATA_DIR / "index_metadata.json"

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "nvidia/nemotron-3.5-embed-1b",
)

EMBEDDING_DIMENSIONS = int(
    os.getenv("EMBEDDING_DIMENSIONS", "2048")
)

BATCH_SIZE = 16


async def generate_embeddings(chunks: list[dict]) -> np.ndarray:
    """Generate passage embeddings in batches."""

    if not chunks:
        raise ValueError("No chunks available for embedding.")

    nvidia = next(
        provider for provider in PROVIDERS
        if provider.name == "nvidia"
    )

    client = create_client(nvidia)
    vectors = []

    try:
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start:start + BATCH_SIZE]

            response = await client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=[chunk["content"] for chunk in batch],
                extra_body={
                    "input_type": "passage",
                    "encoding_format": "float",
                },
            )

            ordered = sorted(
                response.data,
                key=lambda item: item.index,
            )

            vectors.extend(
                item.embedding for item in ordered
            )

    finally:
        await client.close()

    matrix = np.asarray(vectors, dtype=np.float32)

    expected_shape = (
        len(chunks),
        EMBEDDING_DIMENSIONS,
    )

    if matrix.shape != expected_shape:
        raise ValueError(
            f"Invalid embedding shape: {matrix.shape}. "
            f"Expected: {expected_shape}"
        )

    if not np.isfinite(matrix).all():
        raise ValueError("Embeddings contain invalid values.")

    return matrix


async def build_index():
    """Generate and persist chunks and their embeddings."""

    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            "chunks.json not found. Run the chunking step first."
        )

    with CHUNKS_PATH.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    vectors = await generate_embeddings(chunks)

    DATA_DIR.mkdir(exist_ok=True)

    np.save(VECTORS_PATH, vectors)

    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "embedding_model": EMBEDDING_MODEL,
                "dimensions": EMBEDDING_DIMENSIONS,
                "chunk_count": len(chunks),
            },
            file,
            indent=2,
        )

    print("Embedding generation successful.")
    print("Chunks:", len(chunks))
    print("Vector shape:", vectors.shape)
    print("Model:", EMBEDDING_MODEL)
    print("Saved:", VECTORS_PATH)

async def embed_query(question: str) -> np.ndarray:
    """Generate an embedding for a user question."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    nvidia = next(
        provider for provider in PROVIDERS
        if provider.name == "nvidia"
    )

    async with create_client(nvidia) as client:
        response = await client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=[question],
            extra_body={
                "input_type": "query",
                "encoding_format": "float",
            },
        )

    vector = np.asarray(
        response.data[0].embedding,
        dtype=np.float32,
    )

    if vector.shape != (EMBEDDING_DIMENSIONS,):
        raise ValueError(
            f"Unexpected query vector shape: {vector.shape}"
        )

    if not np.isfinite(vector).all():
        raise ValueError("Query embedding contains invalid values.")

    return vector


if __name__ == "__main__":
    asyncio.run(build_index())
