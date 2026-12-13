
"""Collect multi-signal relevance features for gate analysis.

This is an exploratory calibration script. Its output must not be
treated as independent test performance when using the same questions
as the final golden evaluation set.
"""

import asyncio
import csv
import json
from pathlib import Path

import numpy as np

from app.retrieval.pipeline import retrieve


ROOT = Path(__file__).resolve().parents[1]

GOLDEN_PATH = ROOT / "eval" / "golden.json"
CHUNKS_PATH = ROOT / "data" / "chunks.json"
VECTORS_PATH = ROOT / "data" / "vectors.npy"

OUTPUT_PATH = ROOT / "eval" / "gate_multisignal_calibration.csv"

# Permissive threshold: collect reranked results without normal rejection.
TEMP_THRESHOLD = -1_000_000


def score_summary(chunks, field):
    """Return maximum and mean values for a score field."""

    values = []

    for chunk in chunks:
        value = chunk.get(field)

        if value is None:
            continue

        value = float(value)

        if np.isfinite(value):
            values.append(value)

    if not values:
        return None, None

    return max(values), float(np.mean(values))


def top_score(chunks, field):
    """Return a score from the top reranked chunk."""

    if not chunks:
        return None

    value = chunks[0].get(field)

    if value is None:
        return None

    return float(value)


async def main():
    with GOLDEN_PATH.open(encoding="utf-8") as file:
        questions = json.load(file)

    with CHUNKS_PATH.open(encoding="utf-8") as file:
        source_chunks = json.load(file)

    vectors = np.load(VECTORS_PATH)

    if len(source_chunks) != len(vectors):
        raise ValueError("Chunk count and vector count do not match.")

    rows = []

    for index, item in enumerate(questions, start=1):

        result = await retrieve(
            question=item["question"],
            chunks=source_chunks,
            vectors=vectors,
            relevance_threshold=TEMP_THRESHOLD,
        )

        retrieved = result.get("chunks", [])

        if not retrieved:
            raise ValueError(
                f"No chunks returned for question {index}."
            )

        # All four signals should survive the reranking operation.
        required_fields = (
            "vector_score",
            "bm25_score",
            "rrf_score",
            "rerank_score",
        )

        missing = [
            field
            for field in required_fields
            if any(field not in chunk for chunk in retrieved)
        ]

        if missing:
            raise ValueError(
                f"Question {index}: missing score fields: {missing}"
            )

        features = {}

        for field in required_fields:
            maximum, mean = score_summary(retrieved, field)

            features[f"{field}_max"] = maximum
            features[f"{field}_mean"] = mean
            features[f"{field}_top1"] = top_score(retrieved, field)

        expected_page = item.get(
            "source_page",
            item.get("expected_page", item.get("page")),
        )

        if expected_page is not None:
            expected_page = int(expected_page)

        retrieved_pages = sorted({
            int(chunk["page"])
            for chunk in retrieved
            if chunk.get("page") is not None
        })

        page_hit = (
            expected_page in retrieved_pages
            if expected_page is not None
            else None
        )

        row = {
            "id": item.get("id", f"Q{index:02d}"),
            "question": item["question"],
            "type": item["type"],
            "answerable": expected_page is not None,
            "expected_page": expected_page,
            "retrieved_pages": json.dumps(retrieved_pages),
            "page_hit": page_hit,
            "top_chunk_id": retrieved[0].get("chunk_id"),
            **features,
        }

        rows.append(row)

        print(
            f"[{index}/{len(questions)}] "
            f"{row['id']} | "
            f"Reranker={features['rerank_score_top1']:.5f} | "
            f"Vector={features['vector_score_top1']:.5f} | "
            f"BM25={features['bm25_score_top1']:.5f} | "
            f"RRF={features['rrf_score_top1']:.5f}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys())

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 55)
    print("MULTI-SIGNAL FEATURE COLLECTION COMPLETE")
    print("=" * 55)
    print("Questions:", len(rows))
    print("Answerable:", sum(row["answerable"] for row in rows))
    print("Unanswerable:", sum(not row["answerable"] for row in rows))
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    asyncio.run(main())
