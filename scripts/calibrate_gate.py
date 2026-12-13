
"""Calibrate the relevance gate using the golden question set."""

import asyncio
import csv
import json
from pathlib import Path

from app.retrieval.pipeline import retrieve


ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "eval" / "golden.json"
OUTPUT_PATH = ROOT / "eval" / "gate_calibration.csv"

# Temporary permissive threshold: collect scores without rejecting results.
TEMP_THRESHOLD = -1_000_000


def evaluate_threshold(rows, threshold):
    """Calculate balanced accuracy for a candidate threshold."""

    tp = fp = tn = fn = 0

    for row in rows:
        actual = row["answerable"]
        predicted = row["best_score"] >= threshold

        if actual and predicted:
            tp += 1
        elif not actual and predicted:
            fp += 1
        elif not actual and not predicted:
            tn += 1
        else:
            fn += 1

    recall = tp / (tp + fn) if tp + fn else 0
    specificity = tn / (tn + fp) if tn + fp else 0

    balanced_accuracy = (recall + specificity) / 2

    return {
        "threshold": threshold,
        "balanced_accuracy": balanced_accuracy,
        "recall": recall,
        "specificity": specificity,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


async def main():
    with GOLDEN_PATH.open(encoding="utf-8") as file:
        questions = json.load(file)

    import numpy as np

    chunks = json.loads(
        (ROOT / "data" / "chunks.json").read_text(encoding="utf-8")
    )
    vectors = np.load(ROOT / "data" / "vectors.npy")

    rows = []

    for index, item in enumerate(questions, start=1):
        result = await retrieve(
            question=item["question"],
            chunks=chunks,
            vectors=vectors,
            relevance_threshold=TEMP_THRESHOLD,
        )

        score = result["best_score"]

        if score is None:
            raise ValueError(
                f"No reranker score returned for question {index}"
            )

        retrieved_pages = sorted({
            chunk["page"] for chunk in result["chunks"]
        })

        expected_page = item["source_page"]

        rows.append({
            "question": item["question"],
            "type": item["type"],
            "answerable": expected_page is not None,
            "best_score": float(score),
            "expected_page": expected_page,
            "retrieved_pages": retrieved_pages,
            "page_hit": (
                expected_page in retrieved_pages
                if expected_page is not None
                else None
            ),
        })

        print(
            f"[{index}/{len(questions)}] "
            f"Score={score:.5f} "
            f"Expected page={expected_page} "
            f"Retrieved={retrieved_pages}"
        )

    # Save individual question results.
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "question",
                "type",
                "answerable",
                "best_score",
                "expected_page",
                "retrieved_pages",
                "page_hit",
            ],
        )
        writer.writeheader()

        for row in rows:
            writer.writerow(row)

    # Test thresholds between observed scores.
    scores = sorted({row["best_score"] for row in rows})

    candidates = [
        scores[0] - 0.001,
        *[
            (scores[i] + scores[i + 1]) / 2
            for i in range(len(scores) - 1)
        ],
        scores[-1] + 0.001,
    ]

    evaluations = [
        evaluate_threshold(rows, threshold)
        for threshold in candidates
    ]

    best = max(
        evaluations,
        key=lambda item: (
            item["balanced_accuracy"],
            item["threshold"],
        ),
    )

    answerable = [row for row in rows if row["answerable"]]
    page_hits = sum(row["page_hit"] for row in answerable)

    print("\n" + "=" * 55)
    print("GATE CALIBRATION SUMMARY")
    print("=" * 55)
    print("Questions:", len(rows))
    print("Answerable:", len(answerable))
    print("Unanswerable:", len(rows) - len(answerable))
    print(
        "Expected-page retrieval:",
        f"{page_hits}/{len(answerable)}"
    )
    print("\nBest candidate threshold:", best["threshold"])
    print("Balanced accuracy:", round(best["balanced_accuracy"], 4))
    print("Recall:", round(best["recall"], 4))
    print("Specificity:", round(best["specificity"], 4))
    print(
        "TP / FP / TN / FN:",
        best["tp"], best["fp"], best["tn"], best["fn"]
    )
    print("\nDetailed results saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    asyncio.run(main())
