
"""Compare candidate multi-signal relevance gate rules.

Exploratory analysis only: uses the existing 30-question calibration set.
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "eval" / "gate_multisignal_calibration.csv"

FEATURES = {
    "vector": "vector_score_max",
    "bm25": "bm25_score_max",
    "reranker": "rerank_score_max",
}


def load_data():
    with INPUT.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    for row in rows:
        row["answerable"] = row["answerable"].lower() == "true"
        for column in FEATURES.values():
            row[column] = float(row[column])

    return rows


def metrics(rows, accepted):
    tp = sum(p and r["answerable"] for r, p in zip(rows, accepted))
    fp = sum(p and not r["answerable"] for r, p in zip(rows, accepted))
    tn = sum(not p and not r["answerable"] for r, p in zip(rows, accepted))
    fn = sum(not p and r["answerable"] for r, p in zip(rows, accepted))

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    specificity = tn / (tn + fp) if tn + fp else 0
    balanced = (recall + specificity) / 2

    return tp, fp, tn, fn, precision, recall, specificity, balanced


def thresholds(rows, column):
    values = sorted({r[column] for r in rows})
    return [
        (a + b) / 2
        for a, b in zip(values, values[1:])
    ]


def evaluate_single(rows, name, column):
    results = []

    for threshold in thresholds(rows, column):
        accepted = [r[column] >= threshold for r in rows]
        result = metrics(rows, accepted)
        results.append((result[-1], threshold, result))

    return sorted(results, reverse=True)


def evaluate_combined(rows):
    results = []

    for bm25_threshold in thresholds(rows, FEATURES["bm25"]):
        for rerank_threshold in thresholds(rows, FEATURES["reranker"]):
            accepted = [
                r[FEATURES["bm25"]] >= bm25_threshold
                and r[FEATURES["reranker"]] >= rerank_threshold
                for r in rows
            ]

            result = metrics(rows, accepted)
            results.append((
                result[-1],
                bm25_threshold,
                rerank_threshold,
                result,
            ))

    return sorted(results, reverse=True)


def print_result(label, result):
    tp, fp, tn, fn, precision, recall, specificity, balanced = result

    print(
        f"{label}: TP={tp} FP={fp} TN={tn} FN={fn} | "
        f"Precision={precision:.3f} Recall={recall:.3f} "
        f"Specificity={specificity:.3f} "
        f"Balanced accuracy={balanced:.3f}"
    )


def main():
    rows = load_data()

    print(f"Questions: {len(rows)}")
    print("\nBEST SINGLE-SIGNAL RULES")

    for name, column in FEATURES.items():
        best = evaluate_single(rows, name, column)[:3]

        print(f"\n{name.upper()}")

        for _, threshold, result in best:
            print_result(f"threshold={threshold:.5f}", result)

    print("\nBEST BM25 + RERANKER AND-RULES")

    for _, bm25_threshold, rerank_threshold, result in (
        evaluate_combined(rows)[:10]
    ):
        print_result(
            f"BM25>={bm25_threshold:.5f} AND "
            f"reranker>={rerank_threshold:.5f}",
            result,
        )


if __name__ == "__main__":
    main()
