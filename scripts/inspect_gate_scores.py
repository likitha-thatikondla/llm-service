
import csv
from pathlib import Path

path = Path("eval/gate_calibration.csv")

with path.open(encoding="utf-8", newline="") as file:
    rows = list(csv.DictReader(file))

answerable = [
    float(row["best_score"])
    for row in rows
    if row["answerable"].lower() == "true"
]

unanswerable = [
    float(row["best_score"])
    for row in rows
    if row["answerable"].lower() == "false"
]

print("ANSWERABLE QUESTIONS")
print("Count:", len(answerable))
print("Minimum:", min(answerable))
print("Maximum:", max(answerable))

print("\nUNANSWERABLE QUESTIONS")
print("Count:", len(unanswerable))
print("Minimum:", min(unanswerable))
print("Maximum:", max(unanswerable))

print("\nTHRESHOLD ANALYSIS")

for threshold in sorted(set(answerable + unanswerable)):
    tp = sum(score >= threshold for score in answerable)
    fp = sum(score >= threshold for score in unanswerable)

    recall = tp / len(answerable)
    specificity = (len(unanswerable) - fp) / len(unanswerable)

    if specificity >= 0.80:
        print(
            f"Threshold: {threshold:.6f} | "
            f"Recall: {recall:.2f} | "
            f"Specificity: {specificity:.2f}"
        )
