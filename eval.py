
"""Evaluate baseline and improved document QA pipelines."""

import argparse
import asyncio
import csv
import json
import math
import os
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import app.config

from app.ingestion.embedder import embed_query
from app.retrieval.search import cosine_similarity, hybrid_search
from app.retrieval.question_rewriter import rewrite_question
from app.retrieval.reranker import rerank_chunks
from app.retrieval.gate import check_relevance
from app.retrieval.answer_generator import (
    generate_answer,
    UNKNOWN_ANSWER,
)


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

GOLDEN_PATH = BASE_DIR / "golden.json"
CHUNKS_PATH = BASE_DIR / "data" / "chunks.json"
VECTORS_PATH = BASE_DIR / "data" / "vectors.npy"

REPORT_PATH = BASE_DIR / "report.md"
OUTPUT_DIR = BASE_DIR / "eval_outputs"
RESULTS_CSV = OUTPUT_DIR / "question_results.csv"

# Keep these defaults synchronized with app/retrieval/pipeline.py.
GATE_MODE = os.getenv("RELEVANCE_GATE_MODE", "multisignal_or").strip().lower()
RERANKER_THRESHOLD = float(os.getenv("RERANKER_THRESHOLD", "-3.57613"))
BM25_THRESHOLD = float(os.getenv("BM25_THRESHOLD", "2.07566"))

if GATE_MODE not in {"reranker", "multisignal_or"}:
    raise ValueError(
        "RELEVANCE_GATE_MODE must be 'reranker' or 'multisignal_or'."
    )

if not math.isfinite(RERANKER_THRESHOLD) or not math.isfinite(BM25_THRESHOLD):
    raise ValueError("Gate thresholds must be finite.")

ANSWER_F1_THRESHOLD = 0.50

# Manually reviewed semantic variant. The original golden-set answer remains
# unchanged; this phrase captures the same required action in T12.
REVIEWED_ACCEPTED_VARIANTS = {
    "T12": [
        "reranking selects evidence for answer generation",
    ],
}

NEGATION_WORDS = {
    "not", "no", "never", "without",
    "cannot", "can't", "neither",
}


# =========================================================
# DATA LOADING
# =========================================================

def get_expected_page(item):
    """Read the expected source page from a golden question."""

    for key in ("expected_page", "source_page", "page"):
        if item.get(key) is not None:
            return int(item[key])

    return None


def load_data():
    """Load and validate the golden set, chunks and vectors."""

    for path in (GOLDEN_PATH, CHUNKS_PATH, VECTORS_PATH):
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

    with GOLDEN_PATH.open(encoding="utf-8") as file:
        golden = json.load(file)

    with CHUNKS_PATH.open(encoding="utf-8") as file:
        chunks = json.load(file)

    vectors = np.load(VECTORS_PATH)

    if not isinstance(golden, list) or len(golden) != 30:
        raise ValueError("golden.json must contain exactly 30 questions.")

    if not isinstance(chunks, list) or not chunks:
        raise ValueError("chunks.json must contain a non-empty list.")

    if vectors.ndim != 2 or len(chunks) != len(vectors):
        raise ValueError("Chunk count and vector dimensions do not match.")

    if not np.isfinite(vectors).all():
        raise ValueError("vectors.npy contains invalid values.")

    expected_distribution = {
        "text": 12,
        "table": 6,
        "scan": 6,
        "unanswerable": 6,
    }

    if any(not isinstance(item, dict) for item in golden):
        raise ValueError("Every golden question must be a JSON object.")

    distribution = Counter(item.get("type") for item in golden)

    if distribution != expected_distribution:
        raise ValueError(
            f"Incorrect golden-set distribution: {dict(distribution)}"
        )

    for index, item in enumerate(golden, start=1):
        if not item.get("question"):
            raise ValueError(f"Question {index} has no question text.")

        if item["type"] != "unanswerable":
            if item.get("expected_answer") is None:
                raise ValueError(
                    f"Question {index} has no expected answer."
                )

            if get_expected_page(item) is None:
                raise ValueError(
                    f"Question {index} has no expected source page."
                )

    return golden, chunks, vectors


# =========================================================
# QUESTION SELECTION
# =========================================================

def select_questions(golden, count):
    """Select a balanced deterministic subset."""

    if count >= len(golden):
        return golden

    buckets = defaultdict(list)

    for item in golden:
        buckets[item["type"]].append(item)

    selected = []
    question_types = ["text", "table", "scan", "unanswerable"]

    while len(selected) < count:
        added = False

        for question_type in question_types:
            if buckets[question_type]:
                selected.append(buckets[question_type].pop(0))
                added = True

                if len(selected) == count:
                    break

        if not added:
            break

    return selected


# =========================================================
# ANSWER NORMALIZATION AND EVALUATION
# =========================================================

def tokenize(text):
    """Return lowercase alphanumeric tokens."""

    return re.findall(r"\b[a-z0-9]+\b", str(text).lower())


def normalize_token(token):
    """
    Apply limited grammatical normalization.

    This handles common variations such as:
    check -> checking
    recommend -> recommends
    """

    token = token.lower()

    if len(token) > 5 and token.endswith("ing"):
        token = token[:-3]

        if (
            len(token) > 2
            and token[-1] == token[-2]
        ):
            token = token[:-1]

    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]

    elif len(token) > 3 and token.endswith("s"):
        token = token[:-1]

    return token


def normalized_tokens(text):
    return [
        normalize_token(token)
        for token in tokenize(text)
    ]


def answer_f1(predicted, expected):
    """Calculate multiset token-level F1 for diagnostic purposes."""

    predicted_tokens = tokenize(predicted)
    expected_tokens = tokenize(expected)

    if not predicted_tokens or not expected_tokens:
        return 0.0

    overlap = sum(
        (Counter(predicted_tokens) & Counter(expected_tokens)).values()
    )

    if overlap == 0:
        return 0.0

    precision = overlap / len(predicted_tokens)
    recall = overlap / len(expected_tokens)

    return 2 * precision * recall / (precision + recall)


def contains_expected_phrase(predicted, expected):
    """
    Check whether the expected answer occurs as a normalized phrase.

    The phrase must occur contiguously. A nearby negation prevents
    an otherwise matching phrase from being accepted.
    """

    predicted_tokens = normalized_tokens(predicted)
    expected_tokens = normalized_tokens(expected)

    if not expected_tokens:
        return False

    phrase_length = len(expected_tokens)

    for start in range(
        len(predicted_tokens) - phrase_length + 1
    ):
        candidate = predicted_tokens[
            start:start + phrase_length
        ]

        if candidate != expected_tokens:
            continue

        preceding_tokens = predicted_tokens[
            max(0, start - 3):start
        ]

        if any(
            token in NEGATION_WORDS
            for token in preceding_tokens
        ):
            continue

        return True

    return False


def answer_matches(predicted, expected):
    """
    Evaluate numeric answers numerically.

    Evaluate descriptive answers through normalized phrase matching,
    with token F1 as a secondary fallback.
    """

    expected_text = str(expected).strip()

    # Numeric expected answers.
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", expected_text):

        expected_value = float(expected_text)

        # Remove page citations before extracting numeric values.
        answer_without_citations = re.sub(
            r"\[p\.\d+\]",
            "",
            str(predicted),
            flags=re.IGNORECASE,
        )

        numbers = re.findall(
            r"(?<![A-Za-z0-9])[-+]?\d+(?:\.\d+)?",
            answer_without_citations,
        )

        matched = any(
            np.isclose(
                float(number),
                expected_value,
                rtol=0,
                atol=1e-9,
            )
            for number in numbers
        )

        return matched, "numeric_match" if matched else "numeric_mismatch"

    # Descriptive expected answers.
    if contains_expected_phrase(predicted, expected):
        return True, "normalized_phrase_match"

    score = answer_f1(predicted, expected)

    if score >= ANSWER_F1_THRESHOLD:
        return True, "token_f1_fallback"

    return False, "no_match"


def is_abstention(answer):
    """Identify an abstention response."""

    normalized = " ".join(str(answer).lower().split())

    return (
        normalized == UNKNOWN_ANSWER.lower()
        or "i don't know" in normalized
    )


# =========================================================
# TOKEN AND COST ESTIMATION
# =========================================================

def estimate_tokens(text):
    """Approximate tokens using characters divided by four."""

    return max(1, len(str(text)) // 4)


def estimate_input_tokens(question, evidence, mode, candidates=None):
    total = estimate_tokens(question)

    if mode == "improved":
        # Query embedding and reranker input estimates.
        total += estimate_tokens(question)

        for chunk in candidates or []:
            chunk_text = chunk.get(
                "text",
                chunk.get("content", ""),
            )
            total += estimate_tokens(chunk_text)

    if evidence:
        evidence_text = "\n\n".join(
            f"[PAGE {chunk['page']}]\n"
            f"{chunk.get('text', chunk.get('content', ''))}"
            for chunk in evidence
        )

        total += estimate_tokens(
            question + "\n" + evidence_text
        )

    return total


def calculate_cost(input_tokens, output_tokens):
    """Calculate cost only when provider rates are configured."""

    input_rate = os.getenv("INPUT_COST_PER_MILLION")
    output_rate = os.getenv("OUTPUT_COST_PER_MILLION")

    if input_rate is None or output_rate is None:
        return None

    return (
        input_tokens * float(input_rate) / 1_000_000
        + output_tokens * float(output_rate) / 1_000_000
    )


# =========================================================
# INDIVIDUAL QUESTION EVALUATION
# =========================================================

async def evaluate_question(item, chunks, vectors, mode):

    question = item["question"]
    question_type = item["type"]

    answerable = question_type != "unanswerable"
    expected_page = get_expected_page(item)

    start_time = time.perf_counter()

    candidates = []
    retrieved = []
    evidence = []

    best_score = None
    gate_found = True
    result_question = question

    # -----------------------------------------------------
    # BASELINE: VECTOR SEARCH ONLY
    # -----------------------------------------------------

    if mode == "baseline":

        query_vector = await embed_query(question)

        similarities = cosine_similarity(
            query_vector,
            vectors,
        )

        top_indices = np.argsort(
            -similarities,
            kind="stable",
        )[:5]

        for index in top_indices:
            chunk = chunks[int(index)].copy()
            chunk["vector_score"] = float(similarities[index])
            retrieved.append(chunk)

        evidence = retrieved

    # -----------------------------------------------------
    # IMPROVED: REWRITE + HYBRID + RERANK + GATE
    # -----------------------------------------------------

    elif mode == "improved":

        result_question = await rewrite_question(
            question,
            history=None,
        )

        query_vector = await embed_query(result_question)

        candidates = hybrid_search(
            question=result_question,
            chunks=chunks,
            vectors=vectors,
            query_vector=query_vector,
            top_k=20,
        )

        reranked = await rerank_chunks(
            question=result_question,
            chunks=candidates,
            top_k=5,
        )

        retrieved = reranked

        reranker_pass = False
        bm25_pass = False
        bm25_score = None

        if reranked:
            try:
                best_score = float(reranked[0]["rerank_score"])
            except (KeyError, TypeError, ValueError):
                best_score = None

            bm25_values = []
            for chunk in reranked:
                try:
                    value = float(chunk["bm25_score"])
                except (KeyError, TypeError, ValueError):
                    continue

                if math.isfinite(value):
                    bm25_values.append(value)

            bm25_score = max(bm25_values) if bm25_values else None

            reranker_pass = (
                best_score is not None
                and math.isfinite(best_score)
                and best_score >= RERANKER_THRESHOLD
            )
            bm25_pass = (
                bm25_score is not None
                and bm25_score >= BM25_THRESHOLD
            )

            if GATE_MODE == "reranker":
                gate_found, _ = check_relevance(
                    reranked_chunks=reranked,
                    threshold=RERANKER_THRESHOLD,
                )
            else:
                # Must match app/retrieval/pipeline.py exactly:
                # accept when either BM25 OR reranker threshold passes.
                gate_found = bm25_pass or reranker_pass
        else:
            gate_found = False

        # Measure retrieval independently of gate acceptance.
        evidence = reranked if gate_found else []

    else:
        raise ValueError(f"Unknown evaluation mode: {mode}")

    # -----------------------------------------------------
    # ANSWER GENERATION
    # -----------------------------------------------------

    if evidence:
        answer_result = await generate_answer(
            result_question,
            evidence,
        )
    else:
        answer_result = {
            "answer": UNKNOWN_ANSWER,
            "found": False,
            "citations": [],
        }

    latency = time.perf_counter() - start_time

    answer = answer_result.get("answer", UNKNOWN_ANSWER)
    citations = answer_result.get("citations", [])

    # -----------------------------------------------------
    # RETRIEVAL METRICS
    # -----------------------------------------------------

    retrieved_pages = {
        int(chunk["page"])
        for chunk in retrieved
    }

    right_page_retrieved = (
        expected_page in retrieved_pages
        if answerable else None
    )

    # -----------------------------------------------------
    # CITATION METRICS
    # -----------------------------------------------------

    cited_pages = {
        int(citation["page"])
        for citation in citations
        if isinstance(citation, dict)
        and citation.get("page") is not None
    }

    right_page_cited = (
        expected_page in cited_pages
        if answerable else None
    )

    # -----------------------------------------------------
    # ANSWER CORRECTNESS
    # -----------------------------------------------------

    abstained = is_abstention(answer)

    if answerable:

        f1 = answer_f1(
            answer,
            item["expected_answer"],
        )

        answer_correct, match_method = answer_matches(
            answer,
            item["expected_answer"],
        )

        # Apply only explicitly reviewed alternatives for the named golden
        # question. Keep the original expected_answer unchanged in the CSV.
        if not answer_correct and not abstained:
            for accepted_variant in REVIEWED_ACCEPTED_VARIANTS.get(
                str(item.get("id", "")), []
            ):
                variant_match, _ = answer_matches(answer, accepted_variant)
                if variant_match:
                    answer_correct = True
                    match_method = "reviewed_variant_match"
                    break

        answer_correct = answer_correct and not abstained

        if abstained:
            match_method = "abstention"

        correct_abstention = None
        wrong_abstention = abstained

    else:

        f1 = None
        answer_correct = None
        match_method = "not_applicable"

        correct_abstention = abstained
        wrong_abstention = None

    # -----------------------------------------------------
    # TOKEN AND COST ESTIMATES
    # -----------------------------------------------------

    input_tokens = estimate_input_tokens(
        question=result_question,
        evidence=evidence,
        mode=mode,
        candidates=candidates,
    )

    output_tokens = estimate_tokens(answer)

    cost = calculate_cost(
        input_tokens,
        output_tokens,
    )

    return {
        "id": item.get("id", question[:40]),
        "question": question,
        "type": question_type,
        "mode": mode,
        "answerable": answerable,
        "expected_answer": item.get("expected_answer", ""),
        "expected_page": expected_page,
        "answer": answer,
        "answer_f1": f1,
        "answer_correct": answer_correct,
        "answer_match_method": match_method,
        "retrieved_pages": sorted(retrieved_pages),
        "cited_pages": sorted(cited_pages),
        "right_page_retrieved": right_page_retrieved,
        "right_page_cited": right_page_cited,
        "correct_abstention": correct_abstention,
        "wrong_abstention": wrong_abstention,
        "gate_found": gate_found,
        "gate_mode": GATE_MODE if mode == "improved" else "none",
        "best_score": best_score,
        "bm25_score": bm25_score if mode == "improved" else None,
        "reranker_pass": reranker_pass if mode == "improved" else None,
        "bm25_pass": bm25_pass if mode == "improved" else None,
        "latency_seconds": latency,
        "input_tokens_estimated": input_tokens,
        "output_tokens_estimated": output_tokens,
        "cost_estimated": cost,
    }


# =========================================================
# METRICS
# =========================================================

def safe_percentage(numerator, denominator):
    if denominator == 0:
        return 0.0

    return numerator * 100.0 / denominator


def calculate_metrics(results):

    answerable = [
        result for result in results
        if result["answerable"]
    ]

    unanswerable = [
        result for result in results
        if not result["answerable"]
    ]

    total = len(results)

    right_page = sum(
        bool(result["right_page_retrieved"])
        for result in answerable
    )

    right_citation = sum(
        bool(result["right_page_cited"])
        for result in answerable
    )

    correct_answers = sum(
        bool(result["answer_correct"])
        for result in answerable
    )

    correct_abstentions = sum(
        bool(result["correct_abstention"])
        for result in unanswerable
    )

    wrong_abstentions = sum(
        bool(result["wrong_abstention"])
        for result in answerable
    )

    latencies = [
        result["latency_seconds"]
        for result in results
    ]

    input_tokens = sum(
        result["input_tokens_estimated"]
        for result in results
    )

    output_tokens = sum(
        result["output_tokens_estimated"]
        for result in results
    )

    costs = [
        result["cost_estimated"]
        for result in results
    ]

    all_costs_available = (
        bool(costs)
        and all(cost is not None for cost in costs)
    )

    ci_score = (
        (correct_answers + correct_abstentions) / total
        if total else 0.0
    )

    return {
        "total": total,
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "right_page": right_page,
        "right_citation": right_citation,
        "correct_answers": correct_answers,
        "correct_abstentions": correct_abstentions,
        "wrong_abstentions": wrong_abstentions,
        "answer_accuracy": safe_percentage(
            correct_answers,
            len(answerable),
        ),
        "median_latency": (
            statistics.median(latencies)
            if latencies else 0.0
        ),
        "p95_latency": (
            float(np.percentile(latencies, 95))
            if latencies else 0.0
        ),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "input_tokens_per_question": (
            input_tokens / total if total else 0.0
        ),
        "output_tokens_per_question": (
            output_tokens / total if total else 0.0
        ),
        "total_cost": (
            sum(costs) if all_costs_available else None
        ),
        "cost_per_question": (
            sum(costs) / total
            if all_costs_available and total else None
        ),
        "ci_score": ci_score,
    }


# =========================================================
# CSV OUTPUT
# =========================================================

def save_results_csv(baseline, improved):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = baseline + improved

    if not rows:
        return

    with RESULTS_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


# =========================================================
# FAILURE IDENTIFICATION
# =========================================================

def identify_failures(results):

    failures = []

    for result in results:

        reasons = []

        if result["answerable"]:

            if not result["right_page_retrieved"]:
                reasons.append("Expected page not retrieved in top five")

            if not result["right_page_cited"]:
                reasons.append("Expected page not cited")

            if not result["answer_correct"]:
                reasons.append("Answer failed correctness evaluation")

            if result["wrong_abstention"]:
                reasons.append("Incorrect abstention")

        elif not result["correct_abstention"]:
            reasons.append("Failed to abstain on unanswerable question")

        if reasons:
            failure = result.copy()
            failure["failure_reason"] = "; ".join(reasons)
            failures.append(failure)

    return failures


# =========================================================
# REPORT GENERATION
# =========================================================

def format_cost(value):

    if value is None:
        return "Not configured"

    return f"${value:.8f}"


def build_report(baseline, improved, bm, im):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    lines = []

    def add(line=""):
        lines.append(str(line))

    add("# Document QA Evaluation Report")
    add()
    add(f"Questions evaluated: {len(baseline)}")
    add()
    add("## Baseline vs Improved")
    add()
    add("| Metric | Baseline | Improved |")
    add("|---|---:|---:|")

    add(
        f"| Right page in top 5 | "
        f"{bm['right_page']}/{bm['answerable_count']} | "
        f"{im['right_page']}/{im['answerable_count']} |"
    )

    add(
        f"| Right page cited | "
        f"{bm['right_citation']}/{bm['answerable_count']} | "
        f"{im['right_citation']}/{im['answerable_count']} |"
    )

    add(
        f"| Answer correct | "
        f"{bm['answer_accuracy']:.1f}% | "
        f"{im['answer_accuracy']:.1f}% |"
    )

    add(
        f"| Correct I don't know | "
        f"{bm['correct_abstentions']}/{bm['unanswerable_count']} | "
        f"{im['correct_abstentions']}/{im['unanswerable_count']} |"
    )

    add(
        f"| Wrong I don't know | "
        f"{bm['wrong_abstentions']}/{bm['answerable_count']} | "
        f"{im['wrong_abstentions']}/{im['answerable_count']} |"
    )

    add(
        f"| Median latency (seconds) | "
        f"{bm['median_latency']:.2f} | "
        f"{im['median_latency']:.2f} |"
    )

    add(
        f"| p95 latency (seconds) | "
        f"{bm['p95_latency']:.2f} | "
        f"{im['p95_latency']:.2f} |"
    )

    add(
        f"| Estimated input tokens | "
        f"{bm['input_tokens']} | {im['input_tokens']} |"
    )

    add(
        f"| Estimated output tokens | "
        f"{bm['output_tokens']} | {im['output_tokens']} |"
    )

    add(
        f"| Input tokens per question | "
        f"{bm['input_tokens_per_question']:.1f} | "
        f"{im['input_tokens_per_question']:.1f} |"
    )

    add(
        f"| Output tokens per question | "
        f"{bm['output_tokens_per_question']:.1f} | "
        f"{im['output_tokens_per_question']:.1f} |"
    )

    add(
        f"| Estimated total cost | "
        f"{format_cost(bm['total_cost'])} | "
        f"{format_cost(im['total_cost'])} |"
    )

    add(
        f"| Estimated cost per question | "
        f"{format_cost(bm['cost_per_question'])} | "
        f"{format_cost(im['cost_per_question'])} |"
    )

    add()
    add("## Evaluation Method")
    add()
    add("- Baseline: vector search only, without rewriting or gating.")
    add(
        "- Improved: question rewriting, hybrid retrieval, reranking, "
        f"and the `{GATE_MODE}` relevance gate."
    )
    if GATE_MODE == "multisignal_or":
        add(
            f"- Multi-signal gate: accept when BM25 >= {BM25_THRESHOLD:.5f} "
            f"OR reranker >= {RERANKER_THRESHOLD:.5f}."
        )
    else:
        add(f"- Reranker-only gate threshold: {RERANKER_THRESHOLD:.5f}.")
    add("- Retrieval is measured before the relevance gate.")
    add("- Citation correctness uses validated citation metadata.")
    add("- Numeric answers use numeric matching with a tolerance of 1e-9.")
    add("- Descriptive answers use normalized phrase matching.")
    add(
        "- T12 has one manually reviewed accepted-answer variant: "
        "'reranking selects evidence for answer generation'. "
        "The original golden expected answer is unchanged."
    )
    add(
        f"- Token-level F1 is used as a secondary fallback "
        f"with a threshold of {ANSWER_F1_THRESHOLD:.2f}."
    )
    add("- Answer matching method is recorded for each question in the CSV.")
    add("- This is a deterministic evaluation, not an LLM judge.")
    add("- Token counts are estimates based on characters divided by four.")
    add("- Token counts are not provider-reported usage.")
    add("- Cost uses configured INPUT_COST_PER_MILLION and OUTPUT_COST_PER_MILLION rates.")
    add()
    add("## CI Score")
    add()
    add(
        "CI score = (correct answers on answerable questions + "
        "correct abstentions on unanswerable questions) / total questions."
    )
    add()
    add(f"- Baseline score: {bm['ci_score']:.3f}")
    add(f"- Improved score: {im['ci_score']:.3f}")
    add()
    add("## Failure Review")
    add()
    add(
        "Failure causes and fixes require manual inspection. "
        "They are not inferred automatically."
    )
    add()
    add(
        "| Mode | ID | Type | Failure | "
        "Cause (manual review) | Fix attempted |"
    )
    add("|---|---|---|---|---|---|")

    combined = (
        [("Baseline", item) for item in identify_failures(baseline)]
        + [("Improved", item) for item in identify_failures(improved)]
    )

    if combined:
        for mode, failure in combined:
            add(
                f"| {mode} | {failure['id']} | "
                f"{failure['type']} | "
                f"{failure['failure_reason']} | "
                "Pending | Pending |"
            )
    else:
        add(
            "| None | None | None | No failures detected | N/A | N/A |"
        )

    add()
    add("## Per-question Results")
    add()
    add(f"Detailed results: `{RESULTS_CSV.name}`")
    add()
    add("## Configuration")
    add()
    add(f"- Gate mode: `{GATE_MODE}`")
    add(f"- BM25 threshold: `{BM25_THRESHOLD}`")
    add(f"- Reranker threshold: `{RERANKER_THRESHOLD}`")
    add(f"- Answer F1 threshold: `{ANSWER_F1_THRESHOLD}`")
    add()
    add(
        "**Note:** A successful evaluation run does not by itself "
        "establish that manual failure reviews have been completed."
    )

    report_text = "\n".join(str(line) for line in lines) + "\n"

    REPORT_PATH.write_text(
        report_text,
        encoding="utf-8",
    )


# =========================================================
# MAIN EVALUATION
# =========================================================

async def run_evaluation(args):

    golden, chunks, vectors = load_data()

    questions = select_questions(golden, args.n)

    baseline_results = []
    improved_results = []

    print(f"Loaded {len(golden)} golden questions.")
    print(f"Evaluating {len(questions)} questions.")
    print(f"Gate mode: {GATE_MODE}")
    print(f"BM25 threshold: {BM25_THRESHOLD}")
    print(f"Reranker threshold: {RERANKER_THRESHOLD}")
    print()

    for index, item in enumerate(questions, start=1):

        question_id = item.get("id", f"Q{index:02d}")

        print(
            f"[{index}/{len(questions)}] "
            f"{question_id} - {item['type']}"
        )

        baseline_result = await evaluate_question(
            item,
            chunks,
            vectors,
            "baseline",
        )

        baseline_results.append(baseline_result)

        if args.pause:
            await asyncio.sleep(args.pause)

        improved_result = await evaluate_question(
            item,
            chunks,
            vectors,
            "improved",
        )

        improved_results.append(improved_result)

        if args.pause:
            await asyncio.sleep(args.pause)

    bm = calculate_metrics(baseline_results)
    im = calculate_metrics(improved_results)

    save_results_csv(
        baseline_results,
        improved_results,
    )

    build_report(
        baseline_results,
        improved_results,
        bm,
        im,
    )

    print()
    print("Evaluation complete.")
    print()

    print(f"Baseline answer accuracy: {bm['answer_accuracy']:.1f}%")
    print(f"Improved answer accuracy: {im['answer_accuracy']:.1f}%")
    print(f"Baseline CI score: {bm['ci_score']:.3f}")
    print(f"Improved CI score: {im['ci_score']:.3f}")
    print(f"Required minimum: {args.min_score:.3f}")

    print()
    print(f"Report saved: {REPORT_PATH}")
    print(f"Results saved: {RESULTS_CSV}")

    if im["ci_score"] < args.min_score:
        print()
        print("[FAIL] Evaluation threshold not satisfied.")
        return 1

    print()
    print("[PASS] Evaluation threshold satisfied.")
    return 0


# =========================================================
# CLI
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Evaluate document QA baseline and improved pipelines."
    )

    parser.add_argument(
        "--n",
        type=int,
        default=30,
        help="Number of golden questions to evaluate.",
    )

    parser.add_argument(
        "--min-score",
        type=float,
        default=0.70,
        help="Minimum required improved evaluation score.",
    )

    parser.add_argument(
        "--pause",
        type=float,
        default=1.0,
        help="Pause between API-backed evaluation requests.",
    )

    args = parser.parse_args()

    if not 1 <= args.n <= 30:
        parser.error("--n must be between 1 and 30.")

    if not 0 <= args.min_score <= 1:
        parser.error("--min-score must be between 0 and 1.")

    if args.pause < 0:
        parser.error("--pause cannot be negative.")

    try:
        exit_code = asyncio.run(run_evaluation(args))

    except KeyboardInterrupt:
        print("\nEvaluation interrupted.")
        exit_code = 130

    except Exception as exc:
        print()
        print(f"[ERROR] Evaluation failed: {exc}")
        exit_code = 1

    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
