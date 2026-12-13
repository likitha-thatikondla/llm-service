# Document QA Evaluation Report

Questions evaluated: 30

## Baseline vs Improved

| Metric | Baseline | Improved |
|---|---:|---:|
| Right page in top 5 | 24/24 | 24/24 |
| Right page cited | 24/24 | 24/24 |
| Answer correct | 100.0% | 100.0% |
| Correct I don't know | 6/6 | 6/6 |
| Wrong I don't know | 0/24 | 0/24 |
| Median latency (seconds) | 1.27 | 1.85 |
| p95 latency (seconds) | 1.82 | 2.13 |
| Estimated input tokens | 25397 | 55280 |
| Estimated output tokens | 638 | 641 |
| Input tokens per question | 846.6 | 1842.7 |
| Output tokens per question | 21.3 | 21.4 |
| Estimated total cost | Not configured | Not configured |
| Estimated cost per question | Not configured | Not configured |

## Evaluation Method

- Baseline: vector search only, without rewriting or gating.
- Improved: question rewriting, hybrid retrieval, reranking, and the `multisignal_or` relevance gate.
- Multi-signal gate: accept when BM25 >= 2.07566 OR reranker >= -3.57613.
- Retrieval is measured before the relevance gate.
- Citation correctness uses validated citation metadata.
- Numeric answers use numeric matching with a tolerance of 1e-9.
- Descriptive answers use normalized phrase matching.
- T12 has one manually reviewed accepted-answer variant: 'reranking selects evidence for answer generation'. The original golden expected answer is unchanged.
- Token-level F1 is used as a secondary fallback with a threshold of 0.50.
- Answer matching method is recorded for each question in the CSV.
- This is a deterministic evaluation, not an LLM judge.
- Token counts are estimates based on characters divided by four.
- Token counts are not provider-reported usage.
- Cost uses configured INPUT_COST_PER_MILLION and OUTPUT_COST_PER_MILLION rates.

## CI Score

CI score = (correct answers on answerable questions + correct abstentions on unanswerable questions) / total questions.

- Baseline score: 1.000
- Improved score: 1.000

## Failure Review

Failure causes and fixes require manual inspection. They are not inferred automatically.

| Mode | ID | Type | Failure | Cause (manual review) | Fix attempted |
|---|---|---|---|---|---|
| None | None | None | No failures detected | N/A | N/A |

## Per-question Results

Detailed results: `question_results.csv`

## Configuration

- Gate mode: `multisignal_or`
- BM25 threshold: `2.07566`
- Reranker threshold: `-3.57613`
- Answer F1 threshold: `0.5`

**Note:** A successful evaluation run does not by itself establish that manual failure reviews have been completed.
