# Document QA Evaluation Report

Questions evaluated: 30

## Baseline vs Improved

| Metric | Baseline | Improved |
|---|---:|---:|
| Right page in top 5 | 24/24 | 24/24 |
| Right page cited | 24/24 | 20/24 |
| Answer correct | 95.8% | 83.3% |
| Correct I don't know | 6/6 | 6/6 |
| Wrong I don't know | 0/24 | 4/24 |
| Median latency (seconds) | 1.39 | 1.64 |
| p95 latency (seconds) | 2.33 | 2.34 |
| Estimated input tokens | 25397 | 50546 |
| Estimated output tokens | 640 | 611 |
| Input tokens per question | 846.6 | 1684.9 |
| Output tokens per question | 21.3 | 20.4 |
| Estimated total cost | Not configured | Not configured |
| Estimated cost per question | Not configured | Not configured |

## Evaluation Method

- Baseline: vector search only, without rewriting or gating.
- Improved: question rewriting, hybrid retrieval, reranking and relevance gating.
- Retrieval is measured before the relevance gate.
- Citation correctness uses validated citation metadata.
- Numeric answers use numeric matching with a tolerance of 1e-9.
- Descriptive answers use normalized phrase matching.
- Token-level F1 is used as a secondary fallback with a threshold of 0.50.
- Answer matching method is recorded for each question in the CSV.
- This is a deterministic evaluation, not an LLM judge.
- Token counts are estimates based on characters divided by four.
- Token counts are not provider-reported usage.
- Cost uses configured INPUT_COST_PER_MILLION and OUTPUT_COST_PER_MILLION rates.

## CI Score

CI score = (correct answers on answerable questions + correct abstentions on unanswerable questions) / total questions.

- Baseline score: 0.967
- Improved score: 0.867

## Failure Review

Failure causes and fixes require manual inspection. They are not inferred automatically.

| Mode | ID | Type | Failure | Cause (manual review) | Fix attempted |
|---|---|---|---|---|---|
| Baseline | T12 | text | Answer failed correctness evaluation | Pending | Pending |
| Improved | T04 | text | Expected page not cited; Answer failed correctness evaluation; Incorrect abstention | Pending | Pending |
| Improved | T05 | text | Expected page not cited; Answer failed correctness evaluation; Incorrect abstention | Pending | Pending |
| Improved | T10 | text | Expected page not cited; Answer failed correctness evaluation; Incorrect abstention | Pending | Pending |
| Improved | T12 | text | Expected page not cited; Answer failed correctness evaluation; Incorrect abstention | Pending | Pending |

## Per-question Results

Detailed results: `question_results.csv`

## Configuration

- Relevance threshold: `-3.573017`
- Answer F1 threshold: `0.5`

**Note:** A successful evaluation run does not by itself establish that manual failure reviews have been completed.
