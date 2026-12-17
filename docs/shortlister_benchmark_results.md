# Benchmark results

All three configurations used the same 40 C2 and 40 C3 tasks.
The paired C1 comparison uses 40 tasks from the already scored baseline, with the same UUIDs in both runs.
All runs used `qwen2.5:7b` and the VAKRA evaluator configured with `gpt-oss:20b`.
VAKRA accuracy is the share of tasks passed by the evaluator.
Shortlist recall is the share of reference tools retained.
The final tool budget is 20 for both the narrow baseline and the hybrid.

| Metric | Baseline (k=128) | Baseline (k=20) | Hybrid reranker (k=20) |
| --- | ---: | ---: | ---: |
| C1 VAKRA accuracy | **27.5% (11/40)** | N/A | 15.0% (6/40) |
| C2 VAKRA accuracy | 45.0% (18/40) | 47.5% (19/40) | **55.0% (22/40)** |
| C3 VAKRA accuracy | 12.5% (5/40) | 17.5% (7/40) | **20.0% (8/40)** |
| Combined C2–C3 VAKRA accuracy | 28.75% (23/80) | 32.5% (26/80) | **37.5% (30/80)** |
| C2 shortlist recall | 100.0% | 87.5% | 100.0% |
| C3 shortlist recall | 98.75% | 73.75% | 88.75% |
| Failed tool executions across C2 and C3 | 12 | 10 | 0 |
| C1 failed tool executions | 3 | N/A | 15 |
| C1 mean time per task | 21.6 s | N/A | 33.7 s |
| C2 mean time per task | 31.5 s | 10.2 s | 47.5 s |
| C3 mean time per task | 49.1 s | 31.5 s | 71.4 s |

Across C2 and C3, 13 tasks changed from fail to pass and 6 changed from pass to fail against the `k=128` baseline.
The hybrid improved accuracy on this sample and increased wall-clock time with CPU reranking.
Failed tool executions count runtime errors.
The review report lists tool choices that need semantic inspection.

## Ranking metrics

These metrics compare the tool lists with reference tool names, independently of the LLM judge.
Recall@20 measures reference coverage, nDCG@20 rewards ranking relevant tools higher, MRR@20 uses the position of the first reference tool, and F1@20 balances precision and recall.
Values are means per task.

| Capability and sample | Metric | Baseline (k=20) | Hybrid reranker (k=20) |
| --- | --- | ---: | ---: |
| C2, same 40 tasks | Recall@20 | 87.50% | 100.00% |
| C2, same 40 tasks | nDCG@20 | 0.632 | 0.826 |
| C2, same 40 tasks | MRR@20 | 0.557 | 0.768 |
| C2, same 40 tasks | F1@20 | 0.083 | 0.095 |
| C3, same 40 tasks | Recall@20 | 73.75% | 88.75% |
| C3, same 40 tasks | nDCG@20 | 0.472 | 0.707 |
| C3, same 40 tasks | MRR@20 | 0.485 | 0.753 |
| C3, same 40 tasks | F1@20 | 0.138 | 0.165 |

The `k=128` baseline ranked tools only when the catalog exceeded its limit.
The comparison below restricts every variant to those same UUIDs and evaluates the first 20 positions.
The two baseline variants had identical top-20 rankings on those subsets.

| Shared ranked subset | Variant | Recall@20 | nDCG@20 | MRR@20 | F1@20 |
| --- | --- | ---: | ---: | ---: | ---: |
| C2, 19 tasks | Both baselines | 89.47% | 0.653 | 0.582 | 0.085 |
| C2, 19 tasks | Hybrid reranker | 100.00% | 0.813 | 0.754 | 0.095 |
| C3, 14 tasks | Both baselines | 80.95% | 0.549 | 0.575 | 0.149 |
| C3, 14 tasks | Hybrid reranker | 86.90% | 0.675 | 0.756 | 0.162 |

C1 rank metrics are omitted because the baseline passed the catalogs through in their original order and reference trajectories include initialization operations outside the agent's shortlist.
