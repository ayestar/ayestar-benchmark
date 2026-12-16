# Results and comparisons

[Overview](README.md) · [Methods and data dictionary](METHOD.md)

We rescored archived answers with the same primary judge used for Ayestar. **Reference** identifies the archived memory-system run, and **AMB search** identifies the archived dense and sparse retrieval baseline. The [source paths and hashes](results/sources.json) identify the exact inputs. The runs differed in generation dates, memory processing, retrieval budgets and serving conditions. The tables describe recorded outcomes under a shared judge.

## LongMemEval-S

| Question type | Questions | Standard | Hybrid | Reference | AMB search |
|---|---:|---:|---:|---:|---:|
| Knowledge updates | 78 | 97.44% | 100.00% | 100.00% | 91.03% |
| Temporal reasoning | 133 | 90.23% | 92.48% | 96.24% | 48.87% |
| User facts | 70 | 97.14% | 97.14% | 98.57% | 95.71% |
| Assistant statements | 56 | 85.71% | 91.07% | 100.00% | 100.00% |
| Multiple sessions | 133 | 85.71% | 85.71% | 92.48% | 87.97% |
| Preferences | 30 | 80.00% | 76.67% | 86.67% | 63.33% |
| **All** | **500** | **90.00%** | **91.40%** | **96.00%** | **79.00%** |

Hybrid gained 18 answers and lost 11. Both configurations scored 20/24 on the development pilot. On the remaining 476, standard scored 430 and hybrid scored 437. We had seen interim aggregate results outside the pilot, so this split measures sensitivity to the pilot. Two histories finished with deferred notes. Counting both answers as wrong reduces standard to 89.60% and hybrid to 91.00%.

### What the hybrid search returned

The 470 answerable questions account for 430 correct answers. The other 30 tested abstention or false premises, with 27 credited. We examined the retrieved text after grading.

| Evidence check | Matches | Coverage |
|---|---:|---:|
| Supporting sessions with a matching turn, counted per question | 883/890 | 99.21% |
| Answerable questions with a match from every supporting session | 463/470 | 98.51% |
| Answerable questions with at least one answer-marked turn | 457/470 | 97.23% |
| Individual answer-marked turns found | 823/886 | 92.89% |

On 34 of 40 missed answerable questions the model saw at least one marked turn. That turn may have supplied only part of the evidence. These checks cannot assign an error to retrieval or to the answering model.

| Age of oldest supporting session | Correct | Accuracy |
|---|---:|---:|
| Any age | 430/470 | 91.49% |
| At least 7 days | 235/253 | 92.89% |
| At least 30 days | 79/83 | 95.18% |
| At least 90 days | 39/40 | 97.50% |
| At least 180 days | 11/12 | 91.67% |

The groups overlap and use simulated dates. A question may also draw on recent sessions. The oldest groups contain few questions.

## LoCoMo

| Question type | Questions | Ayestar | Reference | AMB search |
|---|---:|---:|---:|---:|
| Single-hop | 841 | 96.08% | 95.24% | 93.58% |
| Temporal | 321 | 90.65% | 91.90% | 38.32% |
| Multi-hop | 282 | 89.36% | 89.36% | 89.01% |
| Open-domain | 96 | 75.00% | 73.96% | 82.29% |
| **All** | **1,540** | **92.40%** | **92.14%** | **80.52%** |

Ayestar earned four more credits than the reference, leading on five conversations and trailing on five. The two archived runs have different question timestamps from Ayestar on all 1,540 questions. The temporal comparison is particularly sensitive to that difference. We cannot isolate the effect of memory quality from these runs. Ayestar was tuned on LoCoMo.

Mean formatted memory was 14,617 tokens for Ayestar, 36,235 for the reference and 22,156 for AMB search. The 59.7% reduction relative to the reference applies to these rendered blocks. Actual provider inputs may use a different representation.

**Judge sensitivity.** A later GPT-4o mini check gave the same answers 1,495 credits (97.08%). Both judges credited 1,415 answers. Only the primary judge credited eight and only the second credited 80. We kept all verdicts. On `conv-42_q4`, the primary judge credited an answer that omitted the live pets specified in the key. On `conv-42_q92`, the second judge accepted an answer reporting unknown lighting even though the key specified colors. These examples illustrate why the percentages describe automated grading.

## BEAM 1M

Each category contains 70 questions. Each question has equal weight regardless of its number of criteria. The reference used dataset-specific retention instructions. Ayestar used the same capture instructions across datasets.

| Category | Ayestar | Reference |
|---|---:|---:|
| Abstention | 65.71% | 90.71% |
| Contradiction resolution | 40.54% | 59.46% |
| Event ordering | 57.43% | 94.07% |
| Information extraction | 73.18% | 69.53% |
| Instruction following | 82.38% | 94.05% |
| Knowledge updates | 72.86% | 70.00% |
| Multi-session reasoning | 58.55% | 51.86% |
| Preference following | 85.60% | 96.73% |
| Summarization | 49.74% | 82.35% |
| Temporal reasoning | 52.14% | 68.81% |
| **All** | **63.81%** | **77.76%** |

## Retrieval time and estimated API cost

| Run | Median | 95th percentile | Under one second | Estimated cost |
|---|---:|---:|---:|---:|
| LongMemEval-S standard | 3,158 ms | 15,003 ms | 7/500 | $175.97 |
| LongMemEval-S hybrid | 549 ms | 754 ms | 494/500 | $25.27 additional |
| LoCoMo | 368 ms | 453 ms | 1,527/1,540 | $37.26 |
| BEAM 1M | 680 ms | 2,282 ms | 659/700 | $91.82 |

Local retrieval excludes answer generation. Concurrency, scheduling and context size differed. The LongMemEval-S runs shared memory processing and together cost an estimated $201.24. The $157.97 memory portion includes logged retries and standard retrieval embeddings. There were **23,867 sessions** in the completed histories, giving **$6.62 per 1,000 sessions** for this workload. The ledger counts 26,022 capture events including 2,155 repeats. Final histories retained 112,495 notes out of 122,504 logged note writes. See [cost data](results/costs.csv).
