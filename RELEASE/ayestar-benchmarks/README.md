# Ayestar memory benchmarks

December 2026 · [Results by question type](REPORT.md) · [Method and limitations](METHOD.md) · [Offline verification](verify.py)

We evaluated Ayestar on three conversation-memory benchmarks. Gemini 3.1 Pro Preview answered each question using one set of retrieved memories. Gemini 3.1 Flash-Lite graded the answers. We report all completed native configurations below.

| Benchmark | Ayestar configuration | Questions | Score | Mean memory tokens |
|---|---|---:|---:|---:|
| LongMemEval-S | Standard, original run | 500 | 450/500 · **90.00%** | 15,079 |
| LongMemEval-S | Hybrid, follow-up | 500 | 457/500 · **91.40%** | 39,543 |
| LoCoMo | Speaker-labeled hybrid | 1,540 | 1,423/1,540 · **92.40%** | 14,617 |
| BEAM 1M | Standard | 700 | **63.81%** mean rubric credit | 35,649 |

LongMemEval-S and LoCoMo measure the fraction of answers the judge credited. BEAM awards partial credit. The two LongMemEval-S rows use the same questions and stored histories.

**LongMemEval-S.** We developed hybrid retrieval after reviewing a 24-question pilot and interim results. It earned seven more correct answers and supplied about 2.6 times as much context. It earned full credit on all 78 knowledge-update questions, including six that tested whether the model recognized a false premise or missing information.

**LoCoMo.** We tuned Ayestar on this dataset. We evaluated all ten conversations in categories 1–4 and excluded 446 adversarial questions. The [comparison](REPORT.md) explains why differences in question dates and judge behavior matter.

**BEAM 1M.** We included all ten categories and all 2,415 rubric judgments. The separate 10M experiment was incomplete and contributes no score.

## Check the numbers

Run this from the extracted directory with Python 3.12. It needs only the standard library and works offline.

```sh
python3 -B verify.py
```

The verifier checks file hashes and recomputes scores from the [LongMemEval-S](results/lme.csv), [LoCoMo](results/locomo.csv) and [BEAM](results/1m.csv) records. It checks the pilot, paired changes, source counts, timing summaries, both LoCoMo judges and BEAM criterion scores.

This edition contains numeric records. It omits dialogue, generated answers, judge explanations and executable model adapters. It supports independent arithmetic checks. Assessing individual grades or repeating inference requires additional records and access to the models and product. File hashes establish consistency with the supplied manifest. They cannot authenticate provider responses.
