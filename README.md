# Ayestar memory benchmarks

[Results by category](RELEASE/ayestar-benchmarks/REPORT.md) · [Methods and limitations](RELEASE/ayestar-benchmarks/METHOD.md) · [Reproduction guide](REPRODUCE.md) · [Evaluation code](harness/)

We tested how well an answering model could use Ayestar to answer questions about earlier conversations. Each scored answer used one retrieved context. Gemini 3.1 Pro Preview generated the answers and Gemini 3.1 Flash-Lite graded them.

| Benchmark | Retrieval | Score | Mean memory tokens |
|---|---|---:|---:|
| LongMemEval-S | Standard, original run | 450/500 · **90.00%** | 15,079 |
| LongMemEval-S | Hybrid, follow-up | 457/500 · **91.40%** | 39,543 |
| LoCoMo | Speaker-labeled hybrid | 1,423/1,540 · **92.40%** | 14,617 |
| BEAM 1M | Standard | **63.81%** mean rubric credit across 700 questions | 35,649 |

**LongMemEval-S.** We developed hybrid retrieval after inspecting a pilot and interim results. It used a larger memory budget on the same histories and gained seven answers overall. It earned credit on all 78 knowledge updates, including six tests of false premises or missing information.

**LoCoMo.** We tuned Ayestar on this dataset. All ten conversations in categories 1–4 are included. We excluded 446 adversarial questions. The archived comparisons used different question dates on all 1,540 questions, which limits what we can infer from the temporal scores.

**BEAM 1M.** The score includes all ten categories. We averaged the criterion scores within each question and then averaged across questions. The incomplete 10M run contributes no score.

## Verify the recorded results

From the repository root, run the following with Python 3.12. No downloads, model calls or credentials are needed.

```sh
python3 -B RELEASE/ayestar-benchmarks/verify.py
```

The [numeric records](RELEASE/ayestar-benchmarks/results/) include question-level grades, retrieval timings, token counts and 2,415 BEAM criterion scores. The verifier checks file hashes, coverage, the pilot, changes between configurations, source-match totals and the two LoCoMo judges. It cannot authenticate provider responses or determine whether a judge was right.

## Inspect the implementation

| Stage | Files |
|---|---|
| Replay conversations and reconcile memories | [Provider](harness/ayestar.py), [settlement](harness/settlement.py), [long histories](harness/long_history.py) |
| Retrieve evidence | [Hybrid search](harness/hybrid.py), [speaker-labeled dialogue](harness/named_dialogue.py) |
| Generate and grade answers | [Runner](harness/evaluate.py), [batch requests](harness/batch_track.py), [BEAM votes](harness/beam_votes.py) |
| Audit the results | [Source matching](harness/native_audit.py), [comparison grading](harness/regrade.py), [numeric export](harness/export_scores.py) |

The [reproduction guide](REPRODUCE.md) separates verification, harness tests and paid inference. The repository omits raw transcripts, reader prompts, generated answers, judge explanations, private logs and product binaries. Rerunning inference requires the pinned Ayestar product checkout and model access. The [numeric edition](RELEASE/ayestar-benchmarks/README.md) also works on its own.
