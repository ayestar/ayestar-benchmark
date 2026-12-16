# How we benchmarked Ayestar

[Overview](README.md) · [Results and comparisons](REPORT.md)

## Inputs and memory

The datasets were [LongMemEval-S](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned), [LoCoMo](https://github.com/snap-research/locomo) and [BEAM](https://huggingface.co/datasets/Mohammadta/BEAM). We used [Agent Memory Benchmark at revision 9905feb4](https://github.com/hindsightai/agent-memory-benchmark/tree/9905feb48f7f0a820629ac06a88b75ecfef77b7f) and Ayestar revision `7a447912ac40262b32a16f5d078a5f1d7491ef56`. Each history had an isolated memory network. The capture assistant received dated dialogue without the benchmark questions, gold answers, evidence annotations, scoring rubrics or question types. Identifiers passed to memory were hashed.

The adapter uploaded source dialogue, replayed it in order and let GPT-6 Luna call the product's remember tool zero or more times at a neutral checkpoint after each exchange. On LoCoMo, each named utterance had its own checkpoint and available image captions were retained. BEAM followed the loader's chunk boundaries. Checkpoints approximate live assistant behavior. The product can also save notes during a reply.

The benchmark linked notes to their original turn and backdated timestamps in the benchmark database. It simulated the supervisor clock at session boundaries. The GPT-6 Luna dreamer in OpenCode 2.4.2 reconciled notes when at least five were pending or the oldest reached 30 minutes. Wiki maintenance was scheduled at 24-hour intervals after wikis existed. Time gaps did not replay each missed poll. A final reconciliation and maintenance pass preceded retrieval. LongMemEval's pinned loader drops time of day for dates with a parenthesized weekday.

## One recall per question

| Configuration | Requested hits | How evidence reached the reader |
|---|---:|---|
| LongMemEval-S standard and BEAM 1M | 40 | Raw ranked results including available source turns, without the server clock |
| LongMemEval-S native hybrid | 1,024 | Original query and up to 24 extracted keywords. Grouped dialogue and notes with a 40,960-token cap |
| LoCoMo hybrid | 1,024 | Speaker-labeled source turns, dates, notes and wiki excerpts under a 15,360-token cap |

The count is a requested result limit. The adapter selected evidence within the stated token budgets. No separate history scan or follow-up conversation lookup contributed to these answers. Infrastructure retries may have repeated retrieval, but only one context was supplied per answer. Tokens measure AMB-rendered memory blocks in cl100k_base. Provider prompt counts can differ.

## Evaluation choices

The primary reader was `gemini-3.1-pro-preview`. We used `gemini-3.1-flash-lite` as the primary judge because the older 2.5 Flash-Lite endpoint was unavailable for this run. The benchmark used AMB's dataset prompts at temperature zero, without a forced seed. Invalid judge output stopped processing. Model aliases and serving routes can change.

**LongMemEval-S.** The first 24 questions comprised four of each type and count once in the 500. We developed the hybrid experiment after inspecting the pilot and interim aggregate scores. The pilot scored 20/24 for both configurations. On the other 476, standard recall scored 430 and native hybrid scored 437. Hybrid gained 18 questions and lost 11 relative to standard. It used more context. The original standard run used 263 synchronous answers and 237 Batch answers after a quota interruption. Hybrid used Batch for all 500. The runs differed in scheduling and concurrency. Treat the timing difference as descriptive.

**LoCoMo.** The 1,540 questions cover ten conversations and the four non-adversarial categories. Ayestar was tuned on this dataset. All reader requests used Batch. An interruption after 1,388 grades was resolved by checking the provider's job list and submitting only the remaining prompts. We preserved all completed answers. The reader received the pinned loader's question dates. These differ from the dates in the frozen query metadata. Category labels in the results follow original numeric IDs 1 through 4, respectively multi-hop, temporal, open-domain and single-hop.

The GPT-4o mini check was planned after seeing some primary grades. It used the same LoCoMo grading prompt and answer key, hid system names and assigned one judgment per distinct prompt. The judge prompt permits broad topic matches. For example, on `conv-42_q92`, GPT-4o mini accepted a response saying the lighting was unknown even though the reference specified red and purple. We kept that verdict. Only the second judge accepted 80 answers, and only the primary judge accepted eight. No per-question choice between judges was made.

**BEAM 1M.** Each question contributes equally. We averaged the criterion scores (0, 0.5 or 1) within each question before averaging the 700 question scores across 35 histories. We verified 2,415 votes. For event ordering, the pinned rubric scores topic coverage. It does not compute a rank correlation. After an interruption, 483 early votes were recovered from ordered AMB log records, including eight on partially graded responses. BEAM 10M was incomplete and contributes no score.

## Failures and sensitivity

A capture block stopped new saves for the affected session while retaining its transcript and earlier notes. One such session occurred in each of LongMemEval-S and BEAM 1M. Two LongMemEval histories each retained two deferred notes after repeated reconciliation attempts. Counting both affected questions as wrong gives **455/500 (91.00%)** for native hybrid and **448/500 (89.60%)** for standard. All other histories settled. We kept the recorded answers for all affected histories. We report the completed runs that used Ayestar’s native search.

Questions in the same conversation share memory. The observed percentages describe the evaluated questions and depend on the reader, judge, memory budget and dataset. Scores do not establish a leaderboard position.

## Source matching and timing

After grading, we compared the retrieved dialogue against the original LongMemEval-S histories. We checked the saved input hashes and confirmed that the memory block appeared in each reader prompt. A match required a complete turn with the same date, position, speaker role and verbatim text. The role and text had to be unique within that history. We excluded matches in notes and wiki summaries.

Of 890 supporting sessions across 470 answerable questions, 883 had at least one matching turn (99.21%). We counted a session once per question. For the stricter test, a matching turn had to carry the dataset’s answer flag. We found 823 of 886 such turns. The age groups use the oldest supporting session’s calendar date relative to the question. They overlap and use simulated dates.

The timing records cover successful local retrieval and formatting. They exclude ingestion, earlier failed attempts, answer generation, grading and client overhead. The 95th percentile uses nearest rank. We measured context with the benchmark’s cl100k_base tokenizer. Provider billing counts may differ.

## Estimated API costs

| Run | Memory stage | Answers and primary grading | Total |
|---|---:|---:|---:|
| LongMemEval-S standard | $157.97 | $18.00 | $175.97 |
| LoCoMo | $5.65 | $31.61 | $37.26 |
| BEAM 1M | $54.74 | $37.07 | $91.82 |

The hybrid LongMemEval experiment reused the standard memory stage and added **$25.27** in retrieval embeddings, answering and judging. The pilot is included. Rounded components may differ by a cent. Estimates exclude separate judge checks, unmetered requests, hosting, discounts and work outside these runs.

Costs follow the saved usage and the rates applied at evaluation time. Per million tokens, capture used $0.10 for regular input, $0.01 for cached reads, $0.125 for writes and $0.50 for output. We used the dreamer session's OpenCode cost and $0.02 per million embedding tokens. Gemini Pro input/output used $2/$12 per million up to 200,000 input tokens and $4/$18 above, halved for Batch. Flash-Lite used $0.25/$1.50. Cached input was charged at a tenth of regular input. Output includes thinking tokens when reported.

## Comparisons and verification scope

We used the complete saved runs under the [pinned AMB outputs](https://github.com/hindsightai/agent-memory-benchmark/tree/9905feb48f7f0a820629ac06a88b75ecfef77b7f/outputs). The reference is the Hindsight RAG run for LongMemEval-S and LoCoMo and its single-query run for BEAM 1M. AMB search is the hybrid-search RAG baseline. We matched question IDs, text, answer keys and category or rubric fields, then graded the archived answers with the same evaluation prompts and replacement judge. A fresh LongMemEval-S reference regrade agreed with the inherited verdicts on all 500 questions. We have no authenticated receipt for the inherited grades. We exclude incomplete comparator sets.

The original LongMemEval-S run used standard retrieval. Native hybrid was a later development comparison. We had seen partial baseline results and aggregate error diagnostics outside the pilot. We report each configuration in full. We also explored a modified product build, multi-read agents, transcript search and alternative readers. Those experiments used different systems or budgets and are outside the native one-search comparison. No answer was selected across configurations.

Some histories restarted after interrupted ingestion. The first 63 saved standard LongMemEval-S answers preceded a runner change that let independent histories finish when a peer failed. We retained all completed answers. Later settlement handling permitted explicitly deferred notes after six attempts, no active claims and repeated release calls. The log records four LongMemEval-S and two BEAM 1M reconciliation calls with an unexpected parallel tool. The wrapper rejected those calls. Affected LongMemEval histories restarted. BEAM resumed from saved prefixes. A failed call may already have affected state. The saved logs cannot reconstruct every internal operation.

During the local audit we matched the original source documents to the final history fingerprints, replayed the saved batch prompt templates from question, date and context, compared receipts with the graded answers and checked the saved rubric hashes. The first 263 standard answers used synchronous generation. They match the saved pre-batch snapshot. They lack the separate batch input receipts. The numeric edition cannot independently repeat those text-level checks. We make no claim about training-data overlap or independent provider authentication.

## Data dictionary

Each row uses the SHA-256 of the UTF-8 AMB question ID as `id` and of the isolation ID as `history`. These hashes support matching with the source datasets. The [input digest list](results/sources.json) records source fingerprints from the audit, including files outside this numeric edition.

- `category` uses the original LoCoMo numeric mapping explained above. Other labels follow the source questions.
- `correct` is the primary binary verdict for LongMemEval-S standard or LoCoMo. `tokens` and `ms` give formatted context size and retrieval time. `reference` and `rag` give the archived answers’ new scores. Their token fields describe formatted memory.
- `hybrid`, `hybrid_ms` and `hybrid_tokens` describe the LongMemEval-S follow-up. `pilot`, `deferred` and `abstention` flag membership. Use rows with `abstention=0` for the retrospective audit. `sessions` and `matched` count supporting sessions and hits. `marked` and `found` count labeled turns and exact hits. `days` measures the oldest supporting session.
- `second` is the LoCoMo GPT-4o mini verdict. `votes` contains space-separated BEAM criterion scores. `credit` is their per-question mean.
- In [costs.csv](results/costs.csv), `documents` and `notes` describe final histories. `capture_events` and `notes_logged` include repeated work. BEAM documents are chunks. `total_usd` includes `memory_usd`. Hybrid costs appear separately under `additional_usd`.
