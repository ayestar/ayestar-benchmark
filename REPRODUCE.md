# Reproducing the benchmarks

[Overview](README.md) · [Methods](RELEASE/ayestar-benchmarks/METHOD.md) · [Results](RELEASE/ayestar-benchmarks/REPORT.md)

## 1. Verify the frozen scores offline

From the repository root with Python 3.12, run the verifier and the independent report checks.

```sh
python3 -B RELEASE/ayestar-benchmarks/verify.py
python3 -B -m unittest discover -s tests
```

These checks use the standard library. They recompute recorded results and compare the report tables to the CSVs. The [source fingerprints](RELEASE/ayestar-benchmarks/results/sources.json) identify the inputs used for the original analysis. Verifying the text behind a source match requires the original reader prompt and source dialogue. Neither is distributed here.

## 2. Prepare the evaluation harness

Use a fresh checkout on macOS or Linux with Git, Python 3.12, Bash and uv. The commands below download the pinned [Agent Memory Benchmark](https://github.com/hindsightai/agent-memory-benchmark/tree/9905feb48f7f0a820629ac06a88b75ecfef77b7f) and its dependencies. The tokenizer may download its vocabulary on first use. These tests use mock model calls.

```sh
cd harness
mkdir -p private results
git clone https://github.com/hindsightai/agent-memory-benchmark private/amb
git -C private/amb checkout --detach 9905feb48f7f0a820629ac06a88b75ecfef77b7f
python3 -B prepare_amb.py
git -C private/amb apply "$PWD/amb.patch"
git -C private/amb apply "$PWD/isolation.patch"
(cd private/amb && uv sync --python 3.12 --frozen --no-install-package torch --no-install-package lancedb && uv pip install 'psycopg[binary]==3.3.10')
py=private/amb/.venv/bin/python
"$py" -B -m unittest discover
```

[prepare_amb.py](harness/prepare_amb.py) reconstructs both patches from the pinned source, [edit instructions](harness/changes.json) and [Ayestar adapter](harness/ayestar.py). It checks the original SHA-256 digests before writing the patches. The changes register the adapter, preserve BEAM turn boundaries, reject invalid grades, defer a heavy import and protect partial saves. The isolation change lets independent histories finish if a peer fails. The original run adopted it after 63 standard answers.

The repository focuses on completed native runs. We removed the alternate-build branch from the hybrid launcher, the general background queue and unrelated historical report generation from this edition. The original provider, retrieval renderers, batch code, grading and settlement logic are included. The settlement wrapper handles deferred notes as described in the methods.

## 3. Run a new evaluation with paid services

**The following commands incur charges and write to a database.** Use a new worktree and disposable local infrastructure. Continue from the harness directory in the same shell.

- Set `AYESTAR_REPO` to a clean Ayestar product checkout at `7a447912ac40262b32a16f5d078a5f1d7491ef56`. The product is a separate dependency. Use the Go version required by that checkout and OpenCode 2.4.2.
- Supply `OPENAI_API_KEY` and `GEMINI_API_KEY` through the environment. Confirm model availability, quota and budget first.
- Use a dedicated PostgreSQL instance with pgvector on `127.0.0.1:55432`. The disposable database, role and password are each `mem`. The provider can clear benchmark state on restart. Keep this isolated from production.
- The original run used up to 16 concurrent units. The loaders cache [LongMemEval](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned), [LoCoMo](https://github.com/snap-research/locomo) and [BEAM](https://huggingface.co/datasets/Mohammadta/BEAM). Check the dataset digests in the generated run manifests against the source fingerprints before comparing results.

```sh
bash run.sh pilot lme
export AYESTAR_BIN_DIR="$(mktemp -d)"
"$py" build.py "$AYESTAR_BIN_DIR"
"$py" hybrid_run.py pilot
"$py" hybrid_run.py lme
bash run.sh locomo 1m
"$py" export_native.py
```

Keep each pilot with its full run. Never rerun the pilot after expanding that cohort. A fresh standard run switches to Batch after 24 questions. The original switched after 263 due to quota limits. The original hybrid follow-up ran in waves as histories settled. Model aliases, execution order and concurrency can affect replication.

## 4. Regrade the archived answers and export the comparison

The next two grading commands also incur charges. The secondary check uses GPT-4o mini. These additional grades are needed to rebuild the full comparison tables. Keep the two judges separate.

```sh
"$py" regrade.py lme-hindsight lme-hybrid locomo-hindsight locomo-hybrid beam-1m
"$py" secondary.py --run --prompts
"$py" native_audit.py
"$py" export_scores.py
```

New reader inputs, answers and logs stay in `harness/private/` and `harness/results/`. The numeric export goes to `harness/results/numeric/`. These outputs are ignored by Git. They cannot overwrite the frozen results. Inspect the new scores separately, since the verifier in the release checks the original run.
