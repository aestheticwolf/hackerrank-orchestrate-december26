# HackerRank Orchestrate: Are the Campaigns Working?

This repository contains a Python campaign decision agent for the December 2026 HackerRank Orchestrate challenge. For each scored request, the agent combines the client objective, eligible campaign placements, historical evidence available by the request cutoff, budget, and secondary-metric limits. It favors evidence-backed decisions and fails closed when a hard requirement cannot be verified.

> **Current submission status (2026-12-13): incomplete.** The preserved source run has 482 publishable rows. A fresh recovery and its one permitted failed-case retry produced 4 publishable rows; 14 cases remain unpublishable. No merge was performed. The root `output.csv` is the pre-existing baseline artifact and was not regenerated. Do not upload it or describe this checkout as a complete 500-case submission.

## Architecture

The sequential execution path is:

1. `EvidenceStore` reads the canonical request CSV and opens the supplied SQLite databases read-only.
2. Case-pinned evidence tools retrieve scopes, campaign brief and ads, applicable ad limits, delivery, outcome and secondary reports, A/B comparisons, and video-segment metrics.
3. `CampaignAgent` sends the case evidence to Ollama using a structured Pydantic proposal schema. It keeps source evidence separate from trusted instructions and makes at most one bounded validation-feedback correction.
4. Deterministic code calculates metrics, budget conservation, status mapping, spending authorization, hard constraints, and citation checks. `DecisionValidator` independently validates each resulting decision.
5. `BatchRunner` processes one canonical request at a time, records per-case provider usage and traces, checkpoints completed work, and publishes only a complete independently validated CSV through atomic replacement.
6. `RecoveryRunner` validates an incomplete source run, prepares only its unpublishable canonical cases in a separate state/trace directory, and merges only after the recovered set and the complete 500-row candidate pass validation.

The baseline `code/main.py` remains separate from the Ollama campaign agent. Use the batch module below for model-backed execution.

Completed A/B comparisons are retrieved with their source delivery and report records. The decision layer uses only comparisons available by the request cutoff and keeps observed comparison results distinct from unsettled outcome and secondary reports. It does not infer future performance from an incomplete test.

## Technology and prerequisites

- Windows PowerShell, Python 3.11, and Git.
- Ollama with the local `qwen3.5:4b` model. The tested installation was Ollama 0.40.22 and Python SDK 0.6.5.
- The supplied `dataset/` directory, including the 500-row `marketing_requests.csv`, 37 sample requests, campaign briefs, media, and eight SQLite databases.
- NVIDIA GPU is optional; inference can also run on CPU, with lower throughput.

The dataset and SQLite files are inputs. The evidence store opens databases read-only; do not edit the supplied files.

## Windows setup

From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r code\requirements.txt
Copy-Item .env.example .env
```

Install Ollama from its official Windows installer, then install the model and check the local service:

```powershell
ollama pull qwen3.5:4b
ollama list
Invoke-RestMethod http://127.0.0.1:11434/api/tags
```

Edit the ignored local `.env` only if overrides are needed. Never include `.env` or credentials in an archive. The checked-in `.env.example` records the tested local settings:

```text
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen3.5:4b
OLLAMA_TIMEOUT_SECONDS=120
OLLAMA_MAX_RETRIES=2
OLLAMA_RETRY_DELAY_SECONDS=0.5
OLLAMA_TEMPERATURE=0.2
OLLAMA_NUM_CTX=12288
OLLAMA_NUM_PREDICT=2048
OLLAMA_THINK=false
OLLAMA_MAX_TOOL_ROUNDS=4
```

The provider validates environment settings and preserves unavailable usage values as null. Local inference cost is null; it is not estimated as a cloud charge.

## Tests and preflight

Mocked tests make no network calls:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
git diff --check
```

Run canonical preflight without inference:

```powershell
.\.venv\Scripts\python.exe -m code.agent.batch_runner --preflight
```

Preflight verifies the canonical request inventory and output-contract header. It does not call Ollama or write `output.csv`.

## Batch execution

Use fresh state and trace directories for a new run. The runner requires exactly 500 unique scored request IDs in canonical order; it does not read `sample_marketing_requests.csv` as scored input.

```powershell
.\.venv\Scripts\python.exe -m code.agent.batch_runner --run `
  --output output.csv `
  --trace-dir agent_traces\full-run-traces `
  --state-dir agent_traces\full-run-state
```

Resume the same compatible run after interruption:

```powershell
.\.venv\Scripts\python.exe -m code.agent.batch_runner --resume `
  --output output.csv `
  --trace-dir agent_traces\full-run-traces `
  --state-dir agent_traces\full-run-state
```

Retry failed or unpublishable cases only when explicitly intended:

```powershell
.\.venv\Scripts\python.exe -m code.agent.batch_runner --resume --retry-failed `
  --output output.csv `
  --trace-dir agent_traces\full-run-traces `
  --state-dir agent_traces\full-run-state
```

The runner uses OS-level exclusive locks for shared state and output destinations. It does not convert inference failures, truncated output, or invalid decisions into successful abstentions. A failed run remains incomplete and does not publish a final CSV.

## Targeted recovery and merge

Recovery uses a separate directory and never rewrites the source checkpoint, source traces, or original 482 rows. Set the environment to the compatible source configuration before running; only `num_predict` may be increased during recovery.

```powershell
$env:OLLAMA_BASE_URL = 'http://127.0.0.1:11434'
$env:OLLAMA_NUM_CTX = '12288'
$env:OLLAMA_NUM_PREDICT = '2048'
$recovery = 'agent_traces\recovery-20261213'

.\.venv\Scripts\python.exe -m code.agent.recovery_runner --prepare `
  --source-state-dir agent_traces\final-gpu-state-20261213 `
  --source-trace-dir agent_traces\final-gpu-traces-20261213 `
  --recovery-dir $recovery --num-predict 2048

.\.venv\Scripts\python.exe -m code.agent.recovery_runner --run `
  --source-state-dir agent_traces\final-gpu-state-20261213 `
  --source-trace-dir agent_traces\final-gpu-traces-20261213 `
  --recovery-dir $recovery --num-predict 2048
```

If that recovery is incomplete, the supported bounded retry is:

```powershell
.\.venv\Scripts\python.exe -m code.agent.recovery_runner --resume --retry-failed `
  --source-state-dir agent_traces\final-gpu-state-20261213 `
  --source-trace-dir agent_traces\final-gpu-traces-20261213 `
  --recovery-dir $recovery --num-predict 2048
```

Merge only when every targeted case is publishable. The merge runner checks source and recovery fingerprints, trace checksums, row checksums, canonical 500-case coverage and order, JSON cells, budget conservation, evidence references, and independent decision validation. It validates a candidate before atomically replacing the requested output:

```powershell
.\.venv\Scripts\python.exe -m code.agent.recovery_runner --merge `
  --source-state-dir agent_traces\final-gpu-state-20261213 `
  --source-trace-dir agent_traces\final-gpu-traces-20261213 `
  --recovery-dir $recovery --output output.csv --num-predict 2048
```

Do not invoke merge when any case remains unpublishable. For a completed normal batch, independently re-read its published CSV with its matching state and trace directories:

```powershell
.\.venv\Scripts\python.exe -m code.agent.batch_runner --validate-output `
  --output output.csv `
  --trace-dir agent_traces\full-run-traces `
  --state-dir agent_traces\full-run-state
```

## Output contract

The exact header is:

```text
case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale
```

There is one row for each of the 500 scored request IDs in canonical input order. Each of the five `*_json` columns is a valid JSON array (use `[]` when empty). Allocations identify the campaign ad, eligible scope, and USD amount. Decision metrics carry primary/secondary values and honest statuses; unknown or pending evidence is never made confirmed. Evidence references use canonical source record IDs. Unallocated budget must equal request budget minus allocations. See [dataset/output_json.md](dataset/output_json.md) for the field guide and [problem_statement.md](problem_statement.md) for the challenge contract.

## Run artifacts and limitations

- Per-run checkpoint, metadata, row spool, publication state, and checksums: the selected `--state-dir`.
- Per-attempt JSON traces: the selected `--trace-dir`.
- Recovery manifest, isolated state, traces, and recovered rows: the selected recovery directory.
- Development transcript: append-only root `log.txt`; it and generated submission archives are excluded from Git.
- Structural evaluator: `code/evaluation/main.py` writes reports under `code/evaluation/`. It checks structure only and does not establish semantic correctness.

The agent does not visually inspect media. Unsupported hard constraints fail closed. Natural-language rationales are checked for source citations but not proven semantically by code. Model generation is nondeterministic, and an evidence-supported positive allocation may be unavailable even when a request asks for funding. Current recovery status is incomplete as stated at the top of this README; the preserved baseline `output.csv` is not the merged result.

## Submission

Read [SUBMISSION.md](SUBMISSION.md) for the required `code.zip`, `output.csv`, and `chat_transcript.zip` formats and [agent_trace_instructions.md](agent_trace_instructions.md) for exporting coding sessions. Do not upload the current baseline output as a completed submission.
