# Campaign decision agent

This directory contains the Ollama provider, case-pinned evidence retrieval, deterministic campaign decision rules, independent validator, sequential batch runner, and targeted recovery runner for the HackerRank Orchestrate December 2026 task. The root [README](../README.md) contains the full project, setup, execution, output, and submission guide.

## Runtime

Tested with Python 3.11, Ollama 0.40.22, model `qwen3.5:4b`, and the SDK versions pinned in `requirements.txt`. On Windows, from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r code\requirements.txt
Copy-Item .env.example .env
ollama pull qwen3.5:4b
```

The tested model configuration is `OLLAMA_BASE_URL=http://127.0.0.1:11434`, `OLLAMA_MODEL=qwen3.5:4b`, `OLLAMA_NUM_CTX=12288`, `OLLAMA_NUM_PREDICT=2048`, `OLLAMA_TEMPERATURE=0.2`, `OLLAMA_THINK=false`, `OLLAMA_TIMEOUT_SECONDS=120`, `OLLAMA_MAX_RETRIES=2`, and `OLLAMA_MAX_TOOL_ROUNDS=4`. See `.env.example`; never package a local `.env`.

## Validation and execution

Mock-only suite and canonical preflight:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
git diff --check
.\.venv\Scripts\python.exe -m code.agent.batch_runner --preflight
```

Run all 500 canonical requests with fresh state and trace paths:

```powershell
.\.venv\Scripts\python.exe -m code.agent.batch_runner --run --output output.csv --trace-dir agent_traces\full-run-traces --state-dir agent_traces\full-run-state
```

Resume that run using the same configuration and paths:

```powershell
.\.venv\Scripts\python.exe -m code.agent.batch_runner --resume --output output.csv --trace-dir agent_traces\full-run-traces --state-dir agent_traces\full-run-state
```

An explicit failed-case retry is:

```powershell
.\.venv\Scripts\python.exe -m code.agent.batch_runner --resume --retry-failed --output output.csv --trace-dir agent_traces\full-run-traces --state-dir agent_traces\full-run-state
```

To recover an incomplete source run, first inspect `python -m code.agent.recovery_runner --help`, then use `--prepare`, `--run`, and at most one `--resume --retry-failed` with the same source state/trace paths and a fresh recovery directory. Recovery accepts only a `num_predict` increase relative to the source configuration. Use `--merge` only when every missing case is publishable; merge independently validates all 500 rows and publishes atomically. Full PowerShell examples and the current recovery status are in the root README.

For a completed normal batch, `python -m code.agent.batch_runner --validate-output` independently checks the output against its matching state and trace directories. Do not run the structural evaluator over a stale or partial CSV and describe its warnings as semantic verdicts. `code/evaluation/main.py` is structural only and overwrites evaluation report files.

## Output and evidence rules

The output header is `case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale`. Each of the five JSON columns is an array. The validator checks canonical cases, eligible ad/scope pairs, source citations, allocation authorization, request hard constraints, primary and secondary metric status, and budget conservation. Unknown/pending outcomes are not confirmed. Provider failures, truncated responses, and invalid proposals remain failed or blocked; they are never converted into fabricated abstentions. The evidence layer is read-only.

Traces and checkpoints live under caller-selected `agent_traces/` paths and are ignored by Git. The root append-only `log.txt` records development activity and is excluded from version control as instructed by `AGENTS.md`.

## Current run limitation

The preserved original source run has 482 publishable rows. The final isolated recovery attempt made one bounded failed-case retry and produced 4 publishable rows; 14 cases remain unpublishable. No merge was performed, and the root `output.csv` remains the older baseline artifact. This checkout does not currently contain a complete final 500-case output.
