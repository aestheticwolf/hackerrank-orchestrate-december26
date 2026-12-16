# Campaign decision agent

This folder contains the Python implementation for the HackerRank Orchestrate December 2026 campaign-planning challenge. It combines each canonical request with campaign placement, delivery, outcome, secondary-metric, constraint, and comparison evidence, then produces an independently validated decision. When evidence or spending authorization is insufficient, the system keeps the money unallocated or marks the case blocked.

> **Current run status (2026-12-13): incomplete.** The preserved source run has 482 publishable rows. An isolated recovery made 4 of its 18 targeted cases publishable; 14 remain unpublishable (13 blocked and one failed, `case_153`). No merge was performed. Root `output.csv` is an older baseline, not the final agent output. Do not submit it as a complete 500-case prediction file.

## Challenge objective

Across 30 client campaigns, the agent handles 500 scored marketing requests and recommends campaign ads and eligible placements that meet each client's objective while respecting the request budget, required markets, secondary-metric limits, evidence cutoff, and documented spend restrictions. The supported objectives include cost per outcome, net value, and maximum confirmed outcomes. The output contract requires one row per canonical scored case; sample requests are examples and are not part of the scored batch.

The system does not force an allocation just to use the budget. An amount ceiling, historical spend, contribution estimate, model rationale, or performance metric alone does not authorize arbitrary future spend. If a fixed amount basis or required evidence is unavailable, positive funding is rejected or the decision abstains with the budget unallocated.

## Architecture and execution flow

The main components are:

- `code/evidence/store.py` (`EvidenceStore`) loads canonical requests and reads the supplied SQLite databases in read-only mode.
- `code/evidence/tools.py` registers case-pinned tools for briefs, ads, scopes, limits, delivery, outcome, secondary, A/B comparison, and video-segment evidence.
- `code/agent/campaign_agent.py` (`CampaignAgent.run`) builds one case's evidence context, asks the provider for a structured `CampaignProposal`, handles one bounded validation-feedback repair, and validates the resulting `CampaignDecision`.
- `code/provider/ollama_provider.py` (`OllamaProvider`, `OllamaConfig`) calls the local Ollama server with structured output, bounded retries, configured context and output-token limits, and per-request usage tracking.
- `code/agent/metrics.py`, `amount_basis.py`, `funding_policy.py`, `hard_constraints.py`, and `status_mapping.py` calculate or resolve decision fields deterministically.
- `code/agent/decision_validator.py` independently rechecks the final decision against canonical request and evidence context. `code/agent/batch_runner.py` applies this validation before a row can be checkpointed or published.
- `code/agent/recovery_runner.py` prepares a separate targeted recovery from an incomplete run and merges only after the source and recovery rows jointly pass the full 500-case validation.

The batch is sequential: it reads only `dataset/marketing_requests.csv`, validates 500 unique canonical case IDs and the output template header, then processes one request at a time. It checkpoints results, saves per-attempt traces, and uses OS-level locks. A failed provider response or invalid proposal remains failed or blocked; it is never silently changed into a successful abstention. Publication is atomic and occurs only after a complete candidate passes independent validation.

## Technology stack

- Python 3.11
- Ollama local server and Python SDK (`ollama`)
- Qwen 3.5 4B model (`qwen3.5:4b`)
- Pydantic schemas for proposals, decisions, and evidence
- SQLite in read-only query mode, CSV input/output, JSON traces and checkpoints
- pytest for automated tests

Pinned Python packages are listed in `requirements.txt`.

## Dataset and database layout

The scored input is `dataset/marketing_requests.csv`. Other relevant inputs are `dataset/sample_marketing_requests.csv` and its worked examples (reference only), brand-named briefs under `dataset/campaign_briefs/`, and media under `dataset/media/`. The evidence layer resolves the canonical campaign brief using campaign-owned catalog ads; for example, it handles the `Barnes & Noble` brand filename mapping. The batch runner excludes sample requests.

The supplied eight SQLite databases each contain one principal table:

| Database and table | Evidence |
| --- | --- |
| `ads.sqlite` / `ads` | Campaign and peer ad IDs, copy, CTA, brand, and media path. |
| `case_scopes.sqlite` / `case_scopes` | Case-specific markets, audience, channel, platform, eligibility, and scope spending caps. |
| `delivery_report.sqlite` / `delivery_report` | Historical delivery dates, impressions, clicks, interactions, video starts, spend, ad, and scope. |
| `outcome_reports.sqlite` / `outcome_reports` | Funnel and qualifying-event counts, reporting dates, settlement dates, and measurement definitions. |
| `secondary_reports.sqlite` / `secondary_reports` | Secondary metric numerator, denominator, observation window, reporting date, and settlement date. |
| `ad_limits.sqlite` / `ad_limits` | Ad/scope-specific spend caps, capacity fields, effective and reporting dates, and reasons. |
| `ab_tests.sqlite` / `ab_tests` | Comparison, arm, and delivery membership plus test metadata. |
| `video_segment_metrics.sqlite` / `video_segment_metrics` | Video segment playbacks and CTA interaction metrics. |

Detailed columns, keys, relationships, and cutoff cautions are in [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md). Database connections use read-only SQLite URIs and `PRAGMA query_only=ON`; the supplied data is not changed.

## Prerequisites and Windows setup

Install Python 3.11, Git, and Ollama for Windows. From PowerShell at the repository root, create and activate a virtual environment and install the pinned dependencies:

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r code\requirements.txt
```

Install Ollama using the official Windows installer, then pull and verify the model:

```powershell
ollama pull qwen3.5:4b
ollama list
Invoke-RestMethod http://127.0.0.1:11434/api/tags
```

Copy the safe example configuration to a local `.env` file:

```powershell
Copy-Item .env.example .env
```

The `.env` file is ignored by Git and must not be included in an archive. The checked-in `.env.example` currently specifies:

| Variable | Example/default | Purpose |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama endpoint. |
| `OLLAMA_MODEL` | `qwen3.5:4b` | Model name. |
| `OLLAMA_TIMEOUT_SECONDS` | `120` | Request timeout. |
| `OLLAMA_MAX_RETRIES` | `2` | Bounded provider retries. |
| `OLLAMA_RETRY_DELAY_SECONDS` | `0.5` | Delay between retries. |
| `OLLAMA_TEMPERATURE` | `0.2` | Generation temperature. |
| `OLLAMA_THINK` | `false` | Disables thinking output by default. |
| `OLLAMA_NUM_CTX` | `12288` | Optional model context size. |
| `OLLAMA_NUM_PREDICT` | `2048` | Maximum generated tokens. |
| `OLLAMA_MAX_TOOL_ROUNDS` | `4` | Maximum tool-call rounds. |

`OllamaConfig` validates these values. Local inference cost and unavailable usage measurements remain null rather than being estimated.

## Running one case

From the repository root, run the single-case CLI. It prints a JSON result and writes a trace under the specified directory; it does not write root `output.csv`:

```powershell
\.venv\Scripts\python.exe -m code.agent.runner --case-id case_37 --trace-dir agent_traces\single-case
```

The runner returns exit code 0 for validated or abstained results, 2 for a blocked result, and 1 for a failure.

## Running and resuming the 500-case batch

Start a fresh run using unused state and trace directories:

```powershell
\.venv\Scripts\python.exe -m code.agent.batch_runner --run `
  --output output.csv `
  --trace-dir agent_traces\full-run-traces `
  --state-dir agent_traces\full-run-state
```

Resume an interrupted run with the same dataset, model configuration, Git revision, output path, and directories:

```powershell
\.venv\Scripts\python.exe -m code.agent.batch_runner --resume `
  --output output.csv `
  --trace-dir agent_traces\full-run-traces `
  --state-dir agent_traces\full-run-state
```

An explicit retry of failed or unpublishable cases requires `--resume`:

```powershell
\.venv\Scripts\python.exe -m code.agent.batch_runner --resume --retry-failed `
  --output output.csv `
  --trace-dir agent_traces\full-run-traces `
  --state-dir agent_traces\full-run-state
```

Before a new run, `--preflight` checks the canonical 500 requests, uniqueness, order, and output-template header without inference or output writes:

```powershell
\.venv\Scripts\python.exe -m code.agent.batch_runner --preflight
```

After a completed run, independently validate its published CSV against its matching state and trace directories:

```powershell
\.venv\Scripts\python.exe -m code.agent.batch_runner --validate-output `
  --output output.csv `
  --trace-dir agent_traces\full-run-traces `
  --state-dir agent_traces\full-run-state
```

Run `--help` on the module for the current supported arguments. Do not reuse a state directory for an incompatible dataset, configuration, model, or Git revision.

## Targeted recovery workflow

`RecoveryRunner` preserves its source run and operates in a separate recovery directory. It targets the unpublishable cases identified by the source checkpoint. Recovery may raise only `OLLAMA_NUM_PREDICT` relative to the source model configuration; use the same source state and trace paths for all steps.

Example PowerShell sequence (set `$recovery` to a fresh directory):

```powershell
$env:OLLAMA_BASE_URL = 'http://127.0.0.1:11434'
$env:OLLAMA_NUM_CTX = '12288'
$env:OLLAMA_NUM_PREDICT = '2048'
$recovery = 'agent_traces\recovery-20261213'

\.venv\Scripts\python.exe -m code.agent.recovery_runner --prepare `
  --source-state-dir agent_traces\final-gpu-state-20261213 `
  --source-trace-dir agent_traces\final-gpu-traces-20261213 `
  --recovery-dir $recovery --num-predict 2048

\.venv\Scripts\python.exe -m code.agent.recovery_runner --run `
  --source-state-dir agent_traces\final-gpu-state-20261213 `
  --source-trace-dir agent_traces\final-gpu-traces-20261213 `
  --recovery-dir $recovery --num-predict 2048
```

If the first recovery has unpublishable cases, explicitly retry them with:

```powershell
\.venv\Scripts\python.exe -m code.agent.recovery_runner --resume --retry-failed `
  --source-state-dir agent_traces\final-gpu-state-20261213 `
  --source-trace-dir agent_traces\final-gpu-traces-20261213 `
  --recovery-dir $recovery --num-predict 2048
```

Merge only after every targeted case is publishable. The merge verifies source/recovery fingerprints, preserved source row checksums, trace/checkpoint integrity, canonical case coverage and order, row and JSON validity, budget conservation, evidence references, and independent decisions before atomic replacement:

```powershell
\.venv\Scripts\python.exe -m code.agent.recovery_runner --merge `
  --source-state-dir agent_traces\final-gpu-state-20261213 `
  --source-trace-dir agent_traces\final-gpu-traces-20261213 `
  --recovery-dir $recovery --output output.csv --num-predict 2048
```

Do not run merge when any required case remains blocked, failed, or otherwise unpublishable.

Each `--resume --retry-failed` invocation is an explicit retry pass; the CLI does not impose a limit on how many separate retry commands an operator may invoke. Keep recovery attempts bounded and inspect each run before deciding whether to retry again.

## Evidence retrieval and tool architecture

The `EvidenceStore` in `code/evidence/store.py` loads only canonical requests and derives the case, campaign, budget, and cutoff from the selected `case_id`. `code/evidence/tools.py` exposes an allowlisted set of retrieval tools. Retrieved records retain their provenance record IDs and dates. Scope and delivery rows remain case-specific; campaign and peer ads are separated; brief and media paths are constrained to their permitted directories.

`CampaignAgent` constructs a compact evidence context and makes its structured proposal request through `OllamaProvider`. If a proposal fails independent validation for a recoverable issue, it may issue one correction request with the complete evidence and specific validation feedback. This repair is bounded; it cannot bypass the validator or manufacture citations. Trace files record proposals, tool activity, decisions, validation outcomes, and usage metadata; model thinking text is not used as structured decision content.

## Structured proposals and decision validation

The model returns a Pydantic-validated `CampaignProposal`. Python, not the model, calculates canonical decision metrics and maps internal statuses into the output contract. `validate_decision()` checks the final decision independently before the batch runner accepts it.

Important safeguards include:

- **Required markets:** every clearly required market must be represented by eligible funded placements and the explicit market-coverage structure; missing coverage is rejected.
- **Campaign/ad/scope eligibility:** allocations must use campaign-owned ads and exact eligible case scopes. Peer ads and unrelated scopes cannot be funded.
- **Budget and allocation restrictions:** amounts must be finite and nonnegative, fit the remaining request budget, and satisfy applicable scope/ad caps and parsed placement constraints. Duplicate or prohibited allocations fail validation.
- **Spending authorization:** fixed signed quotes or request-specified reservations are matched to their documented case/ad/scope/amount semantics and applicable dates. A cap or additional-spend authorization sets a ceiling; it is not permission to spend an arbitrary amount below it. Test costs apply to test proposals only.
- **Evidence citations:** evidence references must match retrieved canonical source record IDs. Rationale claims about material evidence must cite the relevant source; IDs from another case, invented IDs, and table/category names are not substitutes.
- **Outcome status:** measurement availability and settlement status are separate. A measured or reported outcome with unknown or pending settlement is not confirmed and cannot satisfy a confirmed-outcome prerequisite.
- **Secondary metric:** the requested metric, operator, denominator, and observation window are checked independently. Unknown secondary evidence cannot be represented as compliant or confirmed.
- **Unsupported terms:** ambiguous or unsupported hard constraints and spending bases fail closed. Unverified amounts remain unallocated rather than being filled by model judgment.

See `code/agent/VALIDATION_LIMITATIONS.md` for documented limits of natural-language constraint parsing.

## Output CSV schema

The required header and order are:

```text
case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale
```

There is exactly one row per scored canonical `case_id` in input order. The five JSON columns must each contain a valid JSON array:

| Column | Meaning |
| --- | --- |
| `case_id` | Canonical scored request ID. |
| `allocations_json` | Zero or more ad/scope allocation objects and USD amounts. |
| `unallocated_budget_usd` | Request budget remaining after allocations. |
| `decision_metrics_json` | Deterministically calculated primary and secondary metric records with honest status. |
| `creative_recommendations_json` | Evidence-grounded creative suggestions, when supported. |
| `comparisons_json` | Completed comparison findings or explicitly proposed future tests. |
| `evidence_refs_json` | Source record IDs and short descriptions supporting decision claims. |
| `rationale` | Concise reason for the allocation or abstention, consistent with cited evidence. |

An empty array is written as `[]`; unavailable metric values remain null in their JSON objects, not fabricated as zero. Budget conservation and the official header are checked before publication. See `dataset/output_json.md` for object details.

## Independent evaluator

Run `code/evaluation/main.py` from the repository root only against the intended full output:

```powershell
\.venv\Scripts\python.exe code\evaluation\main.py
```

This evaluator checks CSV structure, canonical IDs, JSON array syntax, and nonnegative unallocated budget. It is **structural only**; it does not establish evidence quality, financial correctness, or semantic decision quality. It overwrites `code/evaluation/evaluation.md`, so do not run it on a baseline or incomplete output if those reports must be preserved. The batch runner's independent validator is the decision and publication gate.

## Automated tests

The pytest suite uses mocked model/provider responses and does not require live Ollama calls:

```powershell
\.venv\Scripts\python.exe -m pip check
\.venv\Scripts\python.exe -m pytest -q
git diff --check
```

## Checkpoints, logs, and traces

- Batch state is in the caller-selected `--state-dir`, including run metadata, checkpoint records, publication state, and row spool (`rows.csv`).
- Per-attempt model and agent traces are in the selected `--trace-dir`, normally beneath `agent_traces/`.
- Recovery manifests and isolated checkpoint/trace/spool data live beneath the selected `--recovery-dir`.
- `log.txt` is the root append-only development transcript. Do not rewrite it or add it to Git.
- Packaged coding-agent sessions are under `agent-trace/` and archived as `agent-trace.zip`; `chat_transcript.zip` contains root entries `log.txt` and `agent-trace.zip`.
- `code.zip` contains the code directory contents, dependency declaration, reports and relevant scored traces, excluding virtual environments, caches, datasets, and secrets.

## Known limitations and current submission status

- The current preserved source run has 482 publishable rows. The isolated recovery yielded 4 of 18 publishable rows; 14 remain unpublishable (13 blocked and one failed, `case_153`). No verified merge of these sets exists.
- The root `output.csv` is an older baseline; it is not the model-based 500-case result. **The prediction CSV is not ready for submission.** Do not upload it as a complete answer.
- The evaluation report files currently present in `code/evaluation/` are existing artifacts, not a fresh semantic evaluation of a complete 500-case run. They were preserved and were not regenerated for this incomplete output.
- The agent does not perform a general visual review of all supplied images/videos. Visual claims unsupported by available evidence are rejected.
- Natural-language hard constraints are recognized only for supported patterns. Unrecognized constraints fail closed; this is not general natural-language understanding.
- Unknown or unsettled reports remain unknown even when a measurement is present. Missing settlement dates are not confirmation.
- Ollama generation is nondeterministic. Local cost is unavailable rather than estimated, and recovery must preserve the original run's provenance.
- `code/evaluation/main.py` is structural only. It cannot replace independent evidence and decision validation.
