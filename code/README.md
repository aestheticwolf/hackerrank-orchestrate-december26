# Campaign decision agent

## Status

This code currently implements read-only evidence retrieval and a conservative output pipeline. It does **not** implement live LLM reasoning, and it intentionally abstains instead of presenting fixed rules as an AI decision. Consequently the generated 500-row file is not a complete challenge-quality solution.

## Data model

`marketing_requests.csv` supplies one request per `case_id`, including `campaign_id`, `as_of`, budget, objective, and secondary limit. Campaign briefs use brand-based filenames and are resolved through the campaign's client ad catalog records; see [DATA_DICTIONARY.md](DATA_DICTIONARY.md). Scope records are keyed by `case_id`; deliveries attach to scopes and ads; catalog metadata attaches by `ad_id`. Outcome and secondary reports attach to each `delivery_id`; report availability (`reported_on`) and measurement settlement (`settles_on`) are separate. A/B arms attach to deliveries. SQLite tables declare primary keys but no foreign keys, so joins are explicit.

## Ollama provider

`code/provider/ollama_provider.py` supplies reusable Ollama chat, Pydantic-validated structured JSON, health checks, a strict allowlist tool dispatcher, retries, and usage tracking. `code/evidence/` registers read-only campaign retrieval handlers with that dispatcher; neither package makes campaign optimization decisions.

### Setup and configuration

Python 3.11 and the existing `.venv` packages are used: `ollama==0.6.5`, `python-dotenv==1.2.4`, `pydantic==2.14.4`, and `pytest==9.2.0`. No packages need to be installed for the current environment. Copy `.env.example` to `.env` if you want local overrides; `.env` is ignored by Git.

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API endpoint |
| `OLLAMA_MODEL` | `qwen3.5:4b` | Installed model tag |
| `OLLAMA_TIMEOUT_SECONDS` | `120` | HTTP timeout |
| `OLLAMA_MAX_RETRIES` | `2` | Retry count for temporary connection/timeout and server errors |
| `OLLAMA_RETRY_DELAY_SECONDS` | `0.5` | Linear retry backoff base |
| `OLLAMA_TEMPERATURE` | `0.2` | Generation temperature, 0–2 |
| `OLLAMA_NUM_CTX` | unset | Optional context limit |
| `OLLAMA_NUM_PREDICT` | unset | Optional generation limit |
| `OLLAMA_MAX_TOOL_ROUNDS` | `4` | Maximum tool call iterations |

Start the Ollama app/service, then verify the expected model is installed:

```powershell
ollama serve
ollama list
```

The health check verifies server connectivity, configured model availability, and one basic chat request. It never downloads a model; if missing, it reports the explicit `ollama pull <model>` command for the operator to run.

### Provider use

From the repository root, import `provider.ollama_provider` after placing `code/` on `PYTHONPATH`, or run a project module with that path configured. `OllamaProvider.chat()` handles messages; `structured(messages, PydanticModel)` sends a JSON Schema response format and rejects malformed or missing fields. `ToolRegistry` accepts only explicitly registered functions, validates their arguments with Pydantic, and returns serialized results to the model. Tool-call loops stop at the configured round limit. No model output is executed as Python or shell.

Usage is available as `provider.usage.as_dict()`: `request_count` counts every HTTP attempt; `successful_request_count`, `failed_request_count`, and `retry_count` separate outcomes; `request_duration_ns` sums attempt time without backoff; `retry_sleep_duration_ns` tracks backoff separately. Prompt/completion/total tokens and Ollama total/generation/load durations aggregate only when each successful response supplies that metric; otherwise the aggregate is `null`. `cost_usd` is always `null` for local inference rather than an invented charge.

Tool results are converted recursively before being sent back to Ollama. Pydantic models use `model_dump(mode="json")`; `Decimal` values become exact decimal strings, and dates/datetimes use ISO 8601 strings. For example, `{"amount": Decimal("10.00000000000000001"), "captured_at": datetime(..., tzinfo=UTC)}` is sent as `{"amount":"10.00000000000000001","captured_at":"2026-12-12T09:30:00+00:00"}`. Unsupported types raise `ToolResultSerializationError` naming the tool and type.

### Automated and live tests

Mock-based automated tests do not require Ollama:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
```

Run the real health check and mock-tool execution round trip with the local model:

```powershell
.\.venv\Scripts\python.exe code\tests\ollama_tool_roundtrip_smoke.py
```

Expected output includes a health status, one executed `get_campaign_brief` result, the model's follow-up answer, and usage fields returned by Ollama. The fixture brief is in memory and is not retrieved from the campaign dataset.

Common errors: connection refused means start Ollama and check `OLLAMA_BASE_URL`; model unavailable means inspect `ollama list` and pull the configured model manually; timeout means check model load and adjust `OLLAMA_TIMEOUT_SECONDS`; invalid structured output reports Pydantic/JSON errors and is not silently repaired.

## Existing baseline entry point

`py code/main.py` remains the separate abstaining output pipeline. The Ollama provider has not been integrated into that pipeline in this phase. Do not treat its output as completed campaign recommendations, and this phase does not run it or regenerate `output.csv`.

## Read-only campaign evidence tools

`code/evidence/` connects the supplied CSV, SQLite databases, briefs, and media to the existing allowlisted provider. It does not optimize campaigns, generate allocations, or write to the dataset. `EvidenceStore` opens SQLite with read-only URI mode and query-only enforcement, validates the canonical request CSV, and accepts only case IDs from the model-facing tools. Tool outputs are Pydantic models, serialized by the provider as JSON-compatible tool results.

The registered tool names are `get_case_scope`, `get_campaign_brief`, `get_campaign_ads`, `get_ad_constraints`, `get_delivery_evidence`, `get_outcome_evidence`, `get_secondary_metric_evidence`, `get_ab_test_evidence`, and `get_video_segment_evidence`. Each takes `{ "case_id": "case_..." }`; campaign ID and cutoff come from the request record. Handlers and output fields are defined in `code/evidence/models.py`, `store.py`, and `tools.py`.

Brief lookup uses the unique campaign-owned brand, resolves the matching path, verifies it remains inside `dataset/campaign_briefs/`, and verifies the brief's campaign ID. Campaign and peer ads are separate; only campaign-owned ads are marked as allocation candidates. Media galleries are split into individual paths and constrained to `dataset/media/`. Case scope results contain only records associated with that case; globally unassigned rows are not included in case-specific evidence. Deliveries are filtered by both case scope and `delivery_date <= as_of`, and report tables by `reported_on <= as_of`.

Measurement availability and settlement status are separate fields. A measured value with no explicit settlement evidence has `status="unknown"`; a non-null value and a missing `settles_on` date never imply settlement. A source description that explicitly says the window is incomplete is preserved as `partial_window`. A missing measurement with a future settlement date is pending; when that date has passed without a measured replacement, the measurement is unavailable. Repeated outcome and secondary records are returned independently; the retrieval layer never sums them or assumes the latest row supersedes earlier records. Secondary values retain their numerator, denominator, and window without pooling. Applicable ad limits must match the exact scope/ad pair and both dates; repeated identical or conflicting rows remain visible.

Every database evidence item carries source database/table and primary record ID plus applicable case, campaign, scope, ad, delivery, and date fields. Brief results carry relative path and verified campaign. Run the offline retrieval suite with `python -m pytest -q`; tests do not require Ollama.
