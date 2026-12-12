# Campaign decision agent

## Status

This code currently implements read-only evidence retrieval and a conservative output pipeline. It does **not** implement live LLM reasoning, and it intentionally abstains instead of presenting fixed rules as an AI decision. Consequently the generated 500-row file is not a complete challenge-quality solution.

## Data model

`marketing_requests.csv` supplies one request per `case_id`, including `campaign_id`, `as_of`, budget, objective, and secondary limit. The campaign brief is `dataset/campaign_briefs/<campaign number>.md`. Scope records are keyed by `case_id`; deliveries attach to scopes and ads; catalog metadata attaches by `ad_id`. Outcome and secondary reports attach to each `delivery_id`, and reports are filtered to `reported_on <= as_of`. A/B arms attach to deliveries. SQLite tables declare primary keys but no foreign keys, so joins are explicit.

## Run

Requires Python 3.10+ and the standard library only.

```powershell
py code/main.py
```

The script reads `dataset/` and writes root `output.csv`. It will refuse a request set other than 500 records. This baseline output must not be submitted as completed agent work. Add a configured model provider and decision/evaluator implementation before relying on allocations.

## Model configuration and usage

No provider is configured in this checkout. No API key, live endpoint, or local-model service was available during this run. No model calls, tokens, or costs are claimed.
