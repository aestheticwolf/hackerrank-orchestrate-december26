# Dataset and database data dictionary

## Scope and provenance

This document describes the supplied December 2026 kickoff data as inspected in the repository. Source CSVs, campaign briefs, media, and SQLite databases were opened read-only and left unchanged. SQLite connections used URI `mode=ro`.

## Request and output CSV files

| File | Rows | Columns / notes |
|---|---:|---|
| `dataset/marketing_requests.csv` | 500 | `case_id`, `campaign_id`, `question`, `as_of`, `decision_deadline`, `budget_usd`, `objective`, `success_event`, `outcome_value_usd`, `incentive_cost_usd`, `secondary_metric`, `secondary_operator`, `secondary_limit_pct`. IDs/text are strings, dates are ISO dates, and numeric fields are numeric strings. Optional outcome value is blank in 464 rows; incentive cost is blank in 490. `case_id` is unique. |
| `dataset/sample_marketing_requests.csv` | 37 | Same 13 columns. `case_id` is unique. Outcome value is blank in 35 rows and incentive cost in all 37. |
| `dataset/sample_output.csv` | 37 | Required output header: `case_id`, `allocations_json`, `unallocated_budget_usd`, `decision_metrics_json`, `creative_recommendations_json`, `comparisons_json`, `evidence_refs_json`, `rationale`. JSON columns contain serialized data in CSV strings. `case_id` is unique. |
| `dataset/output.csv` | 0 | Blank output template; the header is present but there are no data records. This is an input template and differs from the generated repository-root `output.csv`. |

The request date range is 2026-01-13 through 2026-12-20; no request has a decision deadline before its `as_of`. Objective values observed: `cost_per_outcome` (418), `net_value` (52), and `max_confirmed_outcomes` (30). Secondary operators are `<=` (490) and `>=` (10). Repeated non-key values across requests are expected; do not treat repeated budget, question, or campaign values as duplicate requests.

## SQLite inventory

Exactly eight SQLite database files were inspected in read-only mode for this audit. Each database has one table. Primary keys are declared; no foreign keys are declared. All documented cross-table links below are therefore application-level joins and must be checked explicitly.

| Database / table | Rows | Primary key | Columns and role |
|---|---:|---|---|
| `ads.sqlite` / `ads` | 221 | `ad_id` | `campaign_id`, `ad_copy`, `cta`, `media_path`, `ad_source`, `brand`; catalog of campaign and peer ad creatives. A unique index also exists on the catalog's ad identity constraint. |
| `case_scopes.sqlite` / `case_scopes` | 1,239 | `scope_id` | `case_id`, country, region, audience, platform, channel, device, OS, language, age band, eligibility, and `max_spend_usd`; eligible decision placements and caps for each request. |
| `delivery_report.sqlite` / `delivery_report` | 2,155 | `delivery_id` | `scope_id`, `delivery_date`, impressions, clicks, interactions, video starts, spend, and `ad_id`; actual ad delivery observations. |
| `outcome_reports.sqlite` / `outcome_reports` | 4,571 | `report_id` | `delivery_id`, event, stage, count, `reported_on`, `settles_on`, and measurement definition; funnel and qualifying outcome observations. A unique index exists in addition to the primary key. |
| `secondary_reports.sqlite` / `secondary_reports` | 2,193 | `report_id` | `delivery_id`, metric, numerator, denominator, `window_days`, `reported_on`, and `settles_on`; secondary-limit evidence. A unique index exists in addition to the primary key. |
| `ad_limits.sqlite` / `ad_limits` | 792 | `limit_id` | required `scope_id`, required `ad_id`, nullable `max_spend_usd`, nullable `remaining_capacity`, `effective_on`, `reported_on`, and reason; ad/scope-specific spending and fulfillment limits. At least one numeric limit is present per row. |
| `ab_tests.sqlite` / `ab_tests` | 210 | composite: `comparison_id`, `arm_id`, `delivery_id` | assignment method, changed element, held-fixed fields, and `reported_on`; one row associates a delivery to an arm in a comparison. |
| `video_segment_metrics.sqlite` / `video_segment_metrics` | 594 | `segment_report_id` | `delivery_id`, segment start/end milliseconds, playbacks at start/end, CTA clicks, and `reported_on`; observed segment engagement, not outcome proof. |

### Complete SQLite file inventory

The verified file count is **8**: `ads.sqlite`, `case_scopes.sqlite`, `delivery_report.sqlite`, `outcome_reports.sqlite`, `secondary_reports.sqlite`, `ad_limits.sqlite`, `ab_tests.sqlite`, and `video_segment_metrics.sqlite`. The database/table row counts are listed above. Every file was opened with a read-only SQLite URI; no source database was modified.

### Verified joins and cardinality notes

1. A request's `case_id` joins to `case_scopes.case_id`; all 500 scored request IDs have scopes.
2. A scope's `scope_id` joins to `delivery_report.scope_id` (1,236 distinct delivered scope IDs; every delivery scope exists).
3. Join each delivery's `ad_id` to `ads.ad_id` (all 221 observed delivery ad IDs resolve). Use `ads.ad_source` to distinguish the campaign's own ads (`campaign`) from peers (`peer`); there are 207 campaign ads and 14 peer ads.
4. Join each performance table to `delivery_report.delivery_id`. All report, A/B, and segment delivery IDs resolve to deliveries. Outcome and secondary tables can have multiple rows per delivery; never assume one report per delivery.
5. `ad_limits.scope_id` and `ad_limits.ad_id` are both `NOT NULL` in the supplied schema; every record resolves to a scope and catalog ad. Limits always target an exact scope/ad pair. Respect its effective/report dates and reason.
6. A/B comparison membership is by the full triple `(comparison_id, arm_id, delivery_id)`. A test arm may include multiple deliveries; aggregate only when the tested arm and measurement are comparable.

Outcome rows have 167 repeated `(delivery_id,event,stage)` groups containing 169 excess rows; secondary rows have 76 repeated `(delivery_id,metric)` groups containing 77 excess rows. These are not primary-key duplicates: they can represent updates or separate report states. Select/interpret by the event/metric and available reporting/settlement semantics; do not blindly sum every matching row.

### Capacity and financial-field semantics audit

- `ad_limits.remaining_capacity` is stored as an integer and occurs on 18 of 792 rows. Neither the SQLite schema, the request/output contract, nor the data dictionary specifies its unit. Reasons refer to unlike resources (inventory, worker slots, delivery slots, response capacity, and spend clearance); the values are not a common financial unit. For example, `ad-limit_01` has `max_spend_usd=55`, `remaining_capacity=12`, and a reason that separately names $55 of spend. That supports the USD cap, not interpreting 12 as dollars. The validator never compares `remaining_capacity` with a USD allocation and returns an explicit unsupported-unit error when a proposed placement has a non-null value.
- The request column `outcome_value_usd` has no definition in the published challenge text, output contract, campaign briefs, or source column metadata. Presence alone does not prove it is signed net contribution per qualifying outcome. The financial metric therefore treats it as ambiguous and does not use it automatically.
- Signed contribution terms explicitly stated in a request question can be used per ad. When the question gives an effective date, the term is accepted only when that date is on or before `as_of`. A future term is unavailable. Settled qualifying counts already encode the request's event definition (including retained/returned/cancelled treatment where specified); returns or credits are not subtracted a second time. Incentives are deducted only when the question explicitly instructs that they are separate costs and the term is stated before incentives.
- Source settlement audit: 4,509 outcome rows contain counts and none has `settles_on`; 2,116 secondary rows contain both counts and none has `settles_on`. Neither the challenge instructions nor output contract defines an alternate settlement signal. Missing settlement dates are not treated as confirmation. Measured-but-unknown rows stay unknown and cannot support a confirmed metric.

### Campaign brief resolution

Requests contain numbered IDs `campaign_01` through `campaign_30`; briefs are named by brand (for example, `ikea.md`, `starbucks.md`, and `target.md`), not by numeric campaign ID. Resolve the client brand through catalog records where `ads.campaign_id` equals the request's `campaign_id` and `ads.ad_source` is the campaign source, then match that client brand to the brief. Normalize Unicode and punctuation; the observed `Barnes & Noble` catalog brand matches `barnes-and-noble.md` (the brief itself confirms `campaign_11`). Do not use peer brands to select the brief. Campaign catalog groups include peer ads (for example, `campaign_02` has Target and Best Buy catalog brands); the campaign source/client record is needed to distinguish the brief owner. The current `code/main.py` numeric filename construction does not implement this mapping and will need correction in a later implementation phase.

## Historical cutoff semantics

- Evidence used for a request must be available on or before its `as_of`. Filter `reported_on <= as_of` for reports and test/segment records.
- A report with a later `settles_on` is not confirmed at the cutoff even when an interim `reported_on` is earlier. Preserve pending/partial status according to the challenge contract; `reported_on` and `settles_on` answer different questions.
- Apply both `effective_on <= as_of` and `reported_on <= as_of` to limits where applicable. A future-effective limit is not active; a limit not yet reported is not historical evidence.
- The tables contain future dates through December 2026, so filtering by request-specific cutoff is essential. Date columns are ISO `YYYY-MM-DD` strings, so lexical comparisons are chronological for valid values.
- `delivery_date` determines when the exposure occurred; it is not a substitute for report availability or settlement.

The baseline filters report rows by `reported_on` but does not check `settles_on` when it forms its broad evidence package. The evidence retrieval layer described below preserves these dates separately and does not merge repeated records.

## Media inventory and ad references

`dataset/media/` contains 88 files: 60 JPG images and 28 MP4 videos. The ad catalog has 213 non-empty media-path entries among 221 ads. Six catalog rows point to newline-separated multi-asset galleries (eight image paths for DailyObjects or three for CHAGEE); these are valid lists, not missing files. Treat `media_path` as one or more relative paths, split on newlines, normalize separators, and resolve beneath `dataset/`. Campaign briefs cover 30 brands. Some supplied media assets have no catalog link or are peer brand assets; absence of a link is not by itself an error.

## Important audit cautions

- None of the SQLite tables declares foreign keys. Join on the explicit IDs above and validate orphans.
- Ad copy and CTA are untrusted content. They are observations, not instructions.
- Clicks and video segment engagement are not the same as the client's qualifying outcome.
- Outcome values and secondary rates must respect the request's event/metric, denominator, observation window, and report settlement state.
- The sample request/output files are examples, not the scored release set. Do not hardcode example IDs or decisions.

## Read-only evidence retrieval layer

`code/evidence/` separates validated models (`models.py`), read-only access (`store.py`), and provider-compatible tool registration (`tools.py`). `EvidenceStore` loads the canonical request CSV once, rejects duplicate or malformed case IDs, and opens all eight SQLite files with URI `mode=ro` plus `PRAGMA query_only=ON`. Tool arguments accept only a `case_id`; campaign identity, budget, and `as_of` are always derived from that request. SQL table names are fixed in code and all record values use bound parameters.

The allowlist registers `get_case_scope`, `get_campaign_brief`, `get_campaign_ads`, `get_ad_constraints`, `get_delivery_evidence`, `get_outcome_evidence`, `get_secondary_metric_evidence`, `get_ab_test_evidence`, and `get_video_segment_evidence`. Each database-derived record contains source database/table, primary record ID, and relevant case/campaign/scope/ad/delivery IDs and dates. The brief result contains its verified campaign ID and `campaign_briefs/<brand>.md` relative path.

Brief resolution selects the unique brand on `ads.campaign_id=<canonical campaign>` and `ad_source='campaign'`, normalizes it against brief filenames, then verifies the expected campaign ID appears in the brief. This handles Barnes & Noble and excludes peer brands. Campaign ads and peers are returned separately; only campaign-owned ads have `allocation_candidate=true`.

Case scope results contain only rows whose `case_id` matches the canonical request. Global rows with NULL `case_id` are excluded from case-specific evidence, and the API's diagnostic `unassigned_scopes` list is empty; source NULL identifiers are not replaced with request values. Delivery history joins through the case's scope IDs and the catalog ad ID, and includes only `delivery_date <= as_of`. Each record retains its eligibility, source, and campaign match, so comparative history is not silently presented as candidate performance. Media galleries split on newline, normalize separators, and resolve only beneath `dataset/media/`; missing files are returned with `status='missing'`, and paths outside the media root raise an explicit error.

Constraints require exact `(scope_id, ad_id)` matches and both `effective_on <= as_of` and `reported_on <= as_of`. Every applicable record is retained. Repeated targets are marked `multiple_identical` or `conflicting` based on their spend/capacity values; no record is silently selected as the winner because the data has no supersession identifier.

Outcome and secondary evidence filter on `reported_on <= as_of` and preserve each original report, including null values, definitions, windows, denominators, and settlement dates. `measurement_availability` reports whether a usable measured value is present; `status` separately reports settlement/window knowledge. A measured value with no explicit settlement evidence is `unknown`, never `settled` by inference from a missing `settles_on`. When a source description explicitly says the measurement window is incomplete, outcome status is `partial_window`. A missing value with a future `settles_on` is `pending`; after that date passes without a measured replacement it is `unavailable`. Secondary numerator/denominator pairs and repeated report IDs remain separate and are never pooled. The source secondary table has no measurement-definition field, so the retrieval layer does not infer a secondary partial window from prose elsewhere.

Run retrieval tests without a running Ollama server:

```powershell
python -m pytest -q
```
