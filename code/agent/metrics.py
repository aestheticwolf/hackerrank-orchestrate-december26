"""Conservative deterministic calculations over case-scoped evidence."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_FLOOR
import re
from typing import Literal

from evidence.models import DeliveryRecord, MarketingRequest, OutcomeRecord, SecondaryRecord
from .status_mapping import map_or_unavailable
from .hard_constraints import QuestionContributionTerm, parse_effective_signed_contributions

OutputStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


@dataclass(frozen=True)
class MetricResult:
    name: str
    value: Decimal | int | None
    unit: str
    status: OutputStatus
    explanation: str
    evidence_refs: tuple[str, ...] = ()
    operator: Literal["<=", ">="] | None = None
    limit: Decimal | None = None
    meets_limit: bool | None = None


@dataclass(frozen=True)
class SignedContributionTerm:
    amount: Decimal
    source_id: str
    source_db: str
    source_table: str
    source_text: str
    scope_id: str | None = None
    reported_on: date | None = None
    effective_on: date | None = None
    supporting_sources: tuple["ContributionSource", ...] = ()


@dataclass(frozen=True)
class ContributionSource:
    source_id: str
    source_db: str
    source_table: str
    source_text: str
    scope_id: str | None = None
    reported_on: date | None = None
    effective_on: date | None = None


@dataclass(frozen=True)
class FinancialInputSource:
    source_id: str
    source_db: str
    source_table: str
    source_field: str
    value: Decimal
    source_text: str


@dataclass(frozen=True)
class SignedContributionConflict:
    ad_id: str
    scope_id: str | None
    reason: str
    terms: tuple[SignedContributionTerm, ...]


def resolve_signed_contribution_term(context, ad_id: str, scope_id: str | None = None) -> SignedContributionTerm | SignedContributionConflict | None:
    """Resolve only unambiguous, dated signed terms from question or limit evidence."""
    req = context.request
    candidates: list[SignedContributionTerm] = []
    question = req.question
    source_id = f"{req.case_id}:question"
    dated = parse_effective_signed_contributions(question, req.as_of, source_id=source_id)
    for item in dated:
        if item.ad_id == ad_id and (scope_id is None or item.scope_id is None or item.scope_id == scope_id):
            candidates.append(_question_term(item, req.as_of))
    has_dated_schedule = re.search(r"(?:signed contribution terms published and effective|effective on) \d{4}-\d{2}-\d{2}", question, re.I) is not None
    if not has_dated_schedule:
        money = r"(?P<amount>-?\$[0-9][0-9,]*(?:\.[0-9]+)?)"
        patterns = (
            re.compile(money + r"\s*per\s+(?:qualifying\s+)?(?:unit|order|outcome)\s+for\s+(?P<ad>ad_[A-Za-z0-9_-]+)(?: in (?P<scope>scope_[A-Za-z0-9_-]+))?", re.I),
            re.compile(r"\band\s+(?P<amount>-?\$[0-9][0-9,]*(?:\.[0-9]+)?)\s+for\s+(?P<ad>ad_[A-Za-z0-9_-]+)(?: in (?P<scope>scope_[A-Za-z0-9_-]+))?", re.I),
        )
        for pattern in patterns:
            for match in pattern.finditer(question):
                if match.group("ad") == ad_id and (scope_id is None or match.group("scope") is None or match.group("scope") == scope_id):
                    candidates.append(SignedContributionTerm(
                        Decimal(match.group("amount").replace("$", "").replace(",", "")), source_id,
                        "marketing_requests.csv", "marketing_requests", match.group(0), match.group("scope"),
                        req.as_of, None))
    # Supported limit reason is intentionally exact: arbitrary dollar amounts,
    # caps, and unrelated finance prose are not contribution evidence.
    reason_pattern = re.compile(
        r"Signed account finance terms for this full \$(?P<booking>[0-9]+(?:\.[0-9]{1,2})?) booking\. "
        r"Contribution is (?P<amount>-?\$[0-9]+(?:\.[0-9]{1,2})?) per qualifying order, "
        r"after merchandise and fulfillment costs and before the per-order incentive\. "
        r"Use these terms for this reservation only\.", re.I)
    for limit in context.ad_constraints:
        if limit.ad_id != ad_id or (scope_id is not None and limit.scope_id != scope_id):
            continue
        reported = getattr(limit, "reported_on", None)
        effective = getattr(limit, "effective_on", None)
        if (reported is None or effective is None or reported > req.as_of or effective > req.as_of):
            continue
        match = reason_pattern.fullmatch(limit.reason.strip())
        if not match:
            continue
        booking = Decimal(match.group("booking"))
        cap = getattr(limit, "max_spend_usd", None)
        if cap is None or booking != req.budget_usd or booking != cap:
            continue
        provenance = limit.provenance
        candidates.append(SignedContributionTerm(
            Decimal(match.group("amount").replace("$", "")), provenance.record_id,
            provenance.source_db, provenance.source_table, limit.reason, limit.scope_id,
            reported, effective))
    # Identical copies of a signed term are harmless; conflicting amounts or
    # distinct scopes without an explicitly requested scope are ambiguous.
    if not candidates:
        return None
    # Exact duplicate references do not conflict; preserve each distinct source
    # clause as provenance while collapsing repeated copies of the same clause.
    unique: list[SignedContributionTerm] = []
    seen_sources: set[tuple] = set()
    for candidate in candidates:
        key = (candidate.amount, candidate.source_id, candidate.source_db, candidate.source_table,
               candidate.source_text, candidate.scope_id, candidate.reported_on, candidate.effective_on)
        if key not in seen_sources:
            seen_sources.add(key)
            unique.append(candidate)
    scopes = {term.scope_id for term in unique if term.scope_id is not None}
    if scope_id is None and len(scopes) > 1:
        return SignedContributionConflict(ad_id, None, "terms are tied to different scopes and no scope was requested", tuple(unique))
    if len({term.amount for term in unique}) != 1:
        return SignedContributionConflict(ad_id, scope_id, "conflicting signed contribution values", tuple(unique))
    first = unique[0]
    supporting = tuple(ContributionSource(term.source_id, term.source_db, term.source_table, term.source_text,
                                          term.scope_id, term.reported_on, term.effective_on) for term in unique)
    return SignedContributionTerm(first.amount, first.source_id, first.source_db, first.source_table,
                                  first.source_text, first.scope_id, first.reported_on, first.effective_on,
                                  supporting)


def _question_term(item: QuestionContributionTerm, reported_on: date) -> SignedContributionTerm:
    return SignedContributionTerm(item.amount, item.source_id, "marketing_requests.csv", "marketing_requests",
                                  item.source_text, item.scope_id, reported_on, item.effective_on)


def _scope_is_eligible(context, scope_id: str) -> bool:
    return any(s.scope_id == scope_id and s.eligible is True and s.scope_kind == "eligible" for s in context.scopes)


def _deliveries(context, ad_id: str, scope_id: str) -> list[DeliveryRecord]:
    if not _scope_is_eligible(context, scope_id):
        return []
    own_ads = {a.ad_id for a in context.campaign_ads if a.allocation_candidate and a.campaign_id == context.request.campaign_id}
    if ad_id not in own_ads:
        return []
    return [d for d in context.delivery if d.ad_id == ad_id and d.scope_id == scope_id
            and d.ad_source == "campaign" and d.request_campaign_match
            and d.campaign_id == context.request.campaign_id and d.scope_eligible is True
            and d.delivery_date <= context.request.as_of]


def _refs(records) -> tuple[str, ...]:
    return tuple(r.report_id for r in records)


def _available_by_cutoff(records, req):
    """Keep only reports published by the canonical request cutoff."""
    return [r for r in records if getattr(r, "reported_on", req.as_of) <= req.as_of]


def _pending_or_unavailable(name: str, unit: str, records, reason: str) -> MetricResult:
    if any(r.status == "pending" for r in records):
        status = map_or_unavailable("pending", measurement_available=False)
        return MetricResult(name, None, unit, status, reason + " At least one matching report is pending.", _refs(records))
    partials = [r for r in records if r.status == "partial_window"]
    if partials:
        status = map_or_unavailable("partial_window", measurement_available=all(
            getattr(r, "measurement_availability", "measured") == "measured" for r in partials))
        return MetricResult(name, None, unit, status, reason + " The available observation is incomplete.", _refs(records))
    status = map_or_unavailable("unknown" if any(r.status == "unknown" for r in records) else "unavailable",
                                measurement_available=any(getattr(r, "measurement_availability", "unavailable") == "measured" for r in records))
    return MetricResult(name, None, unit, status, reason, _refs(records))


def calculate_cost_per_outcome(context, ad_id: str, scope_id: str) -> MetricResult:
    req = context.request
    deliveries = _deliveries(context, ad_id, scope_id)
    if not deliveries:
        return MetricResult("cost_per_outcome", None, "USD", "unavailable", "No eligible campaign delivery exists for this ad and scope.")
    delivery_ids = {d.delivery_id for d in deliveries}
    reports = _available_by_cutoff([r for r in context.outcomes if r.delivery_id in delivery_ids and r.event == req.success_event and r.stage == "outcome"], req)
    by_delivery: dict[str, list[OutcomeRecord]] = {did: [] for did in delivery_ids}
    for report in reports:
        by_delivery[report.delivery_id].append(report)
    if any(len(rows) > 1 for rows in by_delivery.values()):
        return MetricResult("cost_per_outcome", None, "USD", "unavailable", "Repeated qualifying snapshots for a delivery are ambiguous and were not aggregated.", _refs(reports))
    if any(not rows for rows in by_delivery.values()):
        return _pending_or_unavailable("cost_per_outcome", "USD", reports, "At least one eligible delivery lacks a unique qualifying outcome report.")
    if any(r.status == "pending" for r in reports):
        return _pending_or_unavailable("cost_per_outcome", "USD", reports, "Qualifying outcomes are not settled at the cutoff.")
    if any(r.status not in ("settled", "partial_window") or r.count is None for r in reports):
        return _pending_or_unavailable("cost_per_outcome", "USD", reports, "Outcome settlement is not established; measured values with unknown settlement are excluded.")
    count = sum(r.count or 0 for r in reports)
    if count <= 0:
        return MetricResult("cost_per_outcome", None, "USD", "unavailable", "Zero qualifying outcomes cannot produce a ratio.", _refs(reports))
    spend = sum((d.spend_usd for d in deliveries), Decimal(0))
    status: OutputStatus = map_or_unavailable(
        "partial_window" if any(r.status == "partial_window" for r in reports) else "settled",
        measurement_available=True)
    return MetricResult("cost_per_outcome", spend / Decimal(count), "USD", status,
                        f"{spend} USD eligible spend divided by {count} unique qualifying outcomes.", _refs(reports))


def calculate_secondary_metric(context, ad_id: str, scope_id: str) -> MetricResult:
    req = context.request
    metric = req.secondary_metric
    deliveries = _deliveries(context, ad_id, scope_id)
    reports = _available_by_cutoff([r for r in context.secondary_metrics if r.metric == metric and r.delivery_id in {d.delivery_id for d in deliveries}], req)
    by_delivery: dict[str, list[SecondaryRecord]] = {d.delivery_id: [] for d in deliveries}
    for report in reports:
        by_delivery[report.delivery_id].append(report)
    if not deliveries or any(len(rows) != 1 for rows in by_delivery.values()):
        return _pending_or_unavailable(metric, "percent", reports, "A complete, unique set of compatible secondary reports is unavailable.")
    if len({rows[0].window_days for rows in by_delivery.values()}) != 1:
        return MetricResult(metric, None, "percent", "unavailable", "Secondary reports use different measurement windows and cannot be pooled.", _refs(reports))
    if any(r.status == "pending" for r in reports):
        return _pending_or_unavailable(metric, "percent", reports, "Secondary measurement is pending.")
    if any(r.status not in ("settled", "partial_window") or r.numerator is None or r.denominator is None for r in reports):
        return _pending_or_unavailable(metric, "percent", reports, "Secondary measurement is not settled or has incomplete counts.")
    numerator = sum(r.numerator or 0 for r in reports)
    denominator = sum(r.denominator or 0 for r in reports)
    if denominator <= 0:
        return MetricResult(metric, None, "percent", "unavailable", "A zero denominator cannot establish the secondary rate.", _refs(reports))
    value = Decimal(numerator) * Decimal(100) / Decimal(denominator)
    operator = req.secondary_operator
    limit = req.secondary_limit_pct
    meets = value <= limit if operator == "<=" else value >= limit
    status: OutputStatus = map_or_unavailable(
        "partial_window" if any(r.status == "partial_window" for r in reports) else "settled",
        measurement_available=True)
    return MetricResult(metric, value, "percent", status,
                        f"Pooled counts only within the same ad, eligible scope, metric, and {reports[0].window_days}-day window.",
                        _refs(reports), operator, limit, meets if status == "confirmed" else None)


def calculate_max_confirmed_outcomes(context, ad_id: str, scope_id: str) -> MetricResult:
    req = context.request
    deliveries = _deliveries(context, ad_id, scope_id)
    delivery_ids = {d.delivery_id for d in deliveries}
    reports = _available_by_cutoff([r for r in context.outcomes if r.delivery_id in delivery_ids and r.event == req.success_event and r.stage == "outcome"], req)
    grouped: dict[str, list[OutcomeRecord]] = {}
    for report in reports:
        grouped.setdefault(report.delivery_id, []).append(report)
    ambiguous = [r for rows in grouped.values() if len(rows) > 1 for r in rows]
    if ambiguous:
        return MetricResult("max_confirmed_outcomes", None, "outcomes", "unavailable", "Repeated snapshots for a delivery are ambiguous and were not summed.", _refs(ambiguous))
    confirmed = [rows[0] for rows in grouped.values() if rows[0].status == "settled" and rows[0].count is not None]
    if confirmed:
        status = map_or_unavailable("settled", measurement_available=True)
        return MetricResult("max_confirmed_outcomes", sum(r.count or 0 for r in confirmed), "outcomes", status,
                            "Counts only qualifying outcome reports explicitly marked settled by the evidence layer.", _refs(confirmed))
    return _pending_or_unavailable("max_confirmed_outcomes", "outcomes", reports,
                                   "No qualifying outcomes have established settlement; unknown measured counts are not counted.")


def calculate_net_value(*, qualifying_outcomes: int | None, signed_contribution_per_outcome: Decimal | None,
                        spend_usd: Decimal | None, incentive_per_outcome: Decimal | None = None,
                        projected_outcomes: int | None = None, settlement_status: str = "unknown") -> MetricResult:
    """Calculate contribution less spend; incentives are subtracted only when explicitly supplied.

    Pass `projected_outcomes` only when a separate documented rule produced the
    projection. This function does no response-curve inference or forecasting.
    """
    forecast = projected_outcomes is not None
    outcomes = projected_outcomes if forecast else qualifying_outcomes
    if not forecast and settlement_status not in ("settled", "partial_window"):
        status = map_or_unavailable(settlement_status, measurement_available=qualifying_outcomes is not None)
        return MetricResult("net_value", None, "USD", status,
                            "Observed net value requires explicitly settled qualifying outcomes.")
    if outcomes is None or outcomes < 0 or signed_contribution_per_outcome is None or spend_usd is None:
        return MetricResult("net_value", None, "USD", "unavailable", "Net value needs qualifying outcomes, signed per-outcome contribution, and spend.")
    if not signed_contribution_per_outcome.is_finite() or not spend_usd.is_finite() or (incentive_per_outcome is not None and not incentive_per_outcome.is_finite()):
        return MetricResult("net_value", None, "USD", "unavailable", "Non-finite financial inputs are not accepted.")
    if spend_usd < 0 or (incentive_per_outcome is not None and incentive_per_outcome < 0):
        return MetricResult("net_value", None, "USD", "unavailable", "Spend and incentive costs must be non-negative.")
    unit_contribution = signed_contribution_per_outcome - (incentive_per_outcome or Decimal(0))
    value = Decimal(outcomes) * unit_contribution - spend_usd
    status = map_or_unavailable("projected" if forecast else settlement_status,
                                measurement_available=True, is_forecast=forecast)
    return MetricResult("net_value", value, "USD", status,
                        "Signed contribution times qualifying outcomes, less explicitly supplied incentive cost (if any) and spend.")


def supported_contribution_terms(context, ad_id: str, scope_id: str | None = None) -> tuple[Decimal | None, Decimal | None]:
    """Resolve a per-ad signed contribution and explicitly requested incentive.

    A matching, unambiguous signed term may come from the request question or
    an exact ad/scope finance-limit reason. Conflicts return unavailable rather
    than selecting a source. Incentive cost is used only when the question says
    to subtract it; the mere presence of `incentive_cost_usd` is not enough.
    """
    question = context.request.question
    term = resolve_signed_contribution_term(context, ad_id, scope_id)
    contribution = term.amount if isinstance(term, SignedContributionTerm) else None
    # outcome_value_usd has no documented definition in the supplied schema,
    # briefs, or output contract. Do not assume it is net contribution.

    incentive_source = resolve_explicit_incentive_source(context)
    incentive = incentive_source.value if incentive_source else None
    return contribution, incentive


def resolve_explicit_incentive_source(context) -> FinancialInputSource | None:
    """Return request-field provenance only when question wording subtracts it."""
    request = context.request
    if request.incentive_cost_usd is None:
        return None
    match = re.search(
        r"\b(?:subtract(?:s|ed|ing)?|less|net of)\b[^.]{0,100}\bincentive\b[^.]*\.",
        request.question, re.I)
    if not match:
        return None
    return FinancialInputSource(request.case_id, "marketing_requests.csv", "marketing_requests",
                                "incentive_cost_usd", request.incentive_cost_usd, match.group(0).strip())


def calculate_case_net_value(context, ad_id: str, scope_id: str, *, reservation_usd: Decimal | None = None) -> MetricResult:
    """Compute case evidence net value for one eligible ad/scope placement.

    Historical value requires one uniquely settled success-event record per
    delivery. Reservation projections use only the settled historical rate and
    round projected whole outcomes down.
    """
    req = context.request
    deliveries = _deliveries(context, ad_id, scope_id)
    term = resolve_signed_contribution_term(context, ad_id, scope_id)
    contribution, incentive = supported_contribution_terms(context, ad_id, scope_id)
    incentive_source = resolve_explicit_incentive_source(context)
    if isinstance(term, SignedContributionConflict):
        source_ids = tuple(dict.fromkeys(item.source_id for item in term.terms))
        clauses = " | ".join(dict.fromkeys(item.source_text for item in term.terms))
        return MetricResult("net_value", None, "USD", "unavailable",
                            f"Signed contribution is unavailable: {term.reason}. Source clauses: {clauses}", source_ids)
    if term is None:
        contribution = None
    else:
        contribution = term.amount
    if not deliveries or contribution is None:
        return MetricResult("net_value", None, "USD", "unavailable",
                            "An eligible delivery or a supported signed contribution term is missing.")
    def cite_term(result: MetricResult) -> MetricResult:
        if term is None and incentive_source is None:
            return result
        source_ids = (tuple(dict.fromkeys(item.source_id for item in term.supporting_sources)) or (term.source_id,)) if term is not None else ()
        if incentive_source is not None:
            source_ids += (incentive_source.source_id,)
        source_ids = tuple(dict.fromkeys(source_ids))
        missing = tuple(source_id for source_id in source_ids if source_id not in result.evidence_refs)
        if not missing:
            return result
        return MetricResult(result.name, result.value, result.unit, result.status, result.explanation,
                            result.evidence_refs + missing, result.operator, result.limit, result.meets_limit)

    ids = {d.delivery_id for d in deliveries}
    reports = _available_by_cutoff([r for r in context.outcomes if r.delivery_id in ids and r.event == req.success_event and r.stage == "outcome"], req)
    grouped: dict[str, list[OutcomeRecord]] = {delivery_id: [] for delivery_id in ids}
    for report in reports:
        grouped[report.delivery_id].append(report)
    if any(len(rows) != 1 for rows in grouped.values()):
        return cite_term(_pending_or_unavailable("net_value", "USD", reports,
                                       "Unique qualifying reports for every eligible delivery are required."))
    if any(rows[0].status not in ("settled", "partial_window") or rows[0].count is None for rows in grouped.values()):
        return cite_term(_pending_or_unavailable("net_value", "USD", reports,
                                       "Net value cannot treat unknown or unsettled outcomes as confirmed."))
    count = sum(rows[0].count or 0 for rows in grouped.values())
    spend = sum((delivery.spend_usd for delivery in deliveries), Decimal(0))
    if reservation_usd is None:
        result = calculate_net_value(qualifying_outcomes=count, signed_contribution_per_outcome=contribution,
                                     spend_usd=spend, incentive_per_outcome=incentive,
                                     settlement_status="partial_window" if any(rows[0].status == "partial_window" for rows in grouped.values()) else "settled")
        refs = tuple(dict.fromkeys(_refs(reports) + tuple(item.source_id for item in term.supporting_sources)))
        return cite_term(MetricResult(result.name, result.value, result.unit, result.status, result.explanation, refs))
    if any(rows[0].status != "settled" for rows in grouped.values()):
        return cite_term(MetricResult("net_value", None, "USD", "unavailable",
                            "Projected net value requires a fully settled historical qualifying-outcome rate.", _refs(reports)))
    projected = project_whole_outcomes(reservation_usd, spend, count)
    if projected is None:
        return cite_term(MetricResult("net_value", None, "USD", "unavailable", "A valid historical spend rate is unavailable.", _refs(reports)))
    result = calculate_net_value(qualifying_outcomes=None, projected_outcomes=projected,
                                 signed_contribution_per_outcome=contribution, spend_usd=reservation_usd,
                                 incentive_per_outcome=incentive)
    refs = tuple(dict.fromkeys(_refs(reports) + tuple(item.source_id for item in term.supporting_sources)))
    return cite_term(MetricResult(result.name, result.value, result.unit, result.status,
                        result.explanation + f" Projected {projected} whole outcomes from the settled historical rate.", refs))


def project_whole_outcomes(reservation_usd: Decimal, historical_spend_usd: Decimal,
                           historical_confirmed_outcomes: int) -> int | None:
    """Apply an explicit outcomes-per-dollar projection and round down."""
    if not reservation_usd.is_finite() or not historical_spend_usd.is_finite() or reservation_usd < 0 or historical_spend_usd <= 0 or historical_confirmed_outcomes < 0:
        return None
    return int((reservation_usd * Decimal(historical_confirmed_outcomes) / historical_spend_usd).to_integral_value(rounding=ROUND_FLOOR))
