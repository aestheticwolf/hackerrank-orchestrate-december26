from __future__ import annotations

import sys
import csv
import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
DATA = ROOT / "dataset"
sys.path.insert(0, str(CODE))

from agent.evidence_context import build_evidence_context
from agent.metrics import (calculate_cost_per_outcome, calculate_max_confirmed_outcomes,
                           calculate_case_net_value, calculate_net_value, calculate_secondary_metric,
                           project_whole_outcomes, supported_contribution_terms,
                           resolve_signed_contribution_term, SignedContributionConflict)
from agent.schemas import (CampaignDecision, DecisionMetric, OUTPUT_COLUMNS, SecondaryDecisionMetric,
                           decision_to_output_row)
from agent.status_mapping import AmbiguousEvidenceStatus, map_evidence_status, map_or_unavailable
from evidence import EvidenceStore
from evidence.models import MarketingRequest


def request(**changes):
    values = dict(case_id="case_1", campaign_id="campaign_1", question="test", as_of=date(2026, 1, 5),
                  decision_deadline=date(2026, 1, 8), budget_usd=Decimal("100"), objective="cost_per_outcome",
                  success_event="sale", outcome_value_usd=None, incentive_cost_usd=None, secondary_metric="returns",
                  secondary_operator="<=", secondary_limit_pct=Decimal("5"))
    values.update(changes)
    return MarketingRequest(**values)


def context(*, outcomes=(), secondary=(), deliveries=None, req=None):
    req = req or request()
    deliveries = deliveries if deliveries is not None else [SimpleNamespace(
        delivery_id="d1", ad_id="a1", scope_id="s1", ad_source="campaign", campaign_id=req.campaign_id,
        request_campaign_match=True, scope_eligible=True, delivery_date=date(2026, 1, 1), spend_usd=Decimal("20"))]
    ad = SimpleNamespace(ad_id="a1", allocation_candidate=True, campaign_id=req.campaign_id,
                         provenance=SimpleNamespace(record_id="a1"))
    brief = SimpleNamespace(relative_path="campaign_briefs/example.md", provenance=SimpleNamespace(record_id="campaign_briefs/example.md"))
    return SimpleNamespace(request=req, scopes=[SimpleNamespace(scope_id="s1", eligible=True, scope_kind="eligible", max_spend_usd=Decimal("50"))],
                           campaign_ads=[ad], peer_ads=[], brief=brief, ad_constraints=[],
                           delivery=deliveries, outcomes=list(outcomes), secondary_metrics=list(secondary),
                           ab_tests=[], video_segments=[])


def record(**values):
    defaults = dict(report_id="r1", delivery_id="d1", event="sale", stage="outcome", count=2,
                    status="settled", numerator=1, denominator=20, metric="returns", window_days=7,
                    reported_on=date(2026, 1, 5))
    defaults.update(values)
    defaults.setdefault("provenance", SimpleNamespace(record_id=defaults["report_id"], reported_on=date(2026, 1, 5)))
    return SimpleNamespace(**defaults)


@pytest.mark.parametrize(("internal", "measured", "forecast", "expected"), [
    ("settled", True, False, "confirmed"), ("pending", False, False, "pending"),
    ("unavailable", False, False, "unavailable"), ("partial_window", True, False, "partial_window"),
    ("projected", True, True, "projected"),
])
def test_status_mapping_accepts_only_supported_semantics(internal, measured, forecast, expected):
    assert map_evidence_status(internal, measurement_available=measured, is_forecast=forecast) == expected


@pytest.mark.parametrize(("internal", "measured", "forecast"), [
    ("settled", False, False), ("partial_window", False, False), ("unknown", True, False),
    ("projected", True, False), ("mystery", True, False),
])
def test_ambiguous_statuses_are_rejected_or_explicitly_unavailable(internal, measured, forecast):
    with pytest.raises(AmbiguousEvidenceStatus):
        map_evidence_status(internal, measurement_available=measured, is_forecast=forecast)
    assert map_or_unavailable(internal, measurement_available=measured, is_forecast=forecast) == "unavailable"


def test_decision_schema_preserves_output_columns_and_rejects_internal_statuses():
    assert OUTPUT_COLUMNS == ("case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
                              "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale")
    with pytest.raises(ValidationError):
        DecisionMetric(name="x", value=2, unit="count", status="unknown")
    with pytest.raises(ValidationError):
        DecisionMetric(name="x", value=None, unit="count", status="confirmed")
    with pytest.raises(ValidationError):
        DecisionMetric(name="x", value=True, unit="count", status="confirmed")
    with pytest.raises(ValidationError):
        SecondaryDecisionMetric(name="returns", value=None, unit="percent", status="pending",
                                operator="<=", limit=True, meets_limit=None)
    assert SecondaryDecisionMetric(name="returns", value=None, unit="percent", status="pending",
                                   operator="<=", limit=5, meets_limit=None)


def test_context_uses_injected_sample_request_source_and_omits_media_paths():
    with EvidenceStore(DATA, request_source=DATA / "sample_marketing_requests.csv") as store:
        ctx = build_evidence_context(store, "case_01")
    assert len(ctx.request.case_id) > 0
    assert ctx.request.case_id == "case_01"
    assert ctx.brief.campaign_id == ctx.request.campaign_id
    assert not hasattr(ctx.campaign_ads[0], "media_assets")
    payload = ctx.evidence_payload()
    assert payload["request"]["case_id"] == "case_01"
    assert all("media_path" not in ad and "relative_path" not in ad for ad in payload["campaign_ads"])
    assert payload["case_id"] == "case_01" and "unknown" in payload["evidence_semantics"]


def test_context_rejects_injected_case_id_mismatch():
    with EvidenceStore(DATA, request_source=DATA / "sample_marketing_requests.csv") as store:
        with pytest.raises(ValueError, match="different case_id"):
            build_evidence_context(store, "case_01", request_source={"case_01": request(case_id="case_2")})


def test_cost_per_outcome_requires_settlement_and_never_sums_repeated_snapshots():
    ctx = context(outcomes=[record()])
    result = calculate_cost_per_outcome(ctx, "a1", "s1")
    assert result.value == Decimal("10") and result.status == "confirmed"
    ctx.outcomes = [record(status="unknown")]
    result = calculate_cost_per_outcome(ctx, "a1", "s1")
    assert result.value is None and result.status == "unavailable"
    ctx.outcomes = [record(), record(report_id="r2", count=3)]
    result = calculate_cost_per_outcome(ctx, "a1", "s1")
    assert result.value is None and "Repeated" in result.explanation


def test_cost_requires_matching_event_and_zero_denominator_is_unavailable():
    ctx = context(outcomes=[record(event="other")])
    assert calculate_cost_per_outcome(ctx, "a1", "s1").value is None
    ctx.outcomes = [record(count=0)]
    assert calculate_cost_per_outcome(ctx, "a1", "s1").status == "unavailable"


@pytest.mark.parametrize(("operator", "expected"), [("<=", True), (">=", False)])
def test_secondary_rate_uses_exact_operator_and_compatible_window(operator, expected):
    req = request(secondary_operator=operator, secondary_limit_pct=Decimal("6"))
    ctx = context(secondary=[record(stage="outcome", numerator=1, denominator=20)], req=req)
    result = calculate_secondary_metric(ctx, "a1", "s1")
    assert result.value == Decimal("5") and result.meets_limit is expected
    ctx.secondary_metrics = [record(window_days=3), record(report_id="r2", window_days=7)]
    result = calculate_secondary_metric(ctx, "a1", "s1")
    assert result.value is None and result.status == "unavailable"


def test_secondary_pending_zero_denominator_and_unknown_cannot_pass():
    ctx = context(secondary=[record(status="pending", numerator=None, denominator=None)])
    result = calculate_secondary_metric(ctx, "a1", "s1")
    assert result.status == "pending" and result.meets_limit is None
    ctx.secondary_metrics = [record(denominator=0)]
    assert calculate_secondary_metric(ctx, "a1", "s1").status == "unavailable"
    ctx.secondary_metrics = [record(status="unknown")]
    result = calculate_secondary_metric(ctx, "a1", "s1")
    assert result.status == "unavailable" and result.meets_limit is None


def test_max_confirmed_outcomes_excludes_unknown_and_repeated_records():
    ctx = context(outcomes=[record(status="unknown")])
    assert calculate_max_confirmed_outcomes(ctx, "a1", "s1").value is None
    ctx.outcomes = [record(), record(report_id="r2", count=4)]
    assert calculate_max_confirmed_outcomes(ctx, "a1", "s1").value is None
    ctx.outcomes = [record()]
    assert calculate_max_confirmed_outcomes(ctx, "a1", "s1").value == 2


def test_net_value_uses_signed_contribution_and_only_explicit_incentive():
    result = calculate_net_value(qualifying_outcomes=3, signed_contribution_per_outcome=Decimal("-2.50"),
                                 spend_usd=Decimal("4"), settlement_status="settled")
    assert result.value == Decimal("-11.50") and result.status == "confirmed"
    with_incentive = calculate_net_value(qualifying_outcomes=3, signed_contribution_per_outcome=Decimal("10"),
                                         spend_usd=Decimal("4"), incentive_per_outcome=Decimal("1.25"),
                                         settlement_status="settled")
    assert with_incentive.value == Decimal("22.25")
    projected = calculate_net_value(qualifying_outcomes=None, projected_outcomes=2,
                                    signed_contribution_per_outcome=Decimal("10"), spend_usd=Decimal("5"))
    assert projected.status == "projected" and projected.value == Decimal("15")
    assert project_whole_outcomes(Decimal("101"), Decimal("20"), 3) == 15
    assert project_whole_outcomes(Decimal("1"), Decimal("0"), 3) is None


def test_case_net_value_uses_ad_specific_signed_terms_and_explicit_incentive_instruction():
    q = "Use signed contributions: $10 per qualifying order for ad_1. The request has a $2 incentive cost."
    req = request(objective="net_value", question=q, incentive_cost_usd=Decimal("2"))
    ctx = context(outcomes=[record()], req=req)
    assert supported_contribution_terms(ctx, "a1") == (None, None)
    # The campaign's actual catalog IDs use numeric suffixes; exercise the supported term directly.
    q = "Signed terms are $10 per qualifying order for ad_1 and -$3 for ad_2."
    req = request(objective="net_value", question=q, incentive_cost_usd=Decimal("2"))
    ctx = context(outcomes=[record()], req=req)
    assert supported_contribution_terms(ctx, "ad_1") == (Decimal("10"), None)
    assert supported_contribution_terms(ctx, "ad_2") == (Decimal("-3"), None)

    q = "Use $10 per qualifying order for ad_1, subtract the per-order incentive, then subtract spend."
    req = request(objective="net_value", question=q, incentive_cost_usd=Decimal("2"))
    ctx = context(outcomes=[record()], req=req)
    ctx.campaign_ads[0].ad_id = "ad_1"
    # Fake ad record is mutable; delivery record needs the same ID for a match.
    ctx.delivery[0].ad_id = "ad_1"
    assert supported_contribution_terms(ctx, "ad_1") == (Decimal("10"), Decimal("2"))
    result = calculate_case_net_value(ctx, "ad_1", "s1")
    assert result.value == Decimal("-4")
    projected = calculate_case_net_value(ctx, "ad_1", "s1", reservation_usd=Decimal("10"))
    assert projected.status == "projected" and projected.value == Decimal("-2")


def test_worked_sample_rows_validate_against_decision_schema():
    with (DATA / "sample_output.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 37
    for row in rows:
        parsed = {key: (json.loads(value) if key.endswith("_json") else value) for key, value in row.items()}
        CampaignDecision.model_validate(parsed)


def test_output_row_serializes_decimal_as_exact_json_number_in_contract_order():
    decision = CampaignDecision.model_validate({
        "case_id": "case_1", "allocations_json": [{"ad_variant_id": "a1", "scope": {"scope_id": "s1"},
                                                      "allocation_usd": Decimal("1.2300")}],
        "unallocated_budget_usd": Decimal("98.7700"), "decision_metrics_json": [],
        "creative_recommendations_json": [], "comparisons_json": [], "evidence_refs_json": [], "rationale": "ok",
    })
    row = decision_to_output_row(decision)
    assert tuple(row) == OUTPUT_COLUMNS
    assert json.loads(row["allocations_json"])[0]["allocation_usd"] == 1.23
    assert '"allocation_usd":"1.2300"' not in row["allocations_json"]
    assert row["unallocated_budget_usd"] == "98.7700"


def test_independent_validator_checks_case_budget_eligibility_limits_and_provenance():
    from agent.decision_validator import validate_decision
    ctx = context(outcomes=[record(report_id="outcome-r1")],
                  secondary=[record(report_id="secondary-r1", numerator=1, denominator=25)],
                  req=request(question="Book one $25 complete block.", budget_usd=Decimal("25")))
    decision = CampaignDecision.model_validate({
        "case_id": "case_1", "allocations_json": [{"ad_variant_id": "a1", "scope": {"scope_id": "s1"},
                                                      "allocation_usd": "25"}],
        "unallocated_budget_usd": "0", "decision_metrics_json": [{
            "ad_variant_id": "a1", "scope": {"scope_id": "s1"},
            "primary": {"name": "cost_per_outcome", "value": 10, "unit": "USD", "status": "confirmed"},
            "secondary": {"name": "returns", "value": 4, "unit": "percent", "status": "confirmed",
                          "operator": "<=", "limit": 5, "meets_limit": True},
        }], "creative_recommendations_json": [], "comparisons_json": [], "evidence_refs_json": [
            {"source_id": "a1", "detail": "catalog ad"},
            {"source_id": "case_1:question", "detail": "Synthetic fixed reservation clause"},
            {"source_id": "outcome-r1", "detail": "outcomes"},
            {"source_id": "secondary-r1", "detail": "secondary"}], "rationale": "within cap",
    })
    assert validate_decision(decision, ctx) == []

    invalid = decision.model_copy(update={"case_id": "case_2", "unallocated_budget_usd": Decimal("1")})
    errors = validate_decision(invalid, ctx)
    assert any("does not match canonical" in error for error in errors)
    assert any("unallocated budget" in error for error in errors)

    ctx.ad_constraints = [SimpleNamespace(limit_id="synthetic-cap", scope_id="s1", ad_id="a1", max_spend_usd=Decimal("20"),
        reason="Synthetic approved spend cap", reported_on=date(2026, 1, 5), effective_on=date(2026, 1, 5),
        provenance=SimpleNamespace(source_db="ad_limits.sqlite", source_table="ad_limits", record_id="synthetic-cap",
            reported_on=date(2026, 1, 5), effective_on=date(2026, 1, 5)))]
    assert any("exceeds ApprovedSpendCap maximum" in error for error in validate_decision(decision, ctx))


def _simple_decision(ctx, allocations=None, *, metrics=None, refs=()):
    return CampaignDecision.model_validate({
        "case_id": ctx.request.case_id,
        "allocations_json": allocations or [],
        "unallocated_budget_usd": str(ctx.request.budget_usd - sum((Decimal(str(a["allocation_usd"])) for a in (allocations or [])), Decimal(0))),
        "decision_metrics_json": metrics or [], "creative_recommendations_json": [], "comparisons_json": [],
        "evidence_refs_json": [{"source_id": ref, "detail": "test"} for ref in refs], "rationale": "test",
    })


def test_duplicate_allocations_identical_or_different_amounts_are_rejected_but_distinct_pairs_pass():
    ctx = context()
    same = {"ad_variant_id": "a1", "scope": {"scope_id": "s1"}, "allocation_usd": "10"}
    for second in (same, {**same, "allocation_usd": "11"}):
        decision = _simple_decision(ctx, [same, second])
        assert any("duplicate allocation" in e for e in __import__("agent.decision_validator", fromlist=["validate_decision"]).validate_decision(decision, ctx))
    ctx.scopes.append(SimpleNamespace(scope_id="s2", eligible=True, scope_kind="eligible", max_spend_usd=Decimal("50")))
    distinct = [same, {"ad_variant_id": "a1", "scope": {"scope_id": "s2"}, "allocation_usd": "10"}]
    assert not any("duplicate allocation" in e for e in __import__("agent.decision_validator", fromlist=["validate_decision"]).validate_decision(_simple_decision(ctx, distinct), ctx))


def test_validator_blocks_peer_unknown_scope_bad_references_and_ununitized_capacity():
    from agent.decision_validator import validate_decision
    ctx = context()
    peer = SimpleNamespace(ad_id="peer1", allocation_candidate=False, campaign_id="peer", provenance=SimpleNamespace(record_id="peer1"))
    ctx.peer_ads = [peer]
    bad = _simple_decision(ctx, [{"ad_variant_id": "peer1", "scope": {"scope_id": "missing"}, "allocation_usd": "2"}], refs=("not-here",))
    errors = validate_decision(bad, ctx)
    assert any("non-campaign ad" in e for e in errors)
    assert any("non-eligible or unknown scope" in e for e in errors)
    assert any("absent from this case context" in e for e in errors)
    ctx.ad_constraints = [SimpleNamespace(scope_id="s1", ad_id="a1", max_spend_usd=None, remaining_capacity=3)]
    capacity = _simple_decision(ctx, [{"ad_variant_id": "a1", "scope": {"scope_id": "s1"}, "allocation_usd": "2"}])
    assert any("remaining_capacity has no documented unit" in e for e in validate_decision(capacity, ctx))


def test_amount_authorized_peer_placement_is_still_rejected(monkeypatch):
    from agent.amount_basis import AmountSemantics, RequestFixedReservation
    from agent.decision_validator import validate_decision
    import agent.decision_validator as validator_module

    ctx = context()
    ctx.peer_ads = [SimpleNamespace(ad_id="peer1", allocation_candidate=True,
        campaign_id="other_campaign", provenance=SimpleNamespace(record_id="peer1"))]
    basis = RequestFixedReservation(
        case_id=ctx.request.case_id, amount=Decimal("2"), currency="USD",
        semantics=AmountSemantics.FIXED, source_db="marketing_requests.csv",
        source_table="marketing_requests", source_id=ctx.request.case_id + ":question",
        source_text="SYNTHETIC TEST BASIS ONLY", reported_on=None, effective_on=None,
        applicable=True, conflict=False, provenance=(ctx.request.case_id + ":question",))
    monkeypatch.setattr(validator_module, "fixed_allocation_basis",
                        lambda _ctx, _ad, _scope, amount: (basis,) if amount == Decimal("2") else ())
    decision = _simple_decision(ctx, [{"ad_variant_id": "peer1", "scope": {"scope_id": "s1"},
                                       "allocation_usd": "2"}])
    errors = validate_decision(decision, ctx)
    assert any("non-campaign ad 'peer1'" in error for error in errors)


def test_validator_rejects_unreconciled_request_total_and_active_quote():
    from dataclasses import replace
    from agent.decision_validator import validate_decision
    with EvidenceStore(DATA) as store:
        original = build_evidence_context(store, "case_63")
    request_with_conflicting_total = original.request.model_copy(update={
        "question": original.request.question + " Where should the next $130 go?"})
    ctx = replace(original, request=request_with_conflicting_total)
    decision = _simple_decision(ctx, [{"ad_variant_id": "ad_28", "scope": {"scope_id": "scope_345"},
                                       "allocation_usd": "130"}])
    errors = validate_decision(decision, ctx)
    assert any("request-fixed reservation and signed quote conflict" in error
               for error in errors)


def test_confirmed_metric_without_pair_evidence_cannot_support_suitability():
    from agent.funding_policy import funding_policy_errors
    from agent.metrics import MetricResult
    ctx = context()
    primary = MetricResult("cost_per_outcome", Decimal("5"), "USD", "confirmed",
                           "Synthetic confirmed value with no source records", ())
    secondary = MetricResult("returns", Decimal("2"), "percent", "confirmed",
                             "Synthetic secondary value", (), "<=", Decimal("5"), True)
    errors = funding_policy_errors(ctx, "a1", "s1", primary, secondary, "model rationale")
    assert any("no allocation-specific primary outcome evidence" in error for error in errors)


def test_contribution_reference_alone_cannot_support_placement_suitability():
    from agent.funding_policy import funding_policy_errors
    from agent.metrics import MetricResult
    ctx = context()
    primary = MetricResult("cost_per_outcome", None, "USD", "unavailable",
                           "Only a synthetic financial term is available", ("finance-term-1",))
    secondary = MetricResult("returns", None, "percent", "unavailable", "No secondary evidence", ())
    errors = funding_policy_errors(ctx, "a1", "s1", primary, secondary,
                                   "Uncertainty disclosed; model says to proceed.")
    assert any("no allocation-specific primary outcome evidence" in error for error in errors)


@pytest.mark.parametrize("bad", [Decimal("-1"), Decimal("NaN"), Decimal("Infinity"), True])
def test_direct_validator_revalidates_model_construct_monetary_values(bad):
    from agent.decision_validator import validate_decision
    ctx = context()
    item = {"ad_variant_id": "a1", "scope": {"scope_id": "s1"}, "allocation_usd": bad}
    forged = CampaignDecision.model_construct(case_id="case_1", allocations=[item],
        unallocated_budget_usd=bad, decision_metrics=[], creative_recommendations=[], comparisons=[], evidence_refs=[], rationale="forged")
    errors = validate_decision(forged, ctx)
    assert any("independent schema validation" in e for e in errors)


def test_validator_rejects_fabricated_metric_and_wrong_scope_kind():
    from agent.decision_validator import validate_decision
    ctx = context(outcomes=[record(report_id="o1")], secondary=[record(report_id="s1", numerator=1, denominator=20)])
    refs = ("o1", "s1")
    metrics = [{"ad_variant_id": "a1", "scope": {"scope_id": "s1"},
        "primary": {"name": "cost_per_outcome", "value": 999, "unit": "USD", "status": "confirmed"},
        "secondary": {"name": "returns", "value": 5, "unit": "percent", "status": "confirmed", "operator": "<=", "limit": 5, "meets_limit": True}}]
    decision = _simple_decision(ctx, metrics=metrics, refs=refs)
    assert any("differs from deterministic value" in e for e in validate_decision(decision, ctx))
    ctx.scopes[0].scope_kind = "unassigned"
    assert any("non-eligible or unknown scope" in e for e in validate_decision(decision, ctx))


def test_question_hard_constraints_are_typed_provenanced_and_fail_closed():
    from agent.decision_validator import validate_decision
    from agent.hard_constraints import MinimumConfirmedOutcomes, parse_hard_constraints
    req = request(question="Require at least 10 confirmed outcomes before funding an unproven option.")
    ctx = context(req=req)
    parsed = parse_hard_constraints(req)
    assert isinstance(parsed[0], MinimumConfirmedOutcomes)
    assert parsed[0].source_id == "case_1:question" and "at least 10" in parsed[0].source_text
    decision = _simple_decision(ctx, [{"ad_variant_id": "a1", "scope": {"scope_id": "s1"}, "allocation_usd": "2"}])
    assert any("does not meet explicit minimum" in e for e in validate_decision(decision, ctx))
    req2 = request(question="Placement approval requires the signed artwork clearance before booking.")
    ctx2 = context(req=req2)
    assert any("cannot validate explicit question constraint safely" in e for e in validate_decision(_simple_decision(ctx2, [{"ad_variant_id": "a1", "scope": {"scope_id": "s1"}, "allocation_usd": "2"}]), ctx2))


def _minimum_context(counts, *, question="Require at least 9 confirmed outcomes before funding an unproven option."):
    req = request(case_id="case_43", question=question, budget_usd=Decimal("100"))
    ctx = context(req=req)
    ctx.campaign_ads = [SimpleNamespace(ad_id=ad_id, allocation_candidate=True, campaign_id=req.campaign_id,
                                       provenance=SimpleNamespace(record_id=ad_id)) for ad_id in counts]
    ctx.delivery = []
    ctx.outcomes = []
    for idx, (ad_id, count) in enumerate(counts.items(), 1):
        delivery_id = f"min-d{idx}"
        ctx.delivery.append(SimpleNamespace(delivery_id=delivery_id, ad_id=ad_id, scope_id="s1",
            ad_source="campaign", campaign_id=req.campaign_id, request_campaign_match=True,
            scope_eligible=True, delivery_date=date(2026, 1, 1), spend_usd=Decimal("10")))
        if count is not None:
            ctx.outcomes.append(record(report_id=f"min-r{idx}", delivery_id=delivery_id, count=count))
    return ctx


def _alloc(ad_ids):
    return [{"ad_variant_id": ad_id, "scope": {"scope_id": "s1"}, "allocation_usd": "1"} for ad_id in ad_ids]


def test_case43_minimum_outcome_rule_handles_no_allocations_without_exception():
    from agent.decision_validator import validate_decision
    ctx = _minimum_context({"a1": 0})
    assert validate_decision(_simple_decision(ctx), ctx) == []


def test_case43_minimum_outcome_checks_each_funded_placement_independently():
    from agent.decision_validator import validate_decision
    for counts, allocated, failures in (
        ({"a1": 9}, ["a1"], []),
        ({"a1": 8}, ["a1"], ["a1"]),
        ({"a1": 9, "a2": 10}, ["a1", "a2"], []),
        ({"a1": 8, "a2": 10}, ["a1", "a2"], ["a1"]),
        ({"a1": 10, "a2": 8}, ["a1", "a2"], ["a2"]),
    ):
        ctx = _minimum_context(counts)
        errors = validate_decision(_simple_decision(ctx, _alloc(allocated)), ctx)
        for ad_id in failures:
            assert any(f"{ad_id!r}/'s1'" in error and "case_43:question" in error for error in errors)
        for ad_id in set(allocated) - set(failures):
            assert not any(f"{ad_id!r}/'s1'" in error and "does not meet explicit minimum" in error for error in errors)


def test_case43_unallocated_unrelated_placement_is_not_checked_but_ambiguous_scope_fails_closed():
    from agent.decision_validator import validate_decision
    ctx = _minimum_context({"a1": 9, "a2": 0})
    assert not any("does not meet explicit minimum" in e for e in validate_decision(_simple_decision(ctx, _alloc(["a1"])), ctx))
    ambiguous = _minimum_context({"a1": 9}, question="Require at least 9 confirmed outcomes before funding this option.")
    errors = validate_decision(_simple_decision(ambiguous, _alloc(["a1"])), ambiguous)
    assert any("ambiguous placement scope" in e and "case_43:question" in e for e in errors)


CASE59_QUESTION = ("Use signed terms per ad. Use the signed contribution per qualifying order before incentives, "
                   "subtract the per-order incentive in this request.")


def _finance_limit(limit_id, ad_id, amount, *, scope="scope_340", reported=date(2026, 7, 23),
                   effective=date(2026, 7, 23), reason=None):
    reason = reason or (f"Signed account finance terms for this full $135 booking. Contribution is ${amount} per qualifying order, "
                        "after merchandise and fulfillment costs and before the per-order incentive. "
                        "Use these terms for this reservation only.")
    prov = SimpleNamespace(record_id=limit_id, source_db="ad_limits.sqlite", source_table="ad_limits")
    return SimpleNamespace(limit_id=limit_id, ad_id=ad_id, scope_id=scope, max_spend_usd=Decimal("135"),
        reason=reason, reported_on=reported, effective_on=effective, provenance=prov)


def test_case59_finance_terms_resolve_with_ad_scope_and_source_provenance():
    ctx = context(req=request(case_id="case_59", question=CASE59_QUESTION, as_of=date(2026, 7, 24),
                              budget_usd=Decimal("135"), incentive_cost_usd=Decimal("0.55")))
    ctx.ad_constraints = [_finance_limit("ad-limit_737", "ad_101", "9.20"),
                          _finance_limit("ad-limit_739", "ad_102", "6.30")]
    one = resolve_signed_contribution_term(ctx, "ad_101", "scope_340")
    two = resolve_signed_contribution_term(ctx, "ad_102", "scope_340")
    assert one.amount == Decimal("9.20") and one.source_id == "ad-limit_737"
    assert one.source_db == "ad_limits.sqlite" and one.source_table == "ad_limits" and one.scope_id == "scope_340"
    assert one.source_text.startswith("Signed account finance terms")
    assert two.amount == Decimal("6.30") and two.source_id == "ad-limit_739"
    assert supported_contribution_terms(ctx, "ad_101", "scope_340") == (Decimal("9.20"), Decimal("0.55"))


def test_case59_actual_read_only_dataset_terms_match_audited_limits():
    ctx = build_evidence_context(EvidenceStore(DATA), "case_59")
    one = resolve_signed_contribution_term(ctx, "ad_101", "scope_340")
    two = resolve_signed_contribution_term(ctx, "ad_102", "scope_340")
    assert (one.amount, one.source_id) == (Decimal("9.20"), "ad-limit_737")
    assert (two.amount, two.source_id) == (Decimal("6.30"), "ad-limit_739")
    assert one.reported_on == one.effective_on == date(2026, 7, 23)
    assert supported_contribution_terms(ctx, "ad_101", "scope_340") == (Decimal("9.20"), Decimal("0.55"))
    net_value = calculate_case_net_value(ctx, "ad_101", "scope_340", reservation_usd=Decimal("135"))
    assert net_value.value is None and net_value.status == "unavailable"
    assert "ad-limit_737" in net_value.evidence_refs


def test_case59_finance_term_date_filters_conflicts_and_unsupported_formats_fail_closed():
    ctx = context(req=request(case_id="case_59", question=CASE59_QUESTION, as_of=date(2026, 7, 24),
                              budget_usd=Decimal("135"), incentive_cost_usd=Decimal("0.55")))
    future = _finance_limit("future", "ad_101", "11.45", reported=date(2026, 7, 25), effective=date(2026, 7, 25))
    expired = _finance_limit("expired", "ad_101", "8.00", reported=date(2026, 7, 23), effective=date(2026, 7, 25))
    assert resolve_signed_contribution_term(SimpleNamespace(request=ctx.request, ad_constraints=[future, expired]), "ad_101", "scope_340") is None
    current = _finance_limit("ad-limit_737", "ad_101", "9.20")
    conflict = _finance_limit("conflict", "ad_101", "10.00")
    assert isinstance(resolve_signed_contribution_term(SimpleNamespace(request=ctx.request, ad_constraints=[current, conflict]), "ad_101", "scope_340"), SignedContributionConflict)
    unsupported = _finance_limit("weak", "ad_101", "9.20", reason="Contribution probably around $9.20 per sale; approved amount $135.")
    assert resolve_signed_contribution_term(SimpleNamespace(request=ctx.request, ad_constraints=[unsupported]), "ad_101", "scope_340") is None
    negative = _finance_limit("negative", "ad_101", "9.20", reason=(
        "Signed account finance terms for this full $135 booking. Contribution is -$3.50 per qualifying order, "
        "after merchandise and fulfillment costs and before the per-order incentive. Use these terms for this reservation only."))
    assert resolve_signed_contribution_term(SimpleNamespace(request=ctx.request, ad_constraints=[negative]), "ad_101", "scope_340").amount == Decimal("-3.50")


def test_shared_cap_uses_latest_effective_question_value_and_comparison_minimum():
    from agent.decision_validator import validate_decision
    from agent.hard_constraints import MinimumTestSpend, SharedAdCap, parse_hard_constraints
    req = request(as_of=date(2026, 10, 6), budget_usd=Decimal("125"), question=(
        "The shared cap covers ad_1 and ad_2 together. The shared cap published and effective on 2026-09-29 was $133. "
        "The shared cap published and effective on 2026-10-05 is $110. "
        "A useful comparison requires at least $25 of media per arm plus a one-time $6 setup fee."))
    ctx = context(req=req)
    rules = parse_hard_constraints(req)
    assert any(isinstance(rule, SharedAdCap) and rule.maximum_usd == "110" for rule in rules)
    assert any(isinstance(rule, MinimumTestSpend) and rule.setup_fee_usd == "6" for rule in rules)
    ads = [{"ad_variant_id": "ad_1", "scope": {"scope_id": "s1"}, "allocation_usd": "60"},
           {"ad_variant_id": "ad_2", "scope": {"scope_id": "s1"}, "allocation_usd": "55"}]
    ctx.campaign_ads = [SimpleNamespace(ad_id="ad_1", allocation_candidate=True, campaign_id=req.campaign_id, provenance=SimpleNamespace(record_id="ad_1")),
                        SimpleNamespace(ad_id="ad_2", allocation_candidate=True, campaign_id=req.campaign_id, provenance=SimpleNamespace(record_id="ad_2"))]
    assert any("shared cap" in e for e in validate_decision(_simple_decision(ctx, ads), ctx))


def test_required_rollout_markets_must_resolve_and_receive_allocations():
    from agent.decision_validator import validate_decision
    req = request(question="Use the mature evidence to fund the approved rollout placements in Los Angeles and Orange County up to their applicable caps.")
    ctx = context(req=req)
    ctx.scopes = [SimpleNamespace(scope_id="s1", eligible=True, scope_kind="eligible", max_spend_usd=Decimal("50"), region="Los Angeles", country="United States"),
                  SimpleNamespace(scope_id="s2", eligible=True, scope_kind="eligible", max_spend_usd=Decimal("50"), region="Orange County", country="United States")]
    decision = _simple_decision(ctx, [{"ad_variant_id": "a1", "scope": {"scope_id": "s1"}, "allocation_usd": "10"}])
    assert any("omits explicit required market 'Orange County'" in e for e in validate_decision(decision, ctx))


def test_signed_net_value_terms_respect_effective_date_and_outcome_value_is_not_assumed_contribution():
    from agent.hard_constraints import parse_effective_signed_contributions
    q = "Signed contribution terms published and effective on 2026-01-06 are $10 per qualifying unit for ad_1."
    assert parse_effective_signed_contributions(q, date(2026, 1, 5)) == ()
    parsed = parse_effective_signed_contributions(q, date(2026, 1, 6), source_id="case_1:question")
    assert parsed[0].ad_id == "ad_1" and parsed[0].amount == Decimal("10")
    assert parsed[0].effective_on == date(2026, 1, 6) and parsed[0].source_id == "case_1:question"
    ctx = context(req=request(question="Net value review.", outcome_value_usd=Decimal("99")))
    assert supported_contribution_terms(ctx, "ad_1") == (None, None)
    future = context(req=request(question="Signed contribution terms published and effective on 2026-01-06 are $10 per qualifying unit for ad_1.", as_of=date(2026, 1, 5)))
    assert supported_contribution_terms(future, "ad_1") == (None, None)
    with pytest.raises(ValidationError):
        DecisionMetric(name="x", value=Decimal("NaN"), unit="USD", status="confirmed")


def test_question_contribution_parser_preserves_conflicts_duplicates_ads_scopes_and_signs():
    from agent.hard_constraints import parse_effective_signed_contributions
    base = "Signed contribution terms published and effective on 2026-01-06 are {}."
    def resolve(body, ad="ad_1", scope=None):
        req = request(question=base.format(body), as_of=date(2026, 1, 7))
        return resolve_signed_contribution_term(context(req=req), ad, scope)

    conflicting = resolve("$10 per qualifying unit for ad_1 and $12 for ad_1")
    assert isinstance(conflicting, SignedContributionConflict)
    assert {term.amount for term in conflicting.terms} == {Decimal("10"), Decimal("12")}
    assert len({term.source_text for term in conflicting.terms}) == 2
    conflicting_ctx = context(req=request(
        question=base.format("$10 per qualifying unit for ad_1 and $12 for ad_1"),
        as_of=date(2026, 1, 7)))
    assert supported_contribution_terms(conflicting_ctx, "ad_1") == (None, None)
    conflict_metric = calculate_case_net_value(conflicting_ctx, "ad_1", "s1")
    assert conflict_metric.value is None and conflict_metric.status == "unavailable"
    assert "conflicting signed contribution values" in conflict_metric.explanation
    assert "10 per qualifying unit for ad_1" in conflict_metric.explanation
    assert "12 for ad_1" in conflict_metric.explanation

    repeated_question = base.format("$10 per qualifying unit for ad_1 and $10 for ad_1")
    repeated = resolve_signed_contribution_term(context(req=request(question=repeated_question,
        as_of=date(2026, 1, 7))), "ad_1")
    assert repeated.amount == Decimal("10")
    assert len(repeated.supporting_sources) == 2

    per_ad = base.format("$10 per qualifying unit for ad_1 and $12 for ad_2")
    req = request(question=per_ad, as_of=date(2026, 1, 7))
    ctx = context(req=req)
    assert resolve_signed_contribution_term(ctx, "ad_1").amount == Decimal("10")
    assert resolve_signed_contribution_term(ctx, "ad_2").amount == Decimal("12")

    req = request(question="Use the signed contribution term for each placement.",
                  as_of=date(2026, 1, 7), budget_usd=Decimal("135"))
    ctx = context(req=req)
    ctx.ad_constraints = [_finance_limit("limit-s1", "ad_1", "10", scope="scope_1",
                                         reported=date(2026, 1, 6), effective=date(2026, 1, 6)),
                          _finance_limit("limit-s2", "ad_1", "12", scope="scope_2",
                                         reported=date(2026, 1, 6), effective=date(2026, 1, 6))]
    assert resolve_signed_contribution_term(ctx, "ad_1", "scope_1").amount == Decimal("10")
    assert resolve_signed_contribution_term(ctx, "ad_1", "scope_2").amount == Decimal("12")
    assert isinstance(resolve_signed_contribution_term(ctx, "ad_1"), SignedContributionConflict)

    signed = base.format("$10 per qualifying unit for ad_1 and -$3.50 for ad_2")
    req = request(question=signed, as_of=date(2026, 1, 7))
    ctx = context(req=req)
    assert resolve_signed_contribution_term(ctx, "ad_1").amount == Decimal("10")
    assert resolve_signed_contribution_term(ctx, "ad_2").amount == Decimal("-3.50")
    assert parse_effective_signed_contributions("No supported signed schedule.", date(2026, 1, 7)) == ()

    repeated_clause = ("Signed contribution terms published and effective on 2026-01-06 are $10 per qualifying unit for ad_1. "
                       "Signed contribution terms published and effective on 2026-01-06 are $10 per qualifying unit for ad_1.")
    raw_terms = parse_effective_signed_contributions(repeated_clause, date(2026, 1, 7), source_id="case_1:question")
    assert len(raw_terms) == 2  # Extraction preserves both references before resolution.
    resolved = resolve_signed_contribution_term(context(req=request(question=repeated_clause,
        as_of=date(2026, 1, 7))), "ad_1")
    assert resolved.amount == Decimal("10") and len(resolved.supporting_sources) == 1

    repeated_conflict = ("Signed contribution terms published and effective on 2026-01-06 are $10 per qualifying unit for ad_1. "
                         "Signed contribution terms published and effective on 2026-01-06 are $12 per qualifying unit for ad_1.")
    raw_conflict = parse_effective_signed_contributions(repeated_conflict, date(2026, 1, 7), source_id="case_1:question")
    assert len(raw_conflict) == 2 and {term.amount for term in raw_conflict} == {Decimal("10"), Decimal("12")}
    assert isinstance(resolve_signed_contribution_term(context(req=request(question=repeated_conflict,
        as_of=date(2026, 1, 7))), "ad_1"), SignedContributionConflict)


def _actual_question(case_id):
    with EvidenceStore(DATA) as store:
        return store.request(case_id)


def test_actual_case59_and_case63_placement_constraints_are_typed_and_provenanced():
    from agent.hard_constraints import MaxActivationBlocks, MaxSelectedCampaignAds, parse_hard_constraints
    req59 = _actual_question("case_59")
    req63 = _actual_question("case_63")
    rule59 = [r for r in parse_hard_constraints(req59) if isinstance(r, MaxSelectedCampaignAds)]
    rule63 = [r for r in parse_hard_constraints(req63) if isinstance(r, MaxActivationBlocks)]
    assert len(rule59) == len(rule63) == 1
    assert rule59[0].maximum == rule63[0].maximum == 1
    assert "Use at most one" in rule59[0].source_text
    assert "Book at most one complete block" in rule63[0].source_text
    assert rule59[0].source_id == "case_59:question" and rule63[0].source_id == "case_63:question"

    with EvidenceStore(DATA) as store:
        ctx63 = build_evidence_context(store, "case_63")
    from agent.decision_validator import validate_decision
    assert not validate_decision(_simple_decision(ctx63), ctx63)  # no block selected is within an at-most-one limit
    one_block = _simple_decision(ctx63, [{"ad_variant_id":"ad_28","scope":{"scope_id":"scope_345"},"allocation_usd":"131"}])
    assert not any("activation quote violation" in error for error in validate_decision(one_block, ctx63))
    second_quote = _simple_decision(ctx63, [{"ad_variant_id":"ad_29","scope":{"scope_id":"scope_345"},"allocation_usd":"62"}])
    assert not any("activation quote violation" in error for error in validate_decision(second_quote, ctx63))
    for amount in ("10", "130.99"):
        partial = _simple_decision(ctx63, [{"ad_variant_id":"ad_28","scope":{"scope_id":"scope_345"},"allocation_usd":amount}])
        errors = validate_decision(partial, ctx63)
        assert any("case_63" in e and "case_63:question" in e and "ad_28/scope_345" in e
                   and f"proposed ${amount}" in e and "required signed amount $131" in e for e in errors)
    two_blocks = _simple_decision(ctx63, [
        {"ad_variant_id":"ad_28","scope":{"scope_id":"scope_345"},"allocation_usd":"131"},
        {"ad_variant_id":"ad_29","scope":{"scope_id":"scope_345"},"allocation_usd":"14"}])
    errors = validate_decision(two_blocks, ctx63)
    assert any("case_63" in e and "MaxActivationBlocks" in e and "actual count 2" in e
               and "permitted count 1" in e and "Book at most one complete block" in e for e in errors)
    wrong_scope = _simple_decision(ctx63, [{"ad_variant_id":"ad_28","scope":{"scope_id":"scope_346"},"allocation_usd":"131"}])
    assert any("ad_28/scope_346" in e and "required signed amount $131 for scope_345" in e
               for e in validate_decision(wrong_scope, ctx63))
    arbitrary = _simple_decision(ctx63, [{"ad_variant_id":"ad_30","scope":{"scope_id":"scope_345"},"allocation_usd":"20"}])
    assert any("ad_30/scope_345" in e and "no applicable signed quote" in e
               for e in validate_decision(arbitrary, ctx63))
    # An earlier quote explicitly marked superseded is not usable on its own.
    provisional_only = __import__("dataclasses").replace(ctx63,
        ad_constraints=tuple(c for c in ctx63.ad_constraints if c.limit_id == "ad-limit_708"))
    stale = _simple_decision(provisional_only, [{"ad_variant_id":"ad_28","scope":{"scope_id":"scope_345"},"allocation_usd":"137"}])
    assert any("status superseded" in e and "required signed amount $137" in e
               for e in validate_decision(stale, provisional_only))
    future_quote = __import__("dataclasses").replace(ctx63, ad_constraints=tuple(
        c.model_copy(update={"reported_on":date(2026, 3, 14), "effective_on":date(2026, 3, 14)})
        if c.limit_id == "ad-limit_707" else c for c in ctx63.ad_constraints if c.limit_id != "ad-limit_709"))
    after_cutoff = _simple_decision(future_quote, [{"ad_variant_id":"ad_28","scope":{"scope_id":"scope_345"},"allocation_usd":"131"}])
    assert any("ad_28/scope_345" in e and "no applicable signed quote" in e
               for e in validate_decision(after_cutoff, future_quote))


@pytest.mark.parametrize("case_id", [
    "case_63", "case_54", "case_197", "case_247", "case_307",
    "case_308", "case_440", "case_477", "case_520", "case_586",
])
def test_all_signed_block_requests_enforce_source_quotes_and_cutoffs(case_id):
    from dataclasses import replace
    from agent.decision_validator import validate_decision
    from agent.hard_constraints import (MaxActivationBlocks, MaxFundedPlacements,
                                        resolve_signed_activation_quotes)

    with EvidenceStore(DATA) as store:
        ctx = build_evidence_context(store, case_id)
    typed = [item for item in __import__("agent.hard_constraints", fromlist=["parse_hard_constraints"])
             .parse_hard_constraints(ctx.request)
             if isinstance(item, (MaxActivationBlocks, MaxFundedPlacements))
             and "Book at most" in item.source_text]
    assert typed
    quotes = resolve_signed_activation_quotes(ctx)
    request_clause = quotes[0].request_clause
    assert request_clause in typed[0].source_text
    active = [q for q in quotes if q.status == "signed" and q.reported_on <= ctx.request.as_of
              and q.effective_on <= ctx.request.as_of]
    old = [q for q in quotes if q.status in ("provisional", "superseded")]
    assert len(active) >= 2, (case_id, quotes)
    assert all(q.case_id == case_id and q.source_db == "ad_limits.sqlite" and q.source_table == "ad_limits"
               and q.request_clause == request_clause and q.partial_funding_prohibited
               and q.alternative_group == f"{case_id}:signed-block-alternatives" for q in quotes)
    assert old and all(q.status == "superseded" for q in old)

    def decision(allocations):
        total = sum((Decimal(str(row["allocation_usd"])) for row in allocations), Decimal(0))
        # Keeping unallocated at zero allows over-budget adversarial alternatives
        # to reach the independent placement-count checks as well.
        return CampaignDecision.model_validate({
            "case_id": case_id, "allocations_json": allocations,
            "unallocated_budget_usd": str(max(Decimal(0), ctx.request.budget_usd - total)),
            "decision_metrics_json": [], "creative_recommendations_json": [],
            "comparisons_json": [], "evidence_refs_json": [], "rationale": "test",
        })

    def allocation(q, amount=None):
        return {"ad_variant_id": q.ad_id, "scope": {"scope_id": q.scope_id},
                "allocation_usd": str(q.amount_usd if amount is None else amount)}

    assert not validate_decision(decision([]), ctx)  # abstention remains valid
    chosen = active[0]
    assert not any("activation quote violation" in error for error in validate_decision(decision([allocation(chosen)]), ctx))
    for proposed in (chosen.amount_usd - Decimal("1"), chosen.amount_usd + Decimal("1")):
        errors = validate_decision(decision([allocation(chosen, proposed)]), ctx)
        assert any("activation quote violation" in error and request_clause in error
                   and chosen.ad_id in error and chosen.scope_id in error
                   and str(proposed) in error and str(chosen.amount_usd) in error for error in errors), errors

    unquoted_ad = next(ad.ad_id for ad in ctx.campaign_ads
                       if ad.allocation_candidate and ad.ad_id not in {q.ad_id for q in active})
    errors = validate_decision(decision([{"ad_variant_id": unquoted_ad,
        "scope": {"scope_id": chosen.scope_id}, "allocation_usd": "1"}]), ctx)
    assert any("no applicable signed quote" in error and unquoted_ad in error for error in errors)
    wrong_scope = next(s.scope_id for s in ctx.scopes if s.scope_id != chosen.scope_id)
    errors = validate_decision(decision([{"ad_variant_id": chosen.ad_id,
        "scope": {"scope_id": wrong_scope}, "allocation_usd": str(chosen.amount_usd)}]), ctx)
    assert any("activation quote violation" in error and wrong_scope in error for error in errors)

    empty_limits = replace(ctx, ad_constraints=())
    errors = validate_decision(decision([allocation(chosen)]), empty_limits)
    assert any("no applicable signed quote" in error for error in errors)

    for field in ("reported_on", "effective_on"):
        future_limits = tuple(limit.model_copy(update={field: ctx.request.as_of.fromordinal(ctx.request.as_of.toordinal() + 1)})
                              if limit.limit_id == chosen.source_id else limit for limit in ctx.ad_constraints)
        future_ctx = replace(ctx, ad_constraints=future_limits)
        errors = validate_decision(decision([allocation(chosen)]), future_ctx)
        assert any("no applicable signed quote by cutoff" in error for error in errors), (case_id, field, errors)

    old_quote = next(q for q in old if q.ad_id == chosen.ad_id and q.scope_id == chosen.scope_id)
    only_old = replace(ctx, ad_constraints=tuple(limit for limit in ctx.ad_constraints
        if limit.limit_id == old_quote.source_id))
    errors = validate_decision(decision([allocation(old_quote)]), only_old)
    assert any("status superseded" in error for error in errors), (case_id, errors)

    both = decision([allocation(active[0]), allocation(active[1])])
    errors = validate_decision(both, ctx)
    assert any("MaxActivationBlocks" in error or "MaxFundedPlacements" in error
               for error in errors), (case_id, errors)


def test_signed_block_resolution_does_not_silently_choose_conflicting_current_quotes():
    from dataclasses import replace
    from agent.decision_validator import validate_decision
    from agent.hard_constraints import resolve_signed_activation_quotes
    with EvidenceStore(DATA) as store:
        ctx = build_evidence_context(store, "case_54")
    original = next(q for q in resolve_signed_activation_quotes(ctx) if q.status == "signed")
    source = next(c for c in ctx.ad_constraints if c.limit_id == original.source_id)
    duplicate = source.model_copy(update={
        "limit_id": "synthetic-conflict",
        "max_spend_usd": source.max_spend_usd + Decimal("1"),
        "reason": source.reason.replace(f"${original.amount_usd}", f"${original.amount_usd + Decimal('1')}"),
        "provenance": source.provenance.model_copy(update={"record_id": "synthetic-conflict"}),
    })
    conflicting = replace(ctx, ad_constraints=ctx.ad_constraints + (duplicate,))
    choice = {"ad_variant_id": original.ad_id, "scope": {"scope_id": original.scope_id},
              "allocation_usd": str(original.amount_usd)}
    errors = validate_decision(_simple_decision(conflicting, [choice]), conflicting)
    assert any("signed-block quote is ambiguous" in error and "synthetic-conflict" in error
               for error in errors)


def test_signed_block_resolver_does_not_promote_unrelated_limit_amounts():
    from agent.hard_constraints import resolve_signed_activation_quotes
    with EvidenceStore(DATA) as store:
        unrelated = build_evidence_context(store, "case_145")
    assert unrelated.ad_constraints  # case has ad limits, but no signed-block instruction
    assert resolve_signed_activation_quotes(unrelated) == ()


def test_explicit_one_slot_and_one_version_requests_are_recognized_without_counting_unit_language():
    from agent.hard_constraints import MaxFundedPlacements, MaxSelectedCampaignAds, parse_hard_constraints
    for case_id in ("case_236", "case_241", "case_536"):
        req = _actual_question(case_id)
        rules = [r for r in parse_hard_constraints(req) if isinstance(r, MaxFundedPlacements)]
        assert len(rules) == 1, (case_id, rules)
        assert rules[0].maximum == 1 and rules[0].source_id == f"{case_id}:question"
    for case_id in ("case_86", "case_126", "case_219", "case_391", "case_397", "case_412", "case_435"):
        req = _actual_question(case_id)
        rules = [r for r in parse_hard_constraints(req) if isinstance(r, MaxSelectedCampaignAds)]
        assert len(rules) == 1, (case_id, rules)
        assert rules[0].maximum == 1 and rules[0].source_id == f"{case_id}:question"
    for case_id in ("case_93", "case_43"):
        req = _actual_question(case_id)
        assert not any(isinstance(r, (MaxFundedPlacements, MaxSelectedCampaignAds))
                       for r in parse_hard_constraints(req))


def test_descriptive_inventory_is_not_a_funded_placement_limit():
    from agent.hard_constraints import MaxFundedPlacements, MaxSelectedCampaignAds, parse_hard_constraints
    for case_id in ("case_59", "case_71", "case_78", "case_192", "case_588"):
        req = _actual_question(case_id)
        constraints = parse_hard_constraints(req)
        assert not any(isinstance(r, MaxFundedPlacements) for r in constraints), (case_id, constraints)
    case59 = parse_hard_constraints(_actual_question("case_59"))
    selected = [r for r in case59 if isinstance(r, MaxSelectedCampaignAds)]
    assert len(selected) == 1 and selected[0].maximum == 1  # explicit full-budget alternatives


def test_case59_incentive_retains_canonical_request_field_provenance():
    from agent.metrics import resolve_explicit_incentive_source, calculate_case_net_value
    with EvidenceStore(DATA) as store:
        ctx = build_evidence_context(store, "case_59")
    source = resolve_explicit_incentive_source(ctx)
    assert source is not None
    assert (source.source_id, source.source_db, source.source_table, source.source_field, source.value) == (
        "case_59", "marketing_requests.csv", "marketing_requests", "incentive_cost_usd", Decimal("0.55"))
    metric = calculate_case_net_value(ctx, "ad_101", "scope_340")
    assert metric.value is None  # unknown outcome settlement remains unavailable
    assert "case_59" in metric.evidence_refs and "ad-limit_737" in metric.evidence_refs


def test_placement_limit_validator_counts_funded_units_and_emits_actionable_errors():
    from agent.decision_validator import validate_decision
    from agent.hard_constraints import MaxFundedPlacements
    req = _actual_question("case_59")
    ctx = context(req=req)
    second = SimpleNamespace(scope_id="s2", eligible=True, scope_kind="eligible", max_spend_usd=Decimal("50"))
    ctx.scopes.append(second)
    ctx.campaign_ads = [SimpleNamespace(ad_id=ad_id, allocation_candidate=True, campaign_id=req.campaign_id,
        provenance=SimpleNamespace(record_id=ad_id)) for ad_id in ("a1", "a2")]
    one = _simple_decision(ctx, [{"ad_variant_id":"a1","scope":{"scope_id":"s1"},"allocation_usd":"10"}])
    assert not any("MaxSelectedCampaignAds" in e for e in validate_decision(one, ctx))
    two_ads = _simple_decision(ctx, [
        {"ad_variant_id":"a1","scope":{"scope_id":"s1"},"allocation_usd":"10"},
        {"ad_variant_id":"a2","scope":{"scope_id":"s1"},"allocation_usd":"10"}])
    errors = validate_decision(two_ads, ctx)
    assert any("case_59" in e and "MaxSelectedCampaignAds" in e and "actual count 2" in e
               and "permitted count 1" in e and "Use at most one" in e for e in errors)
    one_plus_zero = _simple_decision(ctx, [
        {"ad_variant_id":"a1","scope":{"scope_id":"s1"},"allocation_usd":"10"},
        {"ad_variant_id":"a2","scope":{"scope_id":"s1"},"allocation_usd":"0"}])
    assert not any("MaxSelectedCampaignAds" in e for e in validate_decision(one_plus_zero, ctx))
    same_ad_two_scopes = _simple_decision(ctx, [
        {"ad_variant_id":"a1","scope":{"scope_id":"s1"},"allocation_usd":"10"},
        {"ad_variant_id":"a1","scope":{"scope_id":"s2"},"allocation_usd":"10"}])
    assert not any("MaxSelectedCampaignAds" in e for e in validate_decision(same_ad_two_scopes, ctx))

    placement_req = request(question="Book at most one complete block at its signed amount. No partial blocks.")
    placement_ctx = context(req=placement_req)
    placement_ctx.scopes.append(second)
    placement_ctx.ad_constraints = []
    two_scopes = _simple_decision(placement_ctx, [
        {"ad_variant_id":"a1","scope":{"scope_id":"s1"},"allocation_usd":"10"},
        {"ad_variant_id":"a1","scope":{"scope_id":"s2"},"allocation_usd":"10"}])
    placement_errors = validate_decision(two_scopes, placement_ctx)
    assert any("case_1" in e and "MaxFundedPlacements" in e and "actual count 2" in e and "permitted count 1" in e
               and "Book at most one complete block" in e and "request: case_1:question" in e
               for e in placement_errors)


def test_ambiguous_unrelated_and_conflicting_placement_clauses_fail_safely():
    from agent.decision_validator import validate_decision
    from agent.hard_constraints import (ConflictingPlacementLimits, MaxActivationBlocks, MaxFundedPlacements,
                                        MaxSelectedCampaignAds, UnsupportedHardConstraint, parse_hard_constraints)
    ambiguous = request(question="Use at most one booking.")
    assert any(isinstance(r, UnsupportedHardConstraint) for r in parse_hard_constraints(ambiguous))
    ambiguous_ctx = context(req=ambiguous)
    ambiguous_errors = validate_decision(_simple_decision(ambiguous_ctx), ambiguous_ctx)
    assert any("case_1" in e and "Use at most one booking" in e and "request: case_1:question" in e
               for e in ambiguous_errors)
    unrelated = _actual_question("case_43")
    assert not any(isinstance(r, (MaxFundedPlacements, MaxActivationBlocks, MaxSelectedCampaignAds,
                                  ConflictingPlacementLimits)) for r in parse_hard_constraints(unrelated))
    conflict_req = request(question=("Book at most one complete block at its signed amount. No partial blocks. "
                                    "Book at most two complete blocks at its signed amount. No partial blocks."))
    rules = parse_hard_constraints(conflict_req)
    assert any(isinstance(r, ConflictingPlacementLimits) and r.limits == (1, 2) for r in rules)
    ctx = context(req=conflict_req)
    errors = validate_decision(_simple_decision(ctx), ctx)
    assert any("conflicting MaxFundedPlacements" in e and "actual count 0" in e
               and "permitted counts (1, 2)" in e and "case_1:question" in e for e in errors)


def test_unknown_settlement_and_already_included_returns_do_not_create_or_double_subtract_value():
    q = "Signed contribution terms published and effective on 2026-01-01 are $10 per qualifying unit for ad_1. These amounts already reflect returns and offer credits."
    ctx = context(req=request(question=q, objective="net_value", incentive_cost_usd=Decimal("2")), outcomes=[record(status="unknown")])
    assert supported_contribution_terms(ctx, "ad_1") == (Decimal("10"), None)
    assert calculate_case_net_value(ctx, "a1", "s1").value is None


def test_case88_signed_clearance_is_a_cutoff_scoped_spend_cap_not_a_fixed_price():
    from dataclasses import replace
    from agent.decision_validator import validate_decision
    from agent.hard_constraints import resolve_signed_spend_caps

    with EvidenceStore(DATA) as store:
        ctx = build_evidence_context(store, "case_88")
    assert ctx.request.question == (
        "Approve the next IKEA bookings in New York City and Chicago, then tell us whether the balance can buy "
        "the model-check opening test in New York City. Use the current signed quote, with the setup and settlement "
        "included, and give the decision if the January 31 result deadline cannot be met. Only confirmed fulfilled "
        "requests for eligible dresser models count.")
    caps = resolve_signed_spend_caps(ctx)
    signed = [cap for cap in caps if cap.status == "signed"]
    provisional = [cap for cap in caps if cap.status == "provisional"]
    assert len(signed) == len(provisional) == 1
    cap = signed[0]
    assert (cap.case_id, cap.ad_id, cap.scope_id, cap.source_id) == (
        "case_88", "ad_01", "scope_289", "ad-limit_13")
    assert cap.maximum_usd == next(c.max_spend_usd for c in ctx.ad_constraints if c.limit_id == "ad-limit_13")
    assert cap.source_db == "ad_limits.sqlite" and cap.source_table == "ad_limits"
    assert cap.reported_on == cap.effective_on == date(2026, 1, 26)
    assert provisional[0].source_id == "ad-limit_12"
    assert "experiment readout setup is $6 once" in cap.source_text
    assert "Allow two days after delivery" in cap.source_text
    assert "No partial" not in cap.source_text
    assert all(c.limit_id != "ad-limit_14" for c in ctx.ad_constraints)  # future revision is excluded upstream

    quote_clause = "Use the current signed quote, with the setup and settlement included"
    empty = _simple_decision(ctx)
    assert not validate_decision(empty, ctx)  # abstention remains valid

    def allocation(ad_id="ad_01", scope_id="scope_289", amount="10"):
        return {"ad_variant_id": ad_id, "scope": {"scope_id": scope_id}, "allocation_usd": str(amount)}

    # A sub-cap allocation and the exact cap are allowed: this is not a fixed-price,
    # indivisible booking. The setup and two-day reporting interval are not added
    # to the spend ceiling as extra dollars.
    assert not any("exceeds signed spend cap" in error for error in validate_decision(
        _simple_decision(ctx, [allocation(amount=cap.maximum_usd / 2)]), ctx))
    assert not any("exceeds signed spend cap" in error for error in validate_decision(
        _simple_decision(ctx, [allocation(amount=cap.maximum_usd)]), ctx))
    too_much = validate_decision(_simple_decision(ctx, [allocation(amount=cap.maximum_usd + 1)]), ctx)
    assert any("exceeds signed spend cap" in error and "ad-limit_13" in error
               and quote_clause in error for error in too_much), too_much

    # The quoted cap is bound to ad_01/scope_289; it is not copied to another
    # campaign ad in New York or to the same ad's Chicago placement.
    assert not any("signed spend cap" in error for error in validate_decision(
        _simple_decision(ctx, [allocation("ad_02", "scope_289", "98")]), ctx))
    assert not any("signed spend cap" in error for error in validate_decision(
        _simple_decision(ctx, [allocation("ad_01", "scope_290", "60")]), ctx))

    # If the current signed record is absent, the older provisional clearance
    # cannot authorize an amount it alone would have allowed.
    no_signed = replace(ctx, ad_constraints=tuple(c for c in ctx.ad_constraints if c.limit_id != "ad-limit_13"))
    missing = validate_decision(_simple_decision(no_signed, [allocation(amount="85")]), no_signed)
    assert any("no applicable current signed spend clearance" in error and "ad-limit_12 status provisional" in error
               for error in missing), missing
    no_quote_records = replace(ctx, ad_constraints=())
    missing_all = validate_decision(_simple_decision(no_quote_records, [allocation(amount="10")]), no_quote_records)
    assert any("no applicable ad/scope quote records are available" in error for error in missing_all)

    for field in ("reported_on", "effective_on"):
        changed = tuple(c.model_copy(update={field: date(2026, 1, 28)}) if c.limit_id == "ad-limit_13" else c
                        for c in ctx.ad_constraints)
        future_ctx = replace(ctx, ad_constraints=changed)
        errors = validate_decision(_simple_decision(future_ctx, [allocation(amount="80")]), future_ctx)
        assert any("no applicable current signed spend clearance" in error and quote_clause in error
                   for error in errors), (field, errors)

    # There is no superseded case_88 quote record. Provisional evidence is not
    # mislabeled as superseded or accepted as the current signed clearance.
    assert all(cap.status != "superseded" for cap in caps)

    limitations = (CODE / "agent" / "VALIDATION_LIMITATIONS.md").read_text(encoding="utf-8")
    assert "Case 88's" in limitations and "not a fixed booking price" in limitations
    assert "`EvidenceStore.get_ad_constraints()` first" in limitations
    resolver_doc = resolve_signed_spend_caps.__doc__ or ""
    assert "prefilters" in resolver_doc

