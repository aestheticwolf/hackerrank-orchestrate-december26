from __future__ import annotations

from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))

from agent.amount_basis import (AdditionalSpendAuthorization, ApprovedSpendCap,
                                RequestFixedReservation, SignedActivationQuote,
                                TestCost, TestMinimum, calculate_test_cost,
                                fixed_allocation_basis, resolve_amount_bases,
                                resolve_limit_amounts, resolve_request_reservations,
                                resolve_signed_quotes, rollout_amount_conflicts,
                                resolve_test_costs)
from agent.evidence_context import build_evidence_context
from evidence import EvidenceStore


def test_amount_bases_distinguish_fixed_booking_authorization_cap_and_test_price():
    with EvidenceStore(ROOT / "dataset", request_source=ROOT / "dataset" / "sample_marketing_requests.csv") as sample_store:
        case01 = build_evidence_context(sample_store, "case_01")
        case16 = build_evidence_context(sample_store, "case_16")
        case26 = build_evidence_context(sample_store, "case_26")
        case35 = build_evidence_context(sample_store, "case_35")
    with EvidenceStore(ROOT / "dataset") as store:
        case63 = build_evidence_context(store, "case_63")
        case88 = build_evidence_context(store, "case_88")
        case37 = build_evidence_context(store, "case_37")

    auth = [x for x in resolve_amount_bases(case01) if isinstance(x, AdditionalSpendAuthorization)
            and x.source_id == "ad-limit_01"]
    assert len(auth) == 1 and auth[0].amount == Decimal("55")
    assert auth[0].semantics.value == "maximum" and auth[0].applicable
    assert not fixed_allocation_basis(case01, "ad_12", "scope_110", Decimal("10"))

    sample_auth = [x for x in resolve_amount_bases(case16) if isinstance(x, AdditionalSpendAuthorization)
                   and x.source_id == "ad-limit_05"]
    assert len(sample_auth) == 1 and sample_auth[0].amount == Decimal("30")
    for sample_context, limit_id, amount in ((case26, "ad-limit_06", Decimal("25")),
                                              (case35, "ad-limit_08", Decimal("50"))):
        matching = [x for x in resolve_amount_bases(sample_context)
                    if isinstance(x, AdditionalSpendAuthorization) and x.source_id == limit_id]
        assert len(matching) == 1 and matching[0].amount == amount and matching[0].applicable

    quotes = [x for x in resolve_amount_bases(case63) if isinstance(x, SignedActivationQuote)
              and x.ad_id == "ad_28" and x.scope_id == "scope_345"]
    assert {(q.source_id, q.amount, q.applicable, q.indivisible, q.quote_status) for q in quotes} == {
        ("ad-limit_707", Decimal("131"), True, True, "signed"),
        ("ad-limit_708", Decimal("137.0"), False, True, "superseded")}
    assert fixed_allocation_basis(case63, "ad_28", "scope_345", Decimal("131"))
    assert not fixed_allocation_basis(case63, "ad_28", "scope_346", Decimal("131"))

    case88_caps = [x for x in resolve_amount_bases(case88) if isinstance(x, ApprovedSpendCap)
                   and x.source_id == "ad-limit_13"]
    assert len(case88_caps) == 1 and case88_caps[0].amount == Decimal("81")
    assert not fixed_allocation_basis(case88, case88_caps[0].ad_id,
                                      case88_caps[0].scope_id, Decimal("10"))

    assert not fixed_allocation_basis(case37, "ad_97", "scope_655", Decimal("1"))
    assert not any(isinstance(x, (RequestFixedReservation, SignedActivationQuote))
                   for x in resolve_amount_bases(case37))


def test_case59_full_budget_alternatives_are_fixed_reservation_not_contribution():
    with EvidenceStore(ROOT / "dataset") as store:
        context = build_evidence_context(store, "case_59")
    reservations = resolve_request_reservations(context)
    assert len(reservations) == 1
    basis = reservations[0]
    assert basis.amount == Decimal("135")
    assert basis.request_field == "budget_usd"
    assert basis.source_id == "case_59:question"
    assert fixed_allocation_basis(context, "ad_101", "scope_340", Decimal("135")) == reservations
    assert not fixed_allocation_basis(context, "ad_101", "scope_340", Decimal("134.99"))


def test_request_fixed_amount_phrases_preserve_exact_clause_and_case_total():
    with EvidenceStore(ROOT / "dataset") as store:
        case36 = build_evidence_context(store, "case_36")
        case38 = build_evidence_context(store, "case_38")
        case43 = build_evidence_context(store, "case_43")
        case37 = build_evidence_context(store, "case_37")
    expected = ((case36, Decimal("125"), "one more $125 block"),
                (case38, Decimal("145"), "next $145"),
                (case43, Decimal("160"), "last $160"))
    for context, amount, clause in expected:
        rows = resolve_request_reservations(context)
        assert any(row.amount == amount and clause in row.source_text for row in rows)
        assert all(row.case_id == context.request.case_id and row.request_field is None
                   and row.source_id == context.request.case_id + ":question" for row in rows)
    assert not resolve_request_reservations(case37)


def test_sample_request_test_prices_are_separate_from_rollout_allocations():
    with EvidenceStore(ROOT / "dataset", request_source=ROOT / "dataset" / "sample_marketing_requests.csv") as store:
        case636 = build_evidence_context(store, "case_636")
        case637 = build_evidence_context(store, "case_637")
    for context, expected_type in ((case636, TestCost), (case637, TestMinimum)):
        rows = resolve_test_costs(context)
        assert len(rows) == 1 and isinstance(rows[0], expected_type)
        assert rows[0].amount == Decimal("25")
        assert rows[0].semantics.value == ("estimated" if expected_type is TestCost else "minimum")
        assert calculate_test_cost(context, arms=2) == Decimal("50")
        assert fixed_allocation_basis(context, "unrelated_ad", "unrelated_scope", Decimal("50")) == ()


def test_question_test_minimum_and_one_time_fee_are_calculated_once():
    with EvidenceStore(ROOT / "dataset") as store:
        context = build_evidence_context(store, "case_490")
        setup_case = build_evidence_context(store, "case_598")
    rows = resolve_test_costs(context)
    assert any(isinstance(row, TestMinimum) and row.amount == Decimal("28") for row in rows)
    assert len({(row.amount, row.fee_amount, row.per_arm) for row in rows}) == 1
    assert calculate_test_cost(context, arms=2) == Decimal("56")
    assert calculate_test_cost(setup_case, arms=2) == Decimal("56")


def test_case88_signed_clearance_cap_and_test_cost_remain_separate():
    with EvidenceStore(ROOT / "dataset") as store:
        context = build_evidence_context(store, "case_88")
    caps = [row for row in resolve_limit_amounts(context)
            if isinstance(row, ApprovedSpendCap) and row.source_id == "ad-limit_13"]
    test_costs = [row for row in resolve_test_costs(context)
                  if row.source_id == "ad-limit_13"]
    assert len(caps) == 1 and caps[0].amount == Decimal("81") and caps[0].applicable
    assert len(test_costs) == 1 and isinstance(test_costs[0], TestMinimum)
    assert test_costs[0].amount == Decimal("22")
    assert test_costs[0].fee_amount == Decimal("6")
    assert calculate_test_cost(context, arms=2) == Decimal("50")
    assert not fixed_allocation_basis(context, "ad_01", "scope_289", Decimal("22"))


def test_alternative_test_costs_require_an_explicit_option():
    with EvidenceStore(ROOT / "dataset") as store:
        context = build_evidence_context(store, "case_433")
    rows = resolve_test_costs(context)
    options = {row.test_option for row in rows if isinstance(row, TestCost) and row.test_option}
    assert options == {"standard", "accelerated"}
    assert calculate_test_cost(context, arms=2) is None
    assert calculate_test_cost(context, arms=2, test_option="standard") == Decimal("28")
    assert calculate_test_cost(context, arms=2, test_option="accelerated") == Decimal("22")


def test_conflicting_current_authorizations_and_request_amounts_fail_closed():
    with EvidenceStore(ROOT / "dataset", request_source=ROOT / "dataset" / "sample_marketing_requests.csv") as store:
        context = build_evidence_context(store, "case_16")
    from dataclasses import replace
    original = next(row for row in context.ad_constraints if row.limit_id == "ad-limit_05")
    provenance = original.provenance.model_copy(update={"record_id": "synthetic-limit-conflict"})
    conflicting = original.model_copy(update={
        "limit_id": "synthetic-limit-conflict", "max_spend_usd": Decimal("31"),
        "reason": "Boston operations cleared up to $31 of additional spend for this placement and variant.",
        "provenance": provenance})
    conflicted_context = replace(context, ad_constraints=(*context.ad_constraints, conflicting))
    current = [row for row in resolve_limit_amounts(conflicted_context)
               if isinstance(row, AdditionalSpendAuthorization) and row.scope_id == original.scope_id
               and row.ad_id == original.ad_id and row.applicable]
    assert len(current) == 2 and all(row.conflict for row in current)
    assert not fixed_allocation_basis(conflicted_context, original.ad_id, original.scope_id, Decimal("30"))

    request = context.request.model_copy(update={"question":
        "The reservations are full-budget alternatives. Can we commit the last $199 today?"})
    conflicting_request = replace(context, request=request)
    reservations = resolve_request_reservations(conflicting_request)
    assert len(reservations) == 2 and all(row.conflict for row in reservations)


def test_case_specific_spend_limits_retain_exact_pair_dates_and_provenance():
    with EvidenceStore(ROOT / "dataset", request_source=ROOT / "dataset" / "sample_marketing_requests.csv") as store:
        context = build_evidence_context(store, "case_16")
    row = next(x for x in resolve_limit_amounts(context)
               if isinstance(x, AdditionalSpendAuthorization) and x.source_id == "ad-limit_05")
    assert row.case_id == "case_16" and row.ad_id == "ad_69" and row.scope_id == "scope_93"
    assert row.amount == Decimal("30")
    assert row.reported_on == date(2026, 12, 17) and row.effective_on == date(2026, 12, 17)
    assert row.source_db == "ad_limits.sqlite" and row.source_table == "ad_limits"


def test_contribution_terms_are_not_spending_bases():
    with EvidenceStore(ROOT / "dataset") as store:
        context = build_evidence_context(store, "case_59")
    bases = resolve_amount_bases(context)
    assert not fixed_allocation_basis(context, "ad_101", "scope_340", Decimal("9.20"))


def test_fixed_amount_resolution_rejects_wrong_ad_scope_and_amount():
    with EvidenceStore(ROOT / "dataset") as store:
        context = build_evidence_context(store, "case_63")
    assert fixed_allocation_basis(context, "ad_28", "scope_345", Decimal("131"))
    assert not fixed_allocation_basis(context, "ad_29", "scope_345", Decimal("131"))
    assert not fixed_allocation_basis(context, "ad_28", "scope_345", Decimal("130"))


def _funded_pair(ad_id, scope_id, amount):
    from types import SimpleNamespace
    return SimpleNamespace(ad_variant_id=ad_id, scope=SimpleNamespace(scope_id=scope_id),
                           allocation_usd=Decimal(amount))


def test_request_total_and_active_quote_reconcile_only_at_the_same_exact_amount():
    from dataclasses import replace
    with EvidenceStore(ROOT / "dataset") as store:
        original = build_evidence_context(store, "case_63")
    request = original.request.model_copy(update={
        "question": original.request.question + " Where should the next $131 go?"})
    context = replace(original, request=request)

    compatible = _funded_pair("ad_28", "scope_345", "131")
    assert not rollout_amount_conflicts(context, [compatible])

    conflicting = _funded_pair("ad_28", "scope_345", "130")
    errors = rollout_amount_conflicts(context, [conflicting])
    assert any("request-fixed reservation and signed quote conflict" in error
               and "ad_28/scope_345" in error for error in errors)


def test_quote_scope_mismatch_is_not_used_as_a_cross_type_amount_conflict():
    from dataclasses import replace
    with EvidenceStore(ROOT / "dataset") as store:
        original = build_evidence_context(store, "case_63")
    context = replace(original, request=original.request.model_copy(update={
        "question": original.request.question + " Where should the next $131 go?"}))
    wrong_scope = _funded_pair("ad_28", "scope_346", "131")
    assert not [quote for quote in resolve_signed_quotes(context)
                if quote.applicable and quote.ad_id == wrong_scope.ad_variant_id
                and quote.scope_id == wrong_scope.scope.scope_id]
    assert not rollout_amount_conflicts(context, [wrong_scope])


@pytest.mark.parametrize("quote_state", ["superseded", "future"])
def test_inactive_quotes_do_not_create_cross_type_conflicts(quote_state):
    from dataclasses import replace
    with EvidenceStore(ROOT / "dataset") as store:
        original = build_evidence_context(store, "case_63")
    request = original.request.model_copy(update={
        "question": original.request.question + " Where should the next $130 go?"})
    target = next(row for row in original.ad_constraints if row.limit_id == "ad-limit_707")
    if quote_state == "superseded":
        constraints = tuple(row for row in original.ad_constraints if row.limit_id != "ad-limit_707")
    else:
        future = target.model_copy(update={"reported_on": original.request.as_of.fromordinal(
            original.request.as_of.toordinal() + 1)})
        constraints = tuple(future if row.limit_id == target.limit_id else row
                            for row in original.ad_constraints)
    context = replace(original, request=request, ad_constraints=constraints)
    proposal = _funded_pair("ad_28", "scope_345", "130")
    assert not [quote for quote in resolve_signed_quotes(context)
                if quote.applicable and quote.ad_id == "ad_28" and quote.scope_id == "scope_345"]
    assert not rollout_amount_conflicts(context, [proposal])


def test_multiple_conflicting_request_fixed_clauses_fail_closed_with_active_quote():
    from dataclasses import replace
    with EvidenceStore(ROOT / "dataset") as store:
        original = build_evidence_context(store, "case_63")
    question = original.request.question + (
        " Where should the next $131 go? Can we commit the last $130 today?")
    context = replace(original, request=original.request.model_copy(update={"question": question}))
    reservations = resolve_request_reservations(context)
    assert {row.amount for row in reservations} == {Decimal("130"), Decimal("131")}
    assert all(row.conflict for row in reservations)
    errors = rollout_amount_conflicts(context, [_funded_pair("ad_28", "scope_345", "131")])
    assert any("conflicting request-fixed reservation totals" in error for error in errors)


def test_amount_basis_rejects_non_decimal_or_non_finite_money():
    from agent.amount_basis import AmountSemantics
    from pytest import raises
    common = dict(case_id="case_synthetic", currency="USD", semantics=AmountSemantics.FIXED,
        source_db="marketing_requests.csv", source_table="marketing_requests",
        source_id="synthetic", source_text="SYNTHETIC TEST BASIS", reported_on=None,
        effective_on=None, applicable=True, conflict=False)
    with raises(TypeError):
        RequestFixedReservation(amount=10, **common)
    with raises(TypeError):
        RequestFixedReservation(amount=Decimal("NaN"), **common)

