"""Independent checks for a decision row against its canonical evidence bundle."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import warnings
import re

from pydantic import ValidationError

from .metrics import (calculate_case_net_value, calculate_cost_per_outcome,
                      calculate_max_confirmed_outcomes, calculate_secondary_metric, _deliveries)
from .hard_constraints import (ConflictingPlacementLimits, MaxActivationBlocks, MaxFundedPlacements,
                               MaxSelectedCampaignAds, MinimumConfirmedOutcomes, MinimumTestSpend,
                               RequiredMarkets, SharedAdCap, UnsupportedHardConstraint,
                               parse_hard_constraints, resolve_signed_activation_quotes,
                               resolve_signed_spend_caps)
from .schemas import CampaignDecision
from .funding_policy import funding_policy_errors, funding_policy_for
from .amount_basis import (AdditionalSpendAuthorization, ApprovedSpendCap,
                           RequestFixedReservation, fixed_allocation_basis,
                           request_total_basis, resolve_amount_bases,
                           rollout_amount_conflicts)
from .evidence_context import allowed_source_record_ids
from .citation_validation import rationale_citation_errors


def _finite_decimal(value, label: str, errors: list[str]) -> Decimal | None:
    if isinstance(value, bool):
        errors.append(f"{label} must be numeric, not boolean")
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        errors.append(f"{label} is not a valid decimal number")
        return None
    if not number.is_finite():
        errors.append(f"{label} must be finite")
        return None
    return number


def _revalidate(decision, errors: list[str]) -> CampaignDecision | None:
    """Revalidate even instances created with model_construct/model_copy."""
    try:
        if isinstance(decision, CampaignDecision):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                raw = decision.model_dump(mode="python", by_alias=True)
        elif isinstance(decision, dict):
            raw = decision
        else:
            errors.append("decision must be a CampaignDecision or output mapping")
            return None
        return CampaignDecision.model_validate(raw)
    except (ValidationError, ValueError, TypeError, AttributeError) as exc:
        errors.append(f"decision fails independent schema validation: {exc}")
        return None


def _metric_check(claim, expected, label: str, errors: list[str], evidence_refs: set[str]) -> None:
    if claim.name != expected.name:
        errors.append(f"{label} metric type does not match canonical calculation {expected.name!r}")
    if claim.status != expected.status:
        errors.append(f"{label} metric status {claim.status!r} does not match evidence status {expected.status!r}")
    if claim.value is None or expected.value is None:
        if claim.value != expected.value:
            errors.append(f"{label} metric value is not supported by available evidence")
    else:
        observed = _finite_decimal(claim.value, f"{label} metric value", errors)
        calculated = _finite_decimal(expected.value, f"calculated {label} metric", errors)
        if observed is not None and calculated is not None and observed != calculated:
            errors.append(f"{label} metric value {observed} differs from deterministic value {calculated}")
    if claim.unit != expected.unit:
        errors.append(f"{label} metric unit does not match deterministic unit {expected.unit!r}")
    missing_refs = set(expected.evidence_refs) - evidence_refs
    if missing_refs:
        errors.append(f"{label} metric is missing evidence references: {', '.join(sorted(missing_refs))}")


def validate_decision(decision: CampaignDecision, context) -> list[str]:
    """Return all contract/evidence violations; empty means locally verified.

    Dollar allocations cannot be compared to ``remaining_capacity`` because
    the source schema and documentation provide no unit for that integer.
    Such placements receive an explicit limitation error.
    """
    errors: list[str] = []
    decision = _revalidate(decision, errors)
    if decision is None:
        return errors
    req = context.request
    errors.extend(rollout_amount_conflicts(context, decision.allocations))
    hard_constraints = parse_hard_constraints(req)
    if decision.case_id != req.case_id:
        errors.append(f"case_id {decision.case_id!r} does not match canonical case {req.case_id!r}")

    scopes = {s.scope_id: s for s in context.scopes}
    ads = {a.ad_id: a for a in context.campaign_ads}
    allocations_total = Decimal(0)
    per_scope: dict[str, Decimal] = {}
    per_placement: dict[tuple[str, str], Decimal] = {}
    limits: dict[tuple[str, str], list] = {}
    seen: set[tuple[str, str]] = set()
    for constraint in context.ad_constraints:
        reason = getattr(constraint, "reason", "")
        if (reason.startswith("Earlier provisional booking quote")
                or reason.startswith("Provisional clearance before the placement review.")):
            continue
        limits.setdefault((constraint.scope_id, constraint.ad_id), []).append(constraint)
    for item in decision.allocations:
        key = (item.ad_variant_id, item.scope.scope_id)
        if key in seen:
            errors.append(f"duplicate allocation for ad/scope pair {key[0]!r}/{key[1]!r}; combine amounts before validation")
        seen.add(key)
        amount = _finite_decimal(item.allocation_usd, f"allocation {key[0]}/{key[1]}", errors)
        if amount is None:
            continue
        if amount < 0:
            errors.append(f"allocation for {key[0]!r}/{key[1]!r} cannot be negative")
        allocations_total += amount
        scope_id, ad_id = item.scope.scope_id, item.ad_variant_id
        per_scope[scope_id] = per_scope.get(scope_id, Decimal(0)) + amount
        per_placement[(scope_id, ad_id)] = per_placement.get((scope_id, ad_id), Decimal(0)) + amount
        scope = scopes.get(scope_id)
        ad = ads.get(ad_id)
        if scope is None or scope.eligible is not True or scope.scope_kind != "eligible":
            errors.append(f"allocation uses non-eligible or unknown scope {scope_id!r}")
        if ad is None or not ad.allocation_candidate or ad.campaign_id != req.campaign_id:
            errors.append(f"allocation uses non-campaign ad {ad_id!r} (peer and unknown ads cannot be funded)")
        for hard in hard_constraints:
            if isinstance(hard, MinimumConfirmedOutcomes):
                if hard.placement_scope != "each_funded_candidate":
                    errors.append(f"cannot validate minimum confirmed-outcome constraint with ambiguous placement scope; source: {hard.source_text}; request: {hard.source_id}")
                    continue
                confirmed = calculate_max_confirmed_outcomes(context, ad_id, scope_id)
                if (confirmed.value is None or confirmed.status != "confirmed"
                        or Decimal(str(confirmed.value)) < hard.minimum):
                    errors.append(f"allocation for {ad_id!r}/{scope_id!r} does not meet explicit minimum of {hard.minimum} confirmed outcomes; source: {hard.source_text}; request: {hard.source_id}")
        if amount > 0:
            secondary_result = calculate_secondary_metric(context, ad_id, scope_id)
            if secondary_result.status == "confirmed" and secondary_result.meets_limit is False:
                errors.append(f"allocation for {ad_id!r}/{scope_id!r} fails the confirmed secondary limit "
                              f"{secondary_result.operator} {secondary_result.limit}; sources: "
                              f"{', '.join(secondary_result.evidence_refs) or 'none'}")
    for scope_id, amount in per_scope.items():
        scope = scopes.get(scope_id)
        if scope is not None and scope.max_spend_usd is not None and amount > scope.max_spend_usd:
            errors.append(f"allocations exceed the case scope cap for {scope_id!r}")
    # Every funded pair must have exactly one independently checkable metric
    # bundle. Omitting a row (or supplying one for a different pair) must never
    # bypass the request-aware funding policy.
    metric_rows: dict[tuple[str, str], list] = {}
    for metric in decision.decision_metrics:
        metric_rows.setdefault((metric.ad_variant_id, metric.scope.scope_id), []).append(metric)
    refs = {reference.source_id for reference in decision.evidence_refs}
    request_amount_support = request_total_basis(context, allocations_total)
    conflicting_request_amounts = [basis for basis in resolve_amount_bases(context)
                                   if basis.source_db == "marketing_requests.csv"
                                   and basis.source_table == "marketing_requests"
                                   and isinstance(basis, RequestFixedReservation)
                                   and basis.conflict]
    for (scope_id, ad_id), amount in per_placement.items():
        if amount <= 0:
            continue
        matching_rows = metric_rows.get((ad_id, scope_id), [])
        if len(matching_rows) == 0:
            errors.append(f"funded allocation for {ad_id!r}/{scope_id!r} is missing its primary and secondary metric coverage")
            continue
        if len(matching_rows) > 1:
            errors.append(f"funded allocation for {ad_id!r}/{scope_id!r} has duplicated or conflicting metric coverage")
            continue
        row = matching_rows[0]
        if row.primary.name != req.objective:
            errors.append(f"funded allocation for {ad_id!r}/{scope_id!r} is missing the applicable primary metric {req.objective!r}")
        if row.secondary.name != req.secondary_metric:
            errors.append(f"funded allocation for {ad_id!r}/{scope_id!r} is missing the applicable secondary metric {req.secondary_metric!r}")
        ad = ads.get(ad_id)
        scope = scopes.get(scope_id)
        required_placement_refs = {
            getattr(getattr(ad, "provenance", None), "record_id", None),
            getattr(getattr(scope, "provenance", None), "record_id", None),
        } - {None}
        missing_placement_refs = required_placement_refs - refs
        if missing_placement_refs:
            errors.append(f"funded allocation for {ad_id!r}/{scope_id!r} is missing placement evidence references: {', '.join(sorted(missing_placement_refs))}")
        if req.objective == "cost_per_outcome":
            primary_policy_metric = calculate_cost_per_outcome(context, ad_id, scope_id)
        elif req.objective == "max_confirmed_outcomes":
            primary_policy_metric = calculate_max_confirmed_outcomes(context, ad_id, scope_id)
        elif req.objective == "net_value":
            primary_policy_metric = calculate_case_net_value(context, ad_id, scope_id)
        else:
            primary_policy_metric = None
        secondary_policy_metric = calculate_secondary_metric(context, ad_id, scope_id)
        # A qualifying recommendation needs traceable evidence for the values
        # used by policy, even when those values are unknown or pending.
        required_metric_refs = set(getattr(primary_policy_metric, "evidence_refs", ()) or ())
        required_metric_refs.update(getattr(secondary_policy_metric, "evidence_refs", ()) or ())
        missing_metric_refs = required_metric_refs - refs
        if missing_metric_refs:
            errors.append(f"funded allocation for {ad_id!r}/{scope_id!r} is missing calculated metric evidence references: {', '.join(sorted(missing_metric_refs))}")
        if amount > 0:
            # Every funded amount needs exact amount support. Maximums and test
            # prices remain useful constraints, but cannot turn a model-chosen
            # rollout allocation into a documented spend amount.
            bases = fixed_allocation_basis(context, ad_id, scope_id, amount)
            bases = (*bases, *request_amount_support)
            if conflicting_request_amounts:
                errors.append(f"{req.case_id} has conflicting request-specified fixed spending amounts; "
                              f"clauses: {' | '.join(item.source_text for item in conflicting_request_amounts)}")
                bases = ()
            if not bases:
                qualifier = "qualified " if (primary_policy_metric is not None
                    and primary_policy_metric.status != "confirmed"
                    and funding_policy_for(context).primary_can_be_qualified) else ""
                errors.append(f"{qualifier}funded allocation for {ad_id!r}/{scope_id!r} has no source that supports the proposed spend amount; "
                              "a spending cap, contribution term, historical spend, or test cost is not an exact rollout amount basis")
            else:
                missing_basis_refs = {basis.source_id for basis in bases
                                      if not (basis.source_id in refs or
                                              (basis.source_db == "marketing_requests.csv" and req.case_id in refs))}
                if missing_basis_refs:
                    errors.append(f"funded allocation for {ad_id!r}/{scope_id!r} is missing amount-basis evidence references: "
                                  f"{', '.join(sorted(missing_basis_refs))}")
        errors.extend(funding_policy_errors(context, ad_id, scope_id,
                                            primary_policy_metric, secondary_policy_metric,
                                            decision.rationale))
    for (scope_id, ad_id), amount in per_placement.items():
        for limit in limits.get((scope_id, ad_id), []):
            if getattr(limit, "remaining_capacity", None) is not None:
                errors.append(f"cannot verify allocation for {ad_id!r}/{scope_id!r}: remaining_capacity has no documented unit and cannot be compared with USD")
    signed_caps = resolve_signed_spend_caps(context)
    funded_placements = {key: amount for key, amount in per_placement.items() if amount > 0}
    amount_bases = resolve_amount_bases(context)
    for (scope_id, ad_id), amount in funded_placements.items():
        caps = [basis for basis in amount_bases
                if isinstance(basis, (ApprovedSpendCap, AdditionalSpendAuthorization))
                and basis.applicable
                and (basis.ad_id is None or basis.ad_id == ad_id)
                and (basis.scope_id is None or basis.scope_id == scope_id)]
        conflicts = [cap for cap in caps if cap.conflict]
        if conflicts:
            errors.append(f"{req.case_id} has conflicting applicable spending caps for {ad_id}/{scope_id}; "
                          f"sources: {', '.join(cap.source_id for cap in conflicts)}")
        for cap in caps:
            if cap.amount is not None and amount > cap.amount:
                errors.append(f"allocation ${amount} exceeds {type(cap).__name__} maximum ${cap.amount} for "
                              f"{ad_id}/{scope_id}; source {cap.source_id}; {cap.source_text}")
    for cap in amount_bases:
        if (isinstance(cap, ApprovedSpendCap) and cap.applicable and cap.ad_id is None
                and cap.scope_id is None and cap.amount is not None
                and allocations_total > cap.amount):
            errors.append(f"aggregate allocations ${allocations_total} exceed request-level spend cap "
                          f"${cap.amount}; source {cap.source_id}; field {cap.source_field}")
    if (not signed_caps and funded_placements
            and "Use the current signed quote, with the setup and settlement included" in req.question):
        errors.append(f"{req.case_id} cannot verify the required current signed spend clearance because no "
                      f"applicable ad/scope quote records are available; allocations are not accepted; "
                      f"request clause: Use the current signed quote, with the setup and settlement included")
    for (scope_id, ad_id), amount in funded_placements.items():
        candidates = [cap for cap in signed_caps if cap.case_id == req.case_id
                      and cap.ad_id == ad_id and cap.scope_id == scope_id]
        if not candidates:
            continue
        applicable = [cap for cap in candidates if cap.status == "signed"
                      and cap.maximum_usd is not None and cap.reported_on is not None
                      and cap.effective_on is not None and cap.reported_on <= req.as_of
                      and cap.effective_on <= req.as_of]
        unique_caps = {cap.maximum_usd for cap in applicable}
        if len(unique_caps) > 1:
            details = "; ".join(f"{cap.source_id} max ${cap.maximum_usd}" for cap in applicable)
            errors.append(f"{req.case_id} signed spend clearance is ambiguous for {ad_id}/{scope_id}; "
                          f"allocation ${amount}; source records: {details}; "
                          f"request clause: {candidates[0].request_clause}")
        elif not applicable:
            source_detail = "; ".join(
                f"{cap.source_id} status {cap.status}, reported {cap.reported_on}, effective {cap.effective_on}"
                for cap in candidates)
            errors.append(f"{req.case_id} has no applicable current signed spend clearance for "
                          f"{ad_id}/{scope_id}; allocation ${amount}; records: {source_detail}; "
                          f"request clause: {candidates[0].request_clause}")
        elif amount > next(iter(unique_caps)):
            cap = applicable[0]
            errors.append(f"{req.case_id} allocation ${amount} exceeds signed spend cap "
                          f"${cap.maximum_usd} for {ad_id}/{scope_id}; source {cap.source_id}; "
                          f"request clause: {cap.request_clause}; source reason: {cap.source_text}")
    for hard in hard_constraints:
        if isinstance(hard, SharedAdCap):
            total = sum((amount for (scope_id, ad_id), amount in per_placement.items() if ad_id in hard.ad_ids), Decimal(0))
            if total > Decimal(hard.maximum_usd):
                errors.append(f"combined allocations for {', '.join(hard.ad_ids)} exceed the effective shared cap of {hard.maximum_usd} USD ({hard.effective_on}); source: {hard.source_text}")
        elif isinstance(hard, RequiredMarkets):
            allocated_scopes = {scope_id for scope_id, _ in per_placement}
            for market in hard.markets:
                token = re.sub(r"[^a-z0-9]", "", market.lower())
                matches = [s.scope_id for s in context.scopes
                           if re.sub(r"[^a-z0-9]", "", (getattr(s, "region", None) or "").lower()) == token
                           or re.sub(r"[^a-z0-9]", "", (getattr(s, "country", None) or "").lower()) == token]
                if not matches:
                    errors.append(f"cannot resolve required market {market!r} from canonical case scopes; source: {hard.source_text}")
                elif not allocated_scopes.intersection(matches):
                    errors.append(f"decision omits explicit required market {market!r}; source: {hard.source_text}")
        elif isinstance(hard, (MaxFundedPlacements, MaxActivationBlocks, MaxSelectedCampaignAds)):
            funded_pairs = {(scope_id, ad_id) for (scope_id, ad_id), amount in per_placement.items() if amount > 0}
            if isinstance(hard, MaxSelectedCampaignAds):
                actual = len({ad_id for _, ad_id in funded_pairs})
            else:
                actual = len(funded_pairs)
            if actual > hard.maximum:
                errors.append(f"{req.case_id} violates {type(hard).__name__}: actual count {actual}; permitted count {hard.maximum}; source: {hard.source_text}; request: {hard.source_id}")
            if isinstance(hard, (MaxFundedPlacements, MaxActivationBlocks)) and "Book at most" in hard.source_text and "signed amount" in hard.source_text:
                quotes = resolve_signed_activation_quotes(context)
                for scope_id, ad_id in sorted(funded_pairs):
                    proposed = per_placement[(scope_id, ad_id)]
                    matching_quotes = [q for q in quotes if q.case_id == req.case_id
                                       and q.ad_id == ad_id and q.scope_id == scope_id]
                    matching_quotes.sort(key=lambda q: (q.status == "signed", q.effective_on or req.as_of), reverse=True)
                    source_quote = matching_quotes[0] if matching_quotes else None
                    applicable = [q for q in matching_quotes if q.status == "signed" and q.reported_on is not None
                                  and q.effective_on is not None and q.reported_on <= req.as_of
                                  and q.effective_on <= req.as_of]
                    if len(applicable) > 1:
                        details = "; ".join(f"{q.source_id} ${q.amount_usd}" for q in applicable)
                        errors.append(f"{req.case_id} signed-block quote is ambiguous for {ad_id}/{scope_id}; "
                                      f"proposed ${proposed}; conflicting applicable quote records: {details}; "
                                      f"request clause: {hard.source_text}; request: {hard.source_id}")
                    elif len(applicable) == 0:
                        if source_quote is not None:
                            clause = source_quote.source_text
                            if (source_quote.status == "signed" and
                                    (source_quote.reported_on is None or source_quote.effective_on is None or
                                     source_quote.reported_on > req.as_of or source_quote.effective_on > req.as_of)):
                                required = (f"no applicable signed quote by cutoff {req.as_of}; source amount "
                                            f"${source_quote.amount_usd}, reported {source_quote.reported_on}, "
                                            f"effective {source_quote.effective_on}")
                            else:
                                required = f"${source_quote.amount_usd} (status {source_quote.status})"
                        else:
                            other_scope = next((q for q in quotes if q.ad_id == ad_id and q.status == "signed"), None)
                            clause = other_scope.source_text if other_scope else hard.source_text
                            required = (f"${other_scope.amount_usd} for {other_scope.scope_id}"
                                        if other_scope else "no applicable signed quote")
                        errors.append(f"{req.case_id} activation quote violation: request clause: {hard.source_text}; "
                                      f"quote source: {clause}; "
                                      f"request: {hard.source_id}; chosen ad/scope {ad_id}/{scope_id}; "
                                      f"proposed ${proposed}; required signed amount {required}.")
                    elif proposed != applicable[0].amount_usd:
                        quote = applicable[0]
                        errors.append(f"{req.case_id} activation quote violation: request clause: {hard.source_text}; "
                                      f"quote source: {quote.source_text}; "
                                      f"request: {hard.source_id}; chosen ad/scope {ad_id}/{scope_id}; "
                                      f"proposed ${proposed}; required signed amount ${quote.amount_usd}.")
        elif isinstance(hard, ConflictingPlacementLimits):
            funded_pairs = {(scope_id, ad_id) for (scope_id, ad_id), amount in per_placement.items() if amount > 0}
            actual = (len({ad_id for _, ad_id in funded_pairs})
                      if hard.constraint_type == MaxSelectedCampaignAds.__name__ else len(funded_pairs))
            errors.append(f"{req.case_id} has conflicting {hard.constraint_type} limits: actual count {actual}; permitted counts {hard.limits}; source clauses: {hard.source_text}; request: {hard.source_id}")
    for hard in hard_constraints:
        if isinstance(hard, UnsupportedHardConstraint):
            errors.append(f"{req.case_id} cannot validate explicit question constraint safely: {hard.source_text} ({hard.reason}); request: {hard.source_id}")
    budget = _finite_decimal(req.budget_usd, "canonical budget", errors)
    unallocated = _finite_decimal(decision.unallocated_budget_usd, "unallocated budget", errors)
    if budget is not None and unallocated is not None:
        if allocations_total > budget:
            errors.append("allocations exceed the canonical request budget")
        expected_unallocated = budget - allocations_total
        if unallocated != expected_unallocated:
            errors.append(f"unallocated budget must equal budget minus allocations ({expected_unallocated})")

    # Rebuild from canonical provenance rather than accepting convenient aliases
    # such as a bare case/ad ID or a database/category name.
    evidence_ids = allowed_source_record_ids(context)
    evidence_dates = {}
    for ad in (*context.campaign_ads, *context.peer_ads):
        provenance = getattr(ad, "provenance", None)
        if provenance is not None:
            record_id = getattr(provenance, "record_id", None)
            if record_id:
                evidence_dates[record_id] = (getattr(provenance, "reported_on", None)
                                             or getattr(provenance, "effective_on", None))
    for family in (context.scopes, context.ad_constraints, context.delivery, context.outcomes,
                   context.secondary_metrics, context.ab_tests, context.video_segments):
        for record in family:
            provenance = getattr(record, "provenance", None)
            if provenance is not None:
                record_id = getattr(provenance, "record_id", None)
                if record_id:
                    evidence_dates[record_id] = (getattr(provenance, "reported_on", None)
                                                 or getattr(provenance, "effective_on", None))
    for reference in decision.evidence_refs:
        if reference.source_id not in evidence_ids:
            errors.append(f"evidence reference {reference.source_id!r} is absent from this case context")
        sourced_date = evidence_dates.get(reference.source_id)
        if sourced_date is not None and sourced_date > req.as_of:
            errors.append(f"evidence reference {reference.source_id!r} was reported after the request cutoff")
    errors.extend(rationale_citation_errors(
        decision.rationale, context, {reference.source_id for reference in decision.evidence_refs},
        ((item.ad_variant_id, item.scope.scope_id) for item in decision.allocations)))

    for placement in decision.decision_metrics:
        ad_id, scope_id = placement.ad_variant_id, placement.scope.scope_id
        if ad_id not in ads or not ads[ad_id].allocation_candidate or ads[ad_id].campaign_id != req.campaign_id:
            errors.append(f"decision metric uses non-campaign ad {ad_id!r}")
        scope = scopes.get(scope_id)
        if scope is None or scope.eligible is not True or scope.scope_kind != "eligible":
            errors.append(f"decision metric uses non-eligible or unknown scope {scope_id!r}")
        if placement.secondary.name != req.secondary_metric:
            errors.append("secondary metric name does not match the canonical request")
        if placement.primary.name != req.objective:
            errors.append("primary metric name does not match the canonical request objective")
        if placement.secondary.operator != req.secondary_operator or Decimal(str(placement.secondary.limit)) != req.secondary_limit_pct:
            errors.append("secondary operator or limit does not match the canonical request")
        if ad_id not in ads or scope is None:
            continue
        if req.objective == "cost_per_outcome":
            primary_expected = calculate_cost_per_outcome(context, ad_id, scope_id)
        elif req.objective == "max_confirmed_outcomes":
            primary_expected = calculate_max_confirmed_outcomes(context, ad_id, scope_id)
        elif req.objective == "net_value":
            primary_expected = calculate_case_net_value(context, ad_id, scope_id)
        else:
            errors.append(f"unsupported primary metric {req.objective!r} cannot be independently verified")
            primary_expected = None
        if primary_expected is not None:
            _metric_check(placement.primary, primary_expected, "primary", errors, refs)
        secondary_expected = calculate_secondary_metric(context, ad_id, scope_id)
        _metric_check(placement.secondary, secondary_expected, "secondary", errors, refs)
        second = placement.secondary
        if (secondary_expected.operator is not None and secondary_expected.limit is not None
                and (second.operator != secondary_expected.operator or second.limit != secondary_expected.limit)):
            errors.append("secondary operator/limit differs from deterministic request calculation")
        if second.meets_limit != secondary_expected.meets_limit:
            errors.append("secondary meets_limit differs from deterministic evidence calculation")
        delivery_rows = _deliveries(context, ad_id, scope_id)
        if placement.spend_usd is not None:
            actual_spend = sum((d.spend_usd for d in delivery_rows), Decimal(0))
            if placement.spend_usd != actual_spend:
                errors.append(f"reported placement spend {placement.spend_usd} differs from eligible delivery spend {actual_spend}")
        if placement.qualifying_outcomes is not None:
            delivery_ids = {d.delivery_id for d in delivery_rows}
            source_outcomes = [r for r in context.outcomes if r.delivery_id in delivery_ids and r.event == req.success_event
                               and r.stage == "outcome" and getattr(r, "reported_on", req.as_of) <= req.as_of]
            by_delivery = {delivery_id: [] for delivery_id in delivery_ids}
            for report in source_outcomes:
                by_delivery[report.delivery_id].append(report)
            if any(len(rows) != 1 or rows[0].status != "settled" or rows[0].count is None for rows in by_delivery.values()):
                errors.append("qualifying_outcomes cannot be independently verified from unique settled source reports")
            else:
                actual_count = sum(rows[0].count for rows in by_delivery.values())
                if placement.qualifying_outcomes != actual_count:
                    errors.append(f"reported qualifying outcomes {placement.qualifying_outcomes} differs from source count {actual_count}")
        if second.numerator is not None or second.denominator is not None:
            delivery_ids = {d.delivery_id for d in delivery_rows}
            source_secondary = [r for r in context.secondary_metrics if r.delivery_id in delivery_ids
                                and r.metric == req.secondary_metric and getattr(r, "reported_on", req.as_of) <= req.as_of]
            expected_numerator = sum(r.numerator or 0 for r in source_secondary)
            expected_denominator = sum(r.denominator or 0 for r in source_secondary)
            if (second.numerator, second.denominator) != (expected_numerator, expected_denominator):
                errors.append("secondary numerator/denominator differ from eligible source reports")
        if second.status == "confirmed" and second.value is not None and second.meets_limit is not None:
            observed = Decimal(str(second.value))
            expected_meets = observed <= Decimal(str(second.limit)) if second.operator == "<=" else observed >= Decimal(str(second.limit))
            if expected_meets != second.meets_limit:
                errors.append("secondary meets_limit contradicts its value, operator, and limit")
    for comparison in decision.comparisons:
        if comparison.status == "analyzed" and comparison.comparison_id not in {r.comparison_id for r in context.ab_tests}:
            errors.append(f"analyzed comparison {comparison.comparison_id!r} is absent from this case context")
        if comparison.status == "proposed":
            for hard in hard_constraints:
                if isinstance(hard, MinimumTestSpend):
                    minimum = Decimal(hard.per_arm_usd) * 2 + Decimal(hard.setup_fee_usd)
                    if comparison.estimated_cost_usd is None or comparison.estimated_cost_usd < minimum:
                        errors.append(f"proposed comparison cost must meet explicit minimum of {minimum} USD; source: {hard.source_text}")
                    if (comparison.available_for_test_usd is not None and comparison.estimated_cost_usd is not None
                            and comparison.estimated_cost_usd > comparison.available_for_test_usd):
                        errors.append("proposed comparison exceeds available_for_test_usd")
    for creative in decision.creative_recommendations:
        if creative.ad_variant_id is not None and (creative.ad_variant_id not in ads or not ads[creative.ad_variant_id].allocation_candidate):
            errors.append(f"creative recommendation uses non-campaign ad {creative.ad_variant_id!r}")
        if creative.source_id is not None and creative.source_id not in evidence_ids:
            errors.append(f"creative source {creative.source_id!r} is absent from this case context")
    return errors
