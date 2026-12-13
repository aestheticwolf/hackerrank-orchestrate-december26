"""Request-aware, deterministic gates for proposed funded placements."""
from __future__ import annotations

from dataclasses import dataclass
import re

from .hard_constraints import MinimumConfirmedOutcomes, parse_hard_constraints
from .metrics import _deliveries


@dataclass(frozen=True)
class FundingPolicy:
    """Policy classification derived from the canonical request wording."""
    secondary_is_hard_prerequisite: bool
    secondary_policy_source: str | None
    requires_confirmed_outcomes: bool
    primary_can_be_qualified: bool
    secondary_unknown_permitted: bool
    requires_positive_net_value: bool


_SECONDARY_HARD = re.compile(
    r"\b(?:caps?\s+(?:the\s+)?[\w -]*rate|(?:rate|return|cancellation)\s+ceiling|"
    r"check\s+(?:the\s+)?(?:settled\s+)?(?:historical\s+)?(?:secondary\s+)?(?:rate|eligibility)|"
    r"preserv(?:e|ing)\s+(?:our\s+)?(?:service\s+)?limit|"
    r"only\s+if\s+(?:the\s+)?(?:secondary\s+)?(?:rate|limit)|"
    r"must\s+(?:remain|stay|be)\s+(?:at|below|under|within)|"
    r"(?:rate|metric)\s+must\s+(?:be|stay|remain))\b[^.]*\.", re.I)

_SUPPORTS_COST_DECISION = re.compile(
    r"\b(?:where|when)\s+(?:the\s+)?(?:delivery[- ]level\s+)?(?:results|evidence)\s+support\b|"
    r"\buse\s+(?:the\s+)?(?:mature|available|historical)\s+(?:delivery[- ]level\s+)?evidence\b",
    re.I)
_EXPLICIT_PRIMARY_PERMISSION = re.compile(
    r"\b(?:unknown|pending|unavailable)\s+(?:primary\s+)?(?:outcome\s+)?(?:evidence|results|metric)\s+"
    r"(?:may|can)\s+(?:still\s+)?(?:support|permit|allow)\s+(?:a\s+)?(?:qualified\s+)?(?:funding|recommendation)|"
    r"\b(?:qualified|cautious)\s+(?:funding|recommendation)\s+(?:is\s+)?permitted\s+"
    r"(?:despite|with)\s+(?:unknown|pending|unavailable)\s+(?:primary\s+)?(?:outcome\s+)?(?:evidence|results|metrics?)",
    re.I)
_UNCERTAINTY_LANGUAGE = re.compile(
    r"\b(?:pending|unknown|unavailable|unverified|not\s+confirmed|unsettled|uncertain|"
    r"cannot\s+confirm|does\s+not\s+establish)\b", re.I)
_EXPLICIT_SECONDARY_PERMISSION = re.compile(
    r"if\s+(?:the\s+)?(?:secondary\s+)?(?:metric|rate|evidence)\s+(?:is\s+)?(?:unknown|pending|unavailable)|"
    r"(?:unknown|pending|unavailable)\s+(?:secondary\s+)?(?:metric|rate|evidence)\s+may\s+remain\b",
    re.I)


def funding_policy_for(context) -> FundingPolicy:
    question = context.request.question
    hard_match = _SECONDARY_HARD.search(question)
    minimum = any(isinstance(item, MinimumConfirmedOutcomes)
                  for item in parse_hard_constraints(context.request))
    positive_net = (context.request.objective == "net_value" and
                    "leave the budget unallocated if neither offers positive net value" in question.lower())
    return FundingPolicy(
        secondary_is_hard_prerequisite=hard_match is not None,
        secondary_policy_source=hard_match.group(0).strip() if hard_match else None,
        requires_confirmed_outcomes=minimum,
        # “Where results support it” is a condition for funding when data are
        # supportive; it is not permission to fund when those results are unknown.
        primary_can_be_qualified=(context.request.objective == "cost_per_outcome"
                                  and _EXPLICIT_PRIMARY_PERMISSION.search(question) is not None),
        secondary_unknown_permitted=(
            _EXPLICIT_SECONDARY_PERMISSION.search(question) is not None),
        requires_positive_net_value=positive_net,
    )


def has_evidence_conditioned_cost_language(context) -> bool:
    """True when the request conditions a cost-based choice on available results."""
    return (context.request.objective == "cost_per_outcome"
            and _SUPPORTS_COST_DECISION.search(context.request.question) is not None)


def funding_policy_errors(context, ad_id: str, scope_id: str, primary, secondary,
                          rationale: str) -> list[str]:
    """Assess whether metric uncertainty permits this particular allocation.

    Confirmed outcomes and secondary compliance are never inferred. The official
    sample permits an allocation with pending secondary evidence; the gate allows
    that only when the request does not state the secondary limit as a prerequisite
    and the rationale explicitly preserves the uncertainty.
    """
    request = context.request
    policy = funding_policy_for(context)
    errors: list[str] = []
    if primary is None:
        errors.append(f"{request.case_id} primary objective cannot be calculated for {ad_id}/{scope_id}")
    else:
        delivery_ids = {delivery.delivery_id for delivery in _deliveries(context, ad_id, scope_id)}
        qualifying_outcome_refs = {
            outcome.report_id for outcome in context.outcomes
            if outcome.delivery_id in delivery_ids
            and outcome.event == request.success_event and outcome.stage == "outcome"
            and getattr(outcome, "reported_on", request.as_of) <= request.as_of
        }
        if not (set(primary.evidence_refs or ()) & qualifying_outcome_refs):
            errors.append(f"{request.case_id} allocation for {ad_id}/{scope_id} has no allocation-specific primary outcome evidence; "
                          "amount authorization, contribution terms, historical spend, eligibility metadata, metric rows, and rationale do not establish placement suitability")
        if primary.status == "confirmed":
            pass
        elif primary.status == "projected" and request.objective == "net_value" and primary.value is not None:
            if policy.requires_positive_net_value and primary.value <= 0:
                errors.append(f"{request.case_id} projected net value {primary.value} is not positive; "
                              "the request requires leaving the budget unallocated when no alternative has positive net value")
        elif (policy.primary_can_be_qualified and primary.status in {"pending", "unavailable", "partial_window"}
              and primary.evidence_refs and _UNCERTAINTY_LANGUAGE.search(rationale)):
            pass
        else:
            errors.append(f"{request.case_id} primary evidence for {ad_id}/{scope_id} is {primary.status}; "
                          "this objective and request do not support a qualified funding recommendation")

    if secondary is None:
        errors.append(f"{request.case_id} secondary metric cannot be calculated for {ad_id}/{scope_id}")
    elif secondary.status == "confirmed":
        if secondary.meets_limit is False:
            errors.append(f"{request.case_id} confirmed secondary metric fails {secondary.operator} {secondary.limit} "
                          f"for {ad_id}/{scope_id}; funding is blocked")
        elif secondary.meets_limit is not True:
            errors.append(f"{request.case_id} confirmed secondary metric has no verified compliance result for {ad_id}/{scope_id}")
    elif secondary.meets_limit is not None:
        errors.append(f"{request.case_id} non-confirmed secondary evidence cannot establish compliance for {ad_id}/{scope_id}")
    elif policy.secondary_is_hard_prerequisite:
        errors.append(f"{request.case_id} secondary evidence is {secondary.status}; explicit prerequisite cannot be verified "
                      f"for {ad_id}/{scope_id}; source clause: {policy.secondary_policy_source}")
    elif not policy.secondary_unknown_permitted:
        errors.append(f"{request.case_id} request does not clearly permit funding with {secondary.status} secondary evidence; "
                      f"ambiguous prerequisite interpretation for {ad_id}/{scope_id}")
    elif not _UNCERTAINTY_LANGUAGE.search(rationale):
        errors.append(f"{request.case_id} secondary evidence is {secondary.status}; rationale must disclose that compliance "
                      f"is unverified for {ad_id}/{scope_id}")
    return errors
