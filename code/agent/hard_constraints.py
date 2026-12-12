"""Narrow, typed extraction of explicit machine-checkable question constraints.

Only literal forms with a stable grammatical meaning are parsed. Every parsed
constraint retains the exact source clause and canonical request provenance.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import re
from typing import Literal


@dataclass(frozen=True)
class MinimumConfirmedOutcomes:
    minimum: int
    source_text: str
    source_id: str
    placement_scope: str = "each_funded_candidate"


@dataclass(frozen=True)
class MinimumTestSpend:
    per_arm_usd: str
    setup_fee_usd: str
    source_text: str
    source_id: str


@dataclass(frozen=True)
class SharedAdCap:
    ad_ids: tuple[str, ...]
    maximum_usd: str
    effective_on: date
    source_text: str
    source_id: str


@dataclass(frozen=True)
class RequiredMarkets:
    markets: tuple[str, ...]
    source_text: str
    source_id: str


@dataclass(frozen=True)
class UnsupportedHardConstraint:
    source_text: str
    source_id: str
    reason: str


@dataclass(frozen=True)
class QuestionContributionTerm:
    ad_id: str
    amount: Decimal
    effective_on: date
    source_text: str
    source_id: str
    scope_id: str | None = None


@dataclass(frozen=True)
class MaxFundedPlacements:
    maximum: int
    source_text: str
    source_id: str


@dataclass(frozen=True)
class MaxActivationBlocks:
    maximum: int
    source_text: str
    source_id: str


@dataclass(frozen=True)
class SignedActivationQuote:
    case_id: str
    ad_id: str
    scope_id: str
    amount_usd: Decimal | None
    source_id: str
    source_db: str
    source_table: str
    source_text: str
    reported_on: date | None
    effective_on: date | None
    status: Literal["signed", "provisional", "superseded", "unavailable"]
    prior_status: Literal["provisional"] | None = None
    request_clause: str = ""
    partial_funding_prohibited: bool = False
    alternative_group: str | None = None


@dataclass(frozen=True)
class SignedSpendCap:
    """A signed ad/scope ceiling; it is not an exact booking price."""
    case_id: str
    ad_id: str
    scope_id: str
    maximum_usd: Decimal | None
    source_id: str
    source_db: str
    source_table: str
    source_text: str
    reported_on: date | None
    effective_on: date | None
    status: Literal["signed", "provisional", "unavailable"]
    request_clause: str


@dataclass(frozen=True)
class MaxSelectedCampaignAds:
    maximum: int
    source_text: str
    source_id: str


@dataclass(frozen=True)
class ConflictingPlacementLimits:
    constraint_type: str
    limits: tuple[int, ...]
    source_text: str
    source_id: str


_MIN_OUTCOMES = re.compile(r"\bRequire at least (?P<n>\d+) confirmed outcomes before funding an unproven option\.", re.I)
_MIN_OUTCOMES_UNSCOPED = re.compile(r"\bRequire at least \d+ confirmed outcomes\b", re.I)
_MIN_TEST = re.compile(r"\bA useful comparison requires at least \$(?P<arm>\d+(?:\.\d{1,2})?) of media per arm(?: plus a one-time \$(?P<fee>\d+(?:\.\d{1,2})?) setup fee)?\.", re.I)
_SHARED_CAP = re.compile(r"shared cap covers (?P<ads>ad_[A-Za-z0-9_-]+ and ad_[A-Za-z0-9_-]+) together\.", re.I)
_ROLLOUT_MARKETS = re.compile(r"Use the mature evidence to fund the approved rollout placements in (?P<markets>[^.]+?) up to their applicable caps\.", re.I)
_CAP_VERSION = re.compile(r"(?:the )?shared cap published and effective on (?P<date>\d{4}-\d{2}-\d{2}) (?:was|is) \$(?P<amount>\d+(?:\.\d{1,2})?)\.?", re.I)
_UNSUPPORTED = re.compile(r"\b(?:Placement approval requires|shared cap covers|must be displayed|required to display)\b", re.I)
_FULL_BUDGET_ONE = re.compile(
    r"The reservations are full-budget alternatives\.\s*(?P<clause>Use at most one and leave the budget unallocated if neither offers positive net value\.)", re.I)
_BOOK_BLOCK = re.compile(
    r"Book at most (?P<count>one|two|three|\d+) complete blocks? at its signed amount\. No partial blocks\.", re.I)
_RESERVE_ONLY_ONE = re.compile(r"can reserve only one\b[^.]*\.", re.I)
_ROOM_ONE_RESERVATION = re.compile(r"(?:has|have|is|are) room for one paid media reservation\.", re.I)
_ONE_FUNDED_SLOT = re.compile(
    r"\b(?:needs?|wants?)\s+one\s+(?:(?:[\w&’'-]+)\s+){0,5}(?:placement|slot|booking|reservation)\b[^.]*\."
    r"|\bhas\s+one\s+(?:(?:[\w&’'-]+)\s+){0,5}slot\s+(?:left|available)\b[^.]*\.", re.I)
_ONE_SELECTED_CREATIVE = re.compile(
    r"\b(?:needs?|wants?)\s+one\s+(?:(?:[\w&’'-]+)\s+){0,5}(?:version|creative)\b"
    r"[^.]*\bfor\s+the\s+next\s+(?:placement|booking)\b[^.]*\."
    r"|\bneeds?\s+one\s+approved\s+(?:(?:[\w&’'-]+)\s+){0,3}creative\b[^.]*\."
    r"|\bmust\s+reserve\s+one\s+(?:(?:[\w&’'-]+)\s+){0,5}creative\b[^.]*\.", re.I)
_AMBIGUOUS_AT_MOST_ONE = re.compile(r"\bUse at most one\b[^.]*\.", re.I)
_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3}


def parse_hard_constraints(request) -> tuple[object, ...]:
    """Parse only explicit supported forms; surface other hard requirements."""
    text = request.question
    request_id = f"{request.case_id}:question"
    result: list[object] = []
    for match in _MIN_OUTCOMES.finditer(text):
        result.append(MinimumConfirmedOutcomes(int(match.group("n")), match.group(0), request_id,
                                               "each_funded_candidate"))
    for match in _MIN_OUTCOMES_UNSCOPED.finditer(text):
        clause = text[match.start():].split(".", 1)[0].strip()
        if not any(isinstance(c, MinimumConfirmedOutcomes) and c.source_text.rstrip(".") == clause for c in result):
            result.append(UnsupportedHardConstraint(
                clause, request_id,
                "Minimum confirmed-outcome constraint does not identify an unambiguous placement scope."))
    for match in _MIN_TEST.finditer(text):
        result.append(MinimumTestSpend(match.group("arm"), match.group("fee") or "0", match.group(0), request_id))
    for match in _ROLLOUT_MARKETS.finditer(text):
        names = tuple(part.strip() for part in re.split(r"\s+and\s+", match.group("markets"), flags=re.I))
        result.append(RequiredMarkets(names, match.group(0), request_id))
    cap_target = _SHARED_CAP.search(text)
    cap_versions = [(_CAP_VERSION.fullmatch(clause.strip()), clause.strip())
                    for clause in text.split(".") if "shared cap published and effective on" in clause.lower()]
    applicable = [(date.fromisoformat(m.group("date")), m.group("amount"), clause)
                  for m, clause in cap_versions if m and date.fromisoformat(m.group("date")) <= request.as_of]
    if cap_target and applicable:
        effective, amount, clause = max(applicable, key=lambda v: v[0])
        result.append(SharedAdCap(tuple(re.findall(r"ad_[A-Za-z0-9_-]+", cap_target.group("ads"))),
                                  amount, effective, cap_target.group(0) + " " + clause, request_id))
    result.extend(_parse_placement_constraints(text, request_id))
    for match in _UNSUPPORTED.finditer(text):
        if match.group(0).lower() == "shared cap covers" and any(isinstance(c, SharedAdCap) for c in result):
            continue
        clause = text[match.start():].split(".", 1)[0].strip()
        if not any(c.source_text == clause for c in result):
            result.append(UnsupportedHardConstraint(
                clause, request_id,
                "Request contains an explicit eligibility/capacity requirement not covered by the supported typed rules."))
    return tuple(result)


def _parse_placement_constraints(text: str, request_id: str) -> tuple[object, ...]:
    """Parse only explicit booking/selection caps with an identifiable object."""
    parsed: list[object] = []
    matched_spans: list[tuple[int, int]] = []
    for match in _FULL_BUDGET_ONE.finditer(text):
        source = match.group(0).strip()
        parsed.append(MaxSelectedCampaignAds(1, source, request_id))
        matched_spans.append(match.span())
    for match in _BOOK_BLOCK.finditer(text):
        count = _NUMBER_WORDS.get(match.group("count").lower())
        if count is None:
            count = int(match.group("count"))
        prior = text[max(0, match.start() - 700):match.start()]
        cls = MaxActivationBlocks if re.search(r"activation\s+(?:block|window)s?", prior, re.I) else MaxFundedPlacements
        parsed.append(cls(count, match.group(0).strip(), request_id))
        matched_spans.append(match.span())
    for pattern in (_RESERVE_ONLY_ONE, _ROOM_ONE_RESERVATION, _ONE_FUNDED_SLOT, _ONE_SELECTED_CREATIVE):
        for match in pattern.finditer(text):
            if any(start <= match.start() < end for start, end in matched_spans):
                continue
            cls = MaxSelectedCampaignAds if pattern is _ONE_SELECTED_CREATIVE else MaxFundedPlacements
            parsed.append(cls(1, match.group(0).strip(), request_id))
            matched_spans.append(match.span())
    # The object of "Use at most one" is omitted in some requests. Recognize
    # that only with the exact full-budget-alternative context above; otherwise
    # report it for fail-closed handling instead of guessing its unit.
    for match in _AMBIGUOUS_AT_MOST_ONE.finditer(text):
        if not any(start <= match.start() < end for start, end in matched_spans):
            nearby = text[max(0, match.start() - 500):match.start()]
            if re.search(r"reserv(?:ation|e)|book(?:ing)?|placement|activation|complete block|campaign ad",
                         nearby + match.group(0), re.I):
                parsed.append(UnsupportedHardConstraint(
                    match.group(0).strip(), request_id,
                    "The object limited by 'Use at most one' is not explicit enough to count safely."))
    # Repeated identical limits retain all source clauses but do not inflate
    # the constraint count. Different limits on the same typed object fail closed.
    by_type: dict[type, list[object]] = {}
    for item in parsed:
        if isinstance(item, (MaxFundedPlacements, MaxActivationBlocks, MaxSelectedCampaignAds)):
            by_type.setdefault(type(item), []).append(item)
    conflicts: list[ConflictingPlacementLimits] = []
    for cls, items in by_type.items():
        maxima = tuple(sorted({item.maximum for item in items}))
        if len(maxima) > 1:
            clauses = tuple(dict.fromkeys(item.source_text for item in items))
            conflicts.append(ConflictingPlacementLimits(
                cls.__name__, maxima, " | ".join(clauses), request_id))
            parsed = [item for item in parsed if not isinstance(item, cls)]
        elif len(items) > 1:
            clauses = tuple(dict.fromkeys(item.source_text for item in items))
            first = items[0]
            merged = cls(first.maximum, " | ".join(clauses), request_id)
            parsed = [item for item in parsed if not isinstance(item, cls)] + [merged]
    return tuple(parsed + conflicts)


def parse_effective_signed_contributions(question: str, as_of: date, *, source_id: str = "question") -> tuple[QuestionContributionTerm, ...]:
    """Preserve every supported dated contribution term; never overwrite by ad."""
    headers = re.finditer(
        r"signed contribution terms published and effective on (?P<date>\d{4}-\d{2}-\d{2}) are(?P<body>.*?)(?:\.(?=\s|$))",
        question, re.I | re.S)
    pattern = re.compile(
        r"(?P<amount>-?\$?\d+(?:\.\d{1,2})?) per qualifying unit for (?P<ad>ad_[A-Za-z0-9_-]+)"
        r"|and (?P<amount2>-?\$?\d+(?:\.\d{1,2})?) for (?P<ad2>ad_[A-Za-z0-9_-]+)", re.I)
    result: list[QuestionContributionTerm] = []
    for header in headers:
        effective = date.fromisoformat(header.group("date"))
        if effective > as_of:
            continue
        for match in pattern.finditer(header.group("body")):
            ad_id = match.group("ad") or match.group("ad2")
            amount = Decimal((match.group("amount") or match.group("amount2")).replace("$", ""))
            result.append(QuestionContributionTerm(ad_id, amount, effective, match.group(0).strip(), source_id))
    return tuple(result)


def resolve_signed_activation_quotes(context) -> tuple[SignedActivationQuote, ...]:
    """Resolve explicit signed-block quote records for this canonical request.

    Only the exact source reason used for indivisible block quotes is parsed;
    unrelated ad-limit amounts are never promoted to quote prices. EvidenceStore
    has already limited the records to this case's campaign ads/scopes and to
    ``reported_on <= as_of`` and ``effective_on <= as_of``. The resolver retains
    matching records it receives, including provisional and superseded records,
    so the validator can assess status, conflicts, and applicability.
    """
    req = context.request
    requirements = [m.group(0).strip() for m in _BOOK_BLOCK.finditer(req.question)]
    if not requirements:
        return ()
    requirement = " | ".join(dict.fromkeys(requirements))
    alternative_group = f"{req.case_id}:signed-block-alternatives" if any(
        _NUMBER_WORDS.get(m.group("count").lower(), int(m.group("count")) if m.group("count").isdigit() else 0) == 1
        for m in _BOOK_BLOCK.finditer(req.question)) else None
    partial_prohibited = all("No partial blocks" in item for item in requirements)
    signed = re.compile(
        r"Signed indivisible booking for the next flight: \$(?P<amount>\d+(?:\.\d{1,2})?) total, "
        r"one market and ad\. This is the full block price, not a per-arm test fee\. "
        r"Capacity is already included in the quote\. No partial placement\.", re.I)
    superseded = re.compile(r"Earlier provisional booking quote\. The signed quote supersedes it\.", re.I)
    provisional_only = re.compile(r"Earlier provisional booking quote\.", re.I)
    records = []
    for limit in context.ad_constraints:
        provenance = limit.provenance
        reason = limit.reason.strip()
        if superseded.fullmatch(reason):
            records.append(SignedActivationQuote(req.case_id, limit.ad_id, limit.scope_id,
                limit.max_spend_usd, limit.limit_id, provenance.source_db, provenance.source_table,
                limit.reason, limit.reported_on, limit.effective_on, "superseded", "provisional",
                requirement, partial_prohibited, alternative_group))
            continue
        match = signed.fullmatch(reason)
        if match:
            quote_amount = Decimal(match.group("amount"))
            status = "signed" if limit.max_spend_usd == quote_amount else "unavailable"
            records.append(SignedActivationQuote(req.case_id, limit.ad_id, limit.scope_id,
                quote_amount, limit.limit_id, provenance.source_db, provenance.source_table,
                limit.reason, limit.reported_on, limit.effective_on, status, None,
                requirement, partial_prohibited, alternative_group))
        elif provisional_only.fullmatch(reason):
            records.append(SignedActivationQuote(req.case_id, limit.ad_id, limit.scope_id,
                limit.max_spend_usd, limit.limit_id, provenance.source_db, provenance.source_table,
                limit.reason, limit.reported_on, limit.effective_on, "provisional", None,
                requirement, partial_prohibited, alternative_group))
    return tuple(records)


def resolve_signed_spend_caps(context) -> tuple[SignedSpendCap, ...]:
    """Resolve case instructions that require a current signed spend clearance.

    Case 88's source wording describes a spend ceiling, not an indivisible
    booking price. Only exact clearance reasons are recognized, and each cap
    remains attached to its source ad/scope pair. EvidenceStore prefilters
    source records by case, campaign, and reporting/effective cutoff dates.
    """
    req = context.request
    clause_match = re.search(
        r"Use the current signed quote, with the setup and settlement included(?:,|\.)",
        req.question, re.I)
    if clause_match is None:
        return ()
    request_clause = clause_match.group(0)
    signed_reason = re.compile(
        r"Signed placement clearance for the current rollout\..*", re.I | re.S)
    provisional_reason = re.compile(
        r"Provisional clearance before the placement review\.", re.I)
    result: list[SignedSpendCap] = []
    for limit in context.ad_constraints:
        reason = limit.reason.strip()
        if signed_reason.fullmatch(reason):
            status = "signed"
        elif provisional_reason.fullmatch(reason):
            status = "provisional"
        else:
            continue
        provenance = limit.provenance
        result.append(SignedSpendCap(
            case_id=req.case_id,
            ad_id=limit.ad_id,
            scope_id=limit.scope_id,
            maximum_usd=limit.max_spend_usd,
            source_id=limit.limit_id,
            source_db=provenance.source_db,
            source_table=provenance.source_table,
            source_text=limit.reason,
            reported_on=limit.reported_on,
            effective_on=limit.effective_on,
            status=status,
            request_clause=request_clause,
        ))
    return tuple(result)


def parse_signed_activation_quotes(context) -> tuple[SignedActivationQuote, ...]:
    """Backward-compatible name for the reusable signed-block resolver."""
    return resolve_signed_activation_quotes(context)
