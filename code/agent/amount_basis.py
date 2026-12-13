"""Typed, provenance-preserving spending amount evidence.

Amount bases describe what a source authorizes or prices. They do not establish
placement effectiveness; that remains a separate funding-policy decision.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from enum import Enum
import re

from .hard_constraints import resolve_signed_activation_quotes


class AmountSemantics(str, Enum):
    FIXED = "fixed"
    MAXIMUM = "maximum"
    MINIMUM = "minimum"
    ESTIMATED = "estimated"


@dataclass(frozen=True)
class AmountBasis:
    case_id: str
    amount: Decimal | None
    currency: str
    semantics: AmountSemantics
    source_db: str
    source_table: str
    source_id: str
    source_text: str
    reported_on: date | None
    effective_on: date | None
    applicable: bool
    conflict: bool
    provenance: tuple[str, ...] = ()
    ad_id: str | None = None
    scope_id: str | None = None
    source_field: str | None = None

    def __post_init__(self):
        if self.amount is not None and (not isinstance(self.amount, Decimal) or not self.amount.is_finite()):
            raise TypeError("amount basis monetary values must be finite Decimal instances")
        if not self.currency:
            raise ValueError("amount basis currency is required")


@dataclass(frozen=True)
class SignedActivationQuote(AmountBasis):
    indivisible: bool = False
    alternative_group: str | None = None
    quote_status: str = "unavailable"


@dataclass(frozen=True)
class RequestFixedReservation(AmountBasis):
    request_field: str | None = None


@dataclass(frozen=True)
class AdditionalSpendAuthorization(AmountBasis):
    pass


@dataclass(frozen=True)
class ApprovedSpendCap(AmountBasis):
    pass


@dataclass(frozen=True)
class TestCost(AmountBasis):
    __test__ = False
    per_arm: bool = False
    one_time_fee: bool = False
    fee_amount: Decimal = Decimal("0")
    test_option: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.fee_amount, Decimal) or not self.fee_amount.is_finite():
            raise TypeError("test cost fees must be finite Decimal instances")


@dataclass(frozen=True)
class TestMinimum(AmountBasis):
    __test__ = False
    per_arm: bool = True
    one_time_fee: bool = False
    fee_amount: Decimal = Decimal("0")

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.fee_amount, Decimal) or not self.fee_amount.is_finite():
            raise TypeError("test minimum fees must be finite Decimal instances")


def _active(record, cutoff: date) -> bool:
    reported = getattr(record, "reported_on", None)
    effective = getattr(record, "effective_on", None)
    return reported is not None and effective is not None and reported <= cutoff and effective <= cutoff


def resolve_signed_quotes(context) -> tuple[SignedActivationQuote, ...]:
    """Adapt the established exact-format quote parser to the shared model."""
    result = []
    for quote in resolve_signed_activation_quotes(context):
        result.append(SignedActivationQuote(
            case_id=quote.case_id, ad_id=quote.ad_id, scope_id=quote.scope_id,
            amount=quote.amount_usd, currency="USD", semantics=AmountSemantics.FIXED,
            source_db=quote.source_db, source_table=quote.source_table,
            source_id=quote.source_id, source_text=quote.source_text,
            reported_on=quote.reported_on, effective_on=quote.effective_on,
            applicable=(quote.status == "signed" and _active(quote, context.request.as_of)),
            conflict=getattr(quote, "status", "") == "unavailable",
            provenance=(quote.source_id, f"{quote.case_id}:question"),
            indivisible=quote.partial_funding_prohibited,
            alternative_group=quote.alternative_group, quote_status=quote.status))
    current: dict[tuple[str, str, str], set[Decimal]] = {}
    for quote in result:
        if quote.applicable and quote.amount is not None:
            current.setdefault((quote.case_id, quote.ad_id, quote.scope_id), set()).add(quote.amount)
    conflicting = {key for key, values in current.items() if len(values) > 1}
    return tuple(replace(quote, conflict=True)
                 if (quote.case_id, quote.ad_id, quote.scope_id) in conflicting and quote.applicable
                 else quote for quote in result)


def resolve_request_reservations(context) -> tuple[RequestFixedReservation, ...]:
    """Resolve only explicit fixed/full-budget reservation language."""
    req = context.request
    question = req.question
    clauses: list[tuple[str, Decimal, str | None]] = []
    for match in re.finditer(r"The reservations are full-budget alternatives\.", question, re.I):
        clauses.append((match.group(0), Decimal(req.budget_usd), "budget_usd"))
    for match in re.finditer(r"(?:reserve|book|commit) (?:one )?(?:more )?\$(\d+(?:\.\d{1,2})?) (?:complete )?blocks?", question, re.I):
        clauses.append((match.group(0), Decimal(match.group(1)), None))
    amount_patterns = (
        r"We can run one more \$(?P<amount>\d+(?:\.\d{1,2})?) block",
        r"Can we commit the last \$(?P<amount>\d+(?:\.\d{1,2})?) today\?",
        r"Which creative earns the next \$(?P<amount>\d+(?:\.\d{1,2})?)",
        r"Where should the next \$(?P<amount>\d+(?:\.\d{1,2})?) go\?",
    )
    for pattern in amount_patterns:
        for match in re.finditer(pattern, question, re.I):
            clauses.append((match.group(0), Decimal(match.group("amount")), None))
    if not clauses:
        return ()
    clauses = list(dict.fromkeys(clauses))
    conflict = len({value for _, value, _ in clauses}) > 1
    return tuple(RequestFixedReservation(
        case_id=req.case_id, amount=value, currency="USD", semantics=AmountSemantics.FIXED,
        source_db="marketing_requests.csv", source_table="marketing_requests",
        source_id=f"{req.case_id}:question", source_text=text,
        reported_on=None, effective_on=None, applicable=True, conflict=conflict,
        provenance=(f"{req.case_id}:question",), request_field=field)
        for text, value, field in clauses)


def request_total_basis(context, allocation_total: Decimal) -> tuple[RequestFixedReservation, ...]:
    """Return explicit request amounts that support the proposed case total."""
    return tuple(row for row in resolve_request_reservations(context)
                 if row.applicable and not row.conflict and row.amount == allocation_total)


def rollout_amount_conflicts(context, allocations) -> tuple[str, ...]:
    """Fail closed when request totals and exact active quotes disagree.

    Request reservations authorize a case total. Quotes authorize one exact
    ad/scope amount. They are reconciled against those separate units; a quote
    for another scope, or an inactive quote, is not used as a basis or conflict.
    """
    funded = [item for item in allocations if Decimal(str(item.allocation_usd)) > 0]
    if not funded:
        return ()
    reservations = resolve_request_reservations(context)
    if not reservations:
        return ()
    errors: list[str] = []
    if any(row.conflict for row in reservations):
        clauses = " | ".join(dict.fromkeys(row.source_text for row in reservations))
        return (f"{context.request.case_id} has conflicting request-fixed reservation totals: {clauses}",)

    total = sum((Decimal(str(item.allocation_usd)) for item in funded), Decimal(0))
    reservation_amounts = {row.amount for row in reservations if row.applicable}
    if len(reservation_amounts) > 1:
        clauses = " | ".join(dict.fromkeys(row.source_text for row in reservations))
        return (f"{context.request.case_id} has conflicting request-fixed reservation totals: {clauses}",)
    if not reservation_amounts:
        return ()
    request_total = next(iter(reservation_amounts))
    quotes = resolve_signed_quotes(context)
    matching_active_quote = False
    for allocation in funded:
        ad_id, scope_id = allocation.ad_variant_id, allocation.scope.scope_id
        active = [quote for quote in quotes if quote.applicable and quote.case_id == context.request.case_id
                  and quote.ad_id == ad_id and quote.scope_id == scope_id]
        if not active:
            continue
        matching_active_quote = True
        amounts = {quote.amount for quote in active if quote.amount is not None}
        proposed = Decimal(str(allocation.allocation_usd))
        if any(quote.conflict for quote in active) or len(amounts) != 1:
            errors.append(f"{context.request.case_id} has ambiguous active signed quotes for {ad_id}/{scope_id}; "
                          f"request-fixed total ${request_total}; quote sources: "
                          f"{', '.join(quote.source_id for quote in active)}")
        elif proposed != next(iter(amounts)):
            errors.append(f"{context.request.case_id} request-fixed reservation and signed quote conflict for "
                          f"{ad_id}/{scope_id}: allocation ${proposed}, signed quote ${next(iter(amounts))}, "
                          f"case-total reservation ${request_total}")
    if total != request_total:
        # When an active exact quote is also in play, a quote must not silently
        # substitute for a different explicit request total.
        if matching_active_quote:
            errors.append(f"{context.request.case_id} active signed quote evidence cannot override the "
                          f"request-fixed case total ${request_total}; proposed allocation total is ${total}")
    return tuple(errors)


def resolve_limit_amounts(context) -> tuple[AdditionalSpendAuthorization | ApprovedSpendCap, ...]:
    """Resolve dated ad/scope maximums without treating them as spend targets."""
    req = context.request
    result: list[AdditionalSpendAuthorization | ApprovedSpendCap] = []
    for limit in context.ad_constraints:
        if limit.max_spend_usd is None:
            continue
        reason = limit.reason.strip()
        # Signed indivisible quotes have their own exact-price model. Earlier
        # provisional booking quotes are retained there, never as active caps.
        if (reason.startswith("Signed indivisible booking for the next flight:")
                or reason.startswith("Earlier provisional booking quote")):
            continue
        provisional_clearance = reason.startswith("Provisional clearance before the placement review.")
        signed_clearance = reason.startswith("Signed placement clearance for the current rollout.")
        authorization = re.search(
            r"(?:cleared|supports|can support|authorized|authorised)\s+(?:up to\s+)?\$(?P<amount>\d+(?:\.\d{1,2})?) of additional spend", reason, re.I)
        # Some inventory clearances state a hard maximum without the phrase "up to".
        additional_only = re.search(r"supports only\s+\$(?P<amount>\d+(?:\.\d{1,2})?) of additional spend", reason, re.I)
        match = authorization or additional_only
        conflict = False
        if provisional_clearance:
            cls = ApprovedSpendCap
            text = reason
        elif match and Decimal(match.group("amount")) == limit.max_spend_usd:
            cls = AdditionalSpendAuthorization
            text = reason
        else:
            cls = ApprovedSpendCap
            text = reason or "Dated ad/scope max_spend_usd ceiling"
        result.append(cls(
            case_id=req.case_id, ad_id=limit.ad_id, scope_id=limit.scope_id,
            amount=limit.max_spend_usd, currency="USD", semantics=AmountSemantics.MAXIMUM,
            source_db=limit.provenance.source_db, source_table=limit.provenance.source_table,
            source_id=limit.limit_id, source_text=text,
            reported_on=limit.reported_on, effective_on=limit.effective_on,
            applicable=_active(limit, req.as_of) and not provisional_clearance,
            conflict=conflict,
            provenance=(limit.limit_id,)))
    for scope in context.scopes:
        if scope.max_spend_usd is None:
            continue
        prov = getattr(scope, "provenance", None)
        if prov is None:
            continue
        result.append(ApprovedSpendCap(
            case_id=req.case_id, ad_id=None, scope_id=scope.scope_id,
            amount=scope.max_spend_usd, currency="USD", semantics=AmountSemantics.MAXIMUM,
            source_db=prov.source_db, source_table=prov.source_table,
            source_id=prov.record_id, source_text="Case-scope maximum spend from canonical scope record",
            reported_on=prov.reported_on, effective_on=prov.effective_on,
            # Scope records have no report/effective timestamps in the source;
            # retain the ceiling but do not assert a dated authorization.
            applicable=scope.scope_kind == "eligible" and scope.eligible is True,
            conflict=False, provenance=(prov.record_id,)))
    result.append(ApprovedSpendCap(
        case_id=req.case_id, ad_id=None, scope_id=None,
        amount=Decimal(req.budget_usd), currency="USD", semantics=AmountSemantics.MAXIMUM,
        source_db="marketing_requests.csv", source_table="marketing_requests",
        source_id=req.case_id, source_text="Canonical request budget is an aggregate spend ceiling",
        reported_on=None, effective_on=None, applicable=True, conflict=False,
        provenance=(req.case_id,), source_field="budget_usd"))
    # Resolve revisions independently by target and rule family. Older rows
    # remain in the result for audit, but are not active caps at this cutoff.
    def family(item):
        if isinstance(item, AdditionalSpendAuthorization):
            return "additional-authorization"
        if item.source_text.startswith("Signed placement clearance for the current rollout."):
            return "signed-clearance"
        return "approved-cap"
    grouped: dict[tuple, list[int]] = {}
    for index, item in enumerate(result):
        grouped.setdefault((family(item), item.ad_id, item.scope_id), []).append(index)
    for indexes in grouped.values():
        eligible = [result[index] for index in indexes if result[index].applicable]
        if not eligible:
            continue
        newest_effective = max(item.effective_on for item in eligible)
        eligible = [item for item in eligible if item.effective_on == newest_effective]
        newest_report = max(item.reported_on for item in eligible)
        current = [item for item in eligible if item.reported_on == newest_report]
        conflict = len({item.amount for item in current}) > 1
        current_ids = {item.source_id for item in current}
        for index in indexes:
            item = result[index]
            result[index] = replace(item, applicable=item.source_id in current_ids,
                                    conflict=conflict and item.source_id in current_ids)
    return tuple(result)


def resolve_test_costs(context) -> tuple[TestCost | TestMinimum, ...]:
    """Resolve explicit request per-arm costs/minima, separate from rollout."""
    req = context.request
    result: list[TestCost | TestMinimum] = []
    patterns = (
        (re.compile(r"A useful comparison requires at least \$(\d+(?:\.\d{1,2})?) of media per arm(?: plus a one-time \$(\d+(?:\.\d{1,2})?) setup fee)?\.", re.I), TestMinimum),
        (re.compile(r"(?:media is|costs?) \$(\d+(?:\.\d{1,2})?) per arm(?: and the experiment readout setup is \$(\d+(?:\.\d{1,2})?) once)?", re.I), TestCost),
        (re.compile(r"reserve (?:the )?experiment at \$(\d+(?:\.\d{1,2})?) media per arm", re.I), TestCost),
        (re.compile(r"reserve an? experiment at \$(\d+(?:\.\d{1,2})?) of media for each arm", re.I), TestCost),
        (re.compile(r"\$(\d+(?:\.\d{1,2})?)-per-arm minimum", re.I), TestMinimum),
    )
    for pattern, cls in patterns:
        for match in pattern.finditer(req.question):
            arm = Decimal(match.group(1))
            fee = Decimal(match.group(2) or "0") if match.lastindex and match.lastindex >= 2 else Decimal(0)
            result.append(cls(
                case_id=req.case_id, ad_id=None, scope_id=None, amount=arm,
                currency="USD", semantics=AmountSemantics.MINIMUM if cls is TestMinimum else AmountSemantics.ESTIMATED,
                source_db="marketing_requests.csv", source_table="marketing_requests",
                source_id=f"{req.case_id}:question", source_text=match.group(0),
                reported_on=None, effective_on=None, applicable=True,
                conflict=False, provenance=(f"{req.case_id}:question",),
                per_arm=True, one_time_fee=fee > 0, fee_amount=fee))
    # Some dated ad-limit records price a separate test slot. These amounts
    # remain tied to the exact source record and never become rollout amounts.
    for limit in context.ad_constraints:
        if not _active(limit, req.as_of):
            continue
        reason = limit.reason
        provenance = limit.provenance
        per_arm = re.search(
            r"(?:agreed )?media (?:floor is|is) \$(?P<arm>\d+(?:\.\d{1,2})?) for each arm(?: and the experiment readout setup is \$(?P<fee>\d+(?:\.\d{1,2})?) once)?", reason, re.I)
        per_arm = per_arm or re.search(
            r"Media is \$(?P<arm>\d+(?:\.\d{1,2})?) per arm(?: with no setup charge)?", reason, re.I)
        if per_arm:
            fee = Decimal(per_arm.groupdict().get("fee") or "0")
            cls = TestMinimum if "floor is" in per_arm.group(0).lower() else TestCost
            result.append(cls(
                case_id=req.case_id, ad_id=limit.ad_id, scope_id=limit.scope_id,
                amount=Decimal(per_arm.group("arm")), currency="USD",
                semantics=AmountSemantics.MINIMUM if cls is TestMinimum else AmountSemantics.ESTIMATED,
                source_db=provenance.source_db,
                source_table=provenance.source_table, source_id=limit.limit_id,
                source_text=reason, reported_on=limit.reported_on,
                effective_on=limit.effective_on, applicable=True,
                conflict=False,
                provenance=(limit.limit_id,), per_arm=True, one_time_fee=fee > 0,
                fee_amount=fee))
        for option in re.finditer(
                r"(?P<option>Standard|Accelerated) costs \$(?P<amount>\d+(?:\.\d{1,2})?) total", reason, re.I):
            result.append(TestCost(
                case_id=req.case_id, ad_id=limit.ad_id, scope_id=limit.scope_id,
                amount=Decimal(option.group("amount")), currency="USD",
                semantics=AmountSemantics.ESTIMATED, source_db=provenance.source_db,
                source_table=provenance.source_table, source_id=limit.limit_id,
                source_text=reason, reported_on=limit.reported_on,
                effective_on=limit.effective_on, applicable=True,
                conflict=False,
                provenance=(limit.limit_id,), per_arm=False,
                test_option=option.group("option").lower()))
    grouped: dict[tuple, list[int]] = {}
    for index, item in enumerate(result):
        grouped.setdefault((item.ad_id, item.scope_id, getattr(item, "test_option", None), item.per_arm), []).append(index)
    for indexes in grouped.values():
        current = [result[index] for index in indexes if result[index].applicable]
        conflict = len({(item.amount, item.fee_amount) for item in current}) > 1
        if conflict:
            for index in indexes:
                if result[index].applicable:
                    result[index] = replace(result[index], conflict=True)
    return tuple(result)


def resolve_amount_bases(context) -> tuple[AmountBasis, ...]:
    """Return all recognized bases; caps and test prices remain non-fixed."""
    return (*resolve_signed_quotes(context), *resolve_request_reservations(context),
            *resolve_limit_amounts(context), *resolve_test_costs(context))


def fixed_allocation_basis(context, ad_id: str, scope_id: str, amount: Decimal) -> tuple[AmountBasis, ...]:
    """Return exact, applicable sources that support this placement amount."""
    result: list[AmountBasis] = []
    for basis in resolve_amount_bases(context):
        if isinstance(basis, SignedActivationQuote):
            if (basis.applicable and not basis.conflict and basis.ad_id == ad_id
                    and basis.scope_id == scope_id and basis.amount == amount):
                result.append(basis)
        elif isinstance(basis, RequestFixedReservation):
            if basis.applicable and not basis.conflict and basis.amount == amount:
                result.append(basis)
    return tuple(result)


def calculate_test_cost(context, *, arms: int, test_option: str | None = None) -> Decimal | None:
    """Calculate the explicitly priced test total; return None if ambiguous."""
    if arms < 1:
        raise ValueError("arms must be positive")
    rows = resolve_test_costs(context)
    options = {getattr(row, "test_option", None) for row in rows if getattr(row, "test_option", None)}
    if test_option is not None:
        rows = tuple(row for row in rows if getattr(row, "test_option", None) in (None, test_option.casefold()))
    elif options:
        return None
    if not rows:
        return None
    signatures = {(row.amount, row.fee_amount, row.per_arm, getattr(row, "test_option", None))
                  for row in rows}
    if len(signatures) != 1:
        return None
    row = rows[0]
    return row.amount * arms + row.fee_amount if row.per_arm else row.amount
