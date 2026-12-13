"""Deterministic checks linking material rationale claims to canonical records."""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation


_UNKNOWN = r"unknown|unsettled|unconfirmed|not confirmed|not established|not verified|unavailable|pending"


def _record_id(record) -> str | None:
    provenance = getattr(record, "provenance", None)
    value = getattr(provenance, "record_id", None)
    return value if isinstance(value, str) and value else None


def _claim_mentions_unknown(text: str, subject: str) -> bool:
    return bool(re.search(
        rf"(?:{subject}).{{0,100}}(?:{_UNKNOWN})|(?:{_UNKNOWN}).{{0,100}}(?:{subject})",
        text, re.IGNORECASE | re.DOTALL))


def rationale_citation_errors(rationale: str, context, evidence_refs, placements=()) -> list[str]:
    """Require source IDs in both the rationale and refs when material evidence is discussed."""
    errors: list[str] = []
    text = rationale or ""
    cited = set(evidence_refs)
    try:
        from .evidence_context import allowed_source_record_ids
        allowed = allowed_source_record_ids(context)
    except (AttributeError, TypeError, ValueError):
        allowed = set()

    mentioned = {
        source_id for source_id in allowed
        if re.search(rf"(?<![\w-]){re.escape(source_id)}(?![\w-])", text)
    }
    for source_id in sorted(mentioned - cited):
        errors.append(f"rationale names source {source_id!r} but evidence_refs_json does not cite it")

    request = getattr(context, "request", None)
    case_id = getattr(request, "case_id", None)
    selected_delivery_ids = set()
    for ad_id, scope_id in placements:
        selected_delivery_ids.update(
            getattr(row, "delivery_id", None) for row in getattr(context, "delivery", ())
            if getattr(row, "ad_id", None) == ad_id and getattr(row, "scope_id", None) == scope_id
            and getattr(row, "delivery_id", None))

    if case_id == "case_88" and re.search(
            r"ad-limit_13|\$81|\$22|\$6|\bcap\b|\btest[- ]only\b|\bsetup\b|\bper arm\b",
            text, re.IGNORECASE):
        # This is a deliberate factual distinction in the source record: the
        # $81 is the current-rollout cap; test prices are a separate experiment.
        cap_sentence = next((sentence for sentence in re.split(r"(?<=[.!?])\s+", text)
                             if "ad-limit_13" in sentence), "")
        if not cap_sentence:
            errors.append("Case 88 rationale must name ad-limit_13 when explaining its spending constraint")
        if "ad-limit_13" not in cited:
            errors.append("Case 88 rationale requires an evidence_refs_json citation to ad-limit_13")
        if "$81" not in cap_sentence or not re.search(r"\b(cap|maximum)\b", cap_sentence, re.IGNORECASE):
            errors.append("Case 88 rationale must identify ad-limit_13 as the $81 current-rollout cap")
        if not re.search(r"not\s+(?:an?\s+)?(?:authorization|authorize|fixed rollout amount)",
                         cap_sentence, re.IGNORECASE):
            errors.append("Case 88 rationale must state that the $81 cap is not spending authorization")
        if not re.search(r"\bconflicting\b", cap_sentence, re.IGNORECASE):
            errors.append("Case 88 rationale must preserve ad-limit_13 target_status as conflicting")
        if "$22" in cap_sentence or "$6" in cap_sentence:
            errors.append("Case 88 rationale must keep the $22/$6 test pricing separate from ad-limit_13's $81 cap")
        if not re.search(r"\$22.{0,80}\$6|\$6.{0,80}\$22", text, re.IGNORECASE | re.DOTALL):
            errors.append("Case 88 rationale must distinguish the separate $22-per-arm plus $6-setup test pricing")
        elif not re.search(r"\btest[- ]only\b", text, re.IGNORECASE):
            errors.append("Case 88 rationale must label the $22-per-arm and $6-setup pricing test-only")

    if case_id == "case_88":
        budget_claim = re.search(
            r"(?:request|case|campaign|total)?\s*budget(?:\s+(?:is|of|was|remains|stays))?\s*\$?([\d,]+(?:\.\d{1,2})?)",
            text, re.IGNORECASE)
        if budget_claim:
            try:
                claimed = Decimal(budget_claim.group(1).replace(",", ""))
                expected = Decimal(str(getattr(request, "budget_usd", "NaN")))
                if claimed != expected:
                    errors.append(f"Case 88 rationale budget claim ${claimed} differs from canonical request budget ${expected}")
            except (InvalidOperation, TypeError, ValueError):
                errors.append("Case 88 rationale contains an unverifiable budget amount")

        delivery_ids = {getattr(row, "delivery_id", None) for row in getattr(context, "delivery", ())}
        for delivery_id in sorted(value for value in delivery_ids if value):
            for match in re.finditer(re.escape(delivery_id), text):
                nearby = text[max(0, match.start() - 100):match.end() + 100]
                if re.search(r"confirmed|qualifying outcome|fulfilled request|success event",
                             nearby, re.IGNORECASE):
                    errors.append(
                        f"Case 88 rationale cannot use delivery record {delivery_id} as proof of a qualifying outcome")

    if _claim_mentions_unknown(text, r"outcome|qualifying result|fulfilled request|settlement"):
        outcome_ids = {
            source_id for record in getattr(context, "outcomes", ())
            if getattr(record, "event", None) == getattr(request, "success_event", None)
            and getattr(record, "stage", None) == "outcome"
            and getattr(record, "status", None) in {"unknown", "pending", "partial_window", "unavailable"}
            and (not selected_delivery_ids or getattr(record, "delivery_id", None) in selected_delivery_ids)
            and (source_id := _record_id(record))
        }
        missing = outcome_ids - cited
        if missing:
            errors.append("rationale discusses unknown qualifying outcomes but is missing outcome report citations: "
                          + ", ".join(sorted(missing)))
        missing_text = outcome_ids - mentioned
        if missing_text:
            errors.append("rationale discusses unknown qualifying outcomes without naming outcome report IDs: "
                          + ", ".join(sorted(missing_text)))

    secondary_metric = getattr(request, "secondary_metric", None)
    if secondary_metric and _claim_mentions_unknown(
            text, rf"secondary (?:metric|evidence|rate|compliance)|{re.escape(secondary_metric)}"):
        secondary_ids = {
            source_id for record in getattr(context, "secondary_metrics", ())
            if getattr(record, "metric", None) == secondary_metric
            and getattr(record, "status", None) in {"unknown", "pending", "partial_window", "unavailable"}
            and (not selected_delivery_ids or getattr(record, "delivery_id", None) in selected_delivery_ids)
            and (source_id := _record_id(record))
        }
        missing = secondary_ids - cited
        if missing:
            errors.append("rationale discusses unknown secondary evidence but is missing secondary report citations: "
                          + ", ".join(sorted(missing)))
        missing_text = secondary_ids - mentioned
        if missing_text:
            errors.append("rationale discusses unknown secondary evidence without naming secondary report IDs: "
                          + ", ".join(sorted(missing_text)))
    return errors


_RECOVERABLE_PREFIXES = (
    "rationale names source ",
    "Case 88 rationale ",
    "rationale discusses unknown qualifying outcomes",
    "rationale discusses unknown secondary evidence",
    "proposal evidence reference ",
    "non-abstaining proposal must include evidence references",
    "proposed comparison must cite each campaign ad used as a test arm",
)


def is_recoverable_citation_failure(errors) -> bool:
    """Only source-citation or known Case 88 factual-rationale defects can recover."""
    if not errors:
        return False
    return all(error.startswith(_RECOVERABLE_PREFIXES) or
               (error.startswith("analyzed comparison ") and "must cite its source record IDs" in error) or
               (error.startswith("allocation for ") and " must cite its " in error) or
               (error.startswith("creative recommendation for ") and "citation" in error)
               for error in errors)
