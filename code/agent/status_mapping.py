"""Safe mapping from evidence-layer states to the published output vocabulary.

`unknown` is deliberately rejected: measured data without settlement evidence is
not enough to claim confirmation. Callers may map it to unavailable only when
they also discard the numeric value from the output.
"""
from __future__ import annotations

from typing import Literal

from pydantic import ValidationError

OutputStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class AmbiguousEvidenceStatus(ValueError):
    """An internal status cannot be represented without overstating evidence."""


def map_evidence_status(internal_status: str, *, measurement_available: bool, is_forecast: bool = False) -> OutputStatus:
    if internal_status == "settled":
        if not measurement_available:
            raise AmbiguousEvidenceStatus("settled evidence must contain a measured value")
        return "confirmed"
    if internal_status == "pending":
        return "pending"
    if internal_status == "partial_window":
        if not measurement_available:
            raise AmbiguousEvidenceStatus("partial_window requires a measured partial value")
        return "partial_window"
    if internal_status == "unavailable":
        return "unavailable"
    if internal_status == "unknown":
        raise AmbiguousEvidenceStatus("unknown settlement cannot be mapped to an output status; discard value as unavailable or obtain settlement evidence")
    if internal_status == "projected":
        if not is_forecast or not measurement_available:
            raise AmbiguousEvidenceStatus("projected status requires an explicit forecast value")
        return "projected"
    raise AmbiguousEvidenceStatus(f"unsupported internal evidence status {internal_status!r}")


def map_or_unavailable(internal_status: str, *, measurement_available: bool, is_forecast: bool = False) -> OutputStatus:
    """Conservative convenience mapping for ambiguous or missing observations."""
    try:
        return map_evidence_status(internal_status, measurement_available=measurement_available, is_forecast=is_forecast)
    except AmbiguousEvidenceStatus:
        return "unavailable"
