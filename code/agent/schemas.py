"""Typed representation of the published one-row output contract."""
from __future__ import annotations

from decimal import Decimal
import json
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


OutputStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
ComparisonStatus = Literal["analyzed", "proposed"]


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ScopeRef(ContractModel):
    scope_id: str = Field(min_length=1)


class Allocation(ContractModel):
    ad_variant_id: str = Field(min_length=1)
    scope: ScopeRef
    allocation_usd: Decimal = Field(ge=0, allow_inf_nan=False)

    @field_validator("allocation_usd", mode="before")
    @classmethod
    def reject_boolean_allocation(cls, value):
        if isinstance(value, bool):
            raise ValueError("allocation amounts must be numeric, not boolean")
        return value


class DecisionMetric(ContractModel):
    name: str = Field(min_length=1)
    value: Decimal | int | None
    unit: str = Field(min_length=1)
    status: OutputStatus

    @field_validator("value", mode="before")
    @classmethod
    def finite_numeric_metric(cls, value):
        if isinstance(value, bool):
            raise ValueError("metric values must be numeric, not boolean")
        if isinstance(value, (Decimal, float)) and not (value.is_finite() if isinstance(value, Decimal) else math.isfinite(value)):
            raise ValueError("metric values must be finite")
        return value

    @field_validator("value", mode="before")
    @classmethod
    def reject_boolean_metric_value(cls, value):
        if isinstance(value, bool):
            raise ValueError("metric values must be numeric, not boolean")
        return value

    @model_validator(mode="after")
    def enforce_status_value(self):
        if self.status in ("confirmed", "partial_window", "projected") and self.value is None:
            raise ValueError(f"{self.status} metrics require a numeric value")
        if self.status == "pending" and self.value is not None:
            raise ValueError("pending metrics cannot claim an observed value")
        if self.status == "unavailable" and self.value is not None:
            raise ValueError("unavailable metrics cannot claim a value")
        return self


class SecondaryDecisionMetric(DecisionMetric):
    operator: Literal["<=", ">="]
    limit: Decimal | int = Field(ge=0, allow_inf_nan=False)
    meets_limit: bool | None
    numerator: int | None = Field(default=None, ge=0)
    denominator: int | None = Field(default=None, ge=0)

    @field_validator("limit", mode="before")
    @classmethod
    def finite_numeric_limit(cls, value):
        if isinstance(value, bool):
            raise ValueError("secondary limits must be numeric, not boolean")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("secondary limits must be finite")
        if isinstance(value, Decimal) and not value.is_finite():
            raise ValueError("secondary limits must be finite")
        return value

    @model_validator(mode="after")
    def limit_result_is_supported(self):
        if (self.numerator is None) != (self.denominator is None):
            raise ValueError("secondary numerator and denominator must be provided together")
        if self.denominator == 0 and (self.value is not None or self.meets_limit is not None):
            raise ValueError("zero denominator cannot produce a rate or compliance result")
        if self.status in ("pending", "unavailable", "partial_window") and self.meets_limit is not None:
            raise ValueError("pending, unavailable, or partial secondary evidence cannot establish compliance")
        if self.status == "confirmed" and self.meets_limit is None:
            raise ValueError("confirmed secondary evidence must state whether it meets the limit")
        if self.status in ("confirmed", "projected") and self.value is None and self.meets_limit is not None:
            raise ValueError("a missing metric value cannot establish compliance")
        return self


class PlacementMetrics(ContractModel):
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: Decimal | None = Field(default=None, ge=0, allow_inf_nan=False)
    qualifying_outcomes: int | None = Field(default=None, ge=0)

    @field_validator("spend_usd", mode="before")
    @classmethod
    def reject_boolean_spend(cls, value):
        if isinstance(value, bool):
            raise ValueError("spend must be numeric, not boolean")
        return value
    primary: DecisionMetric
    secondary: SecondaryDecisionMetric


class CreativeRecommendation(ContractModel):
    ad_variant_id: str | None
    element: str = Field(min_length=1)
    proposed_change: str = Field(min_length=1)
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class AnalyzedComparison(ContractModel):
    status: Literal["analyzed"] = "analyzed"
    comparison_id: str = Field(min_length=1)
    arms: list[str] = Field(min_length=2)
    varied: list[str]
    held_fixed: list[str]
    finding: str = Field(min_length=1)


class ProposedComparison(ContractModel):
    status: Literal["proposed"] = "proposed"
    comparison_id: None = None
    arms: list[str] = Field(min_length=2)
    varied: list[str]
    held_fixed: list[str]
    decision_rule: str = Field(min_length=1)
    estimated_cost_usd: Decimal | None = Field(default=None, ge=0, allow_inf_nan=False)
    available_for_test_usd: Decimal | None = Field(default=None, ge=0, allow_inf_nan=False)
    fits_budget: bool | None = None
    fits_deadline: bool | None = None


Comparison = AnalyzedComparison | ProposedComparison


class EvidenceReference(ContractModel):
    source_id: str = Field(min_length=1)
    detail: str = Field(min_length=1)


class CampaignDecision(ContractModel):
    """A validated decision row; CSV column order is defined by OUTPUT_COLUMNS."""
    case_id: str = Field(pattern=r"^case_[A-Za-z0-9_-]+$")
    allocations: list[Allocation] = Field(alias="allocations_json")
    unallocated_budget_usd: Decimal = Field(ge=0, allow_inf_nan=False)
    decision_metrics: list[PlacementMetrics] = Field(alias="decision_metrics_json")
    creative_recommendations: list[CreativeRecommendation] = Field(alias="creative_recommendations_json")
    comparisons: list[Comparison] = Field(alias="comparisons_json")
    evidence_refs: list[EvidenceReference] = Field(alias="evidence_refs_json")
    rationale: str

    @field_validator("unallocated_budget_usd", mode="before")
    @classmethod
    def reject_boolean_unallocated(cls, value):
        if isinstance(value, bool):
            raise ValueError("unallocated budget must be numeric, not boolean")
        return value

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


OUTPUT_COLUMNS = (
    "case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
    "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale",
)


def _json_numeric(value) -> str:
    """Encode JSON numbers without quoting Decimal or converting through float."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("JSON output cannot contain a non-finite Decimal")
        return format(value, "f")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("JSON output cannot contain a non-finite float")
        return json.dumps(value, allow_nan=False)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ",".join(_json_numeric(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(json.dumps(str(key), ensure_ascii=False) + ":" + _json_numeric(item)
                               for key, item in value.items()) + "}"
    raise TypeError(f"Unsupported output JSON value: {type(value).__name__}")


def decision_to_output_row(decision: CampaignDecision) -> dict[str, str]:
    """Serialize a decision in the published CSV column order with numeric JSON values."""
    raw = decision.model_dump(mode="python", by_alias=True)
    row: dict[str, str] = {}
    for column in OUTPUT_COLUMNS:
        value = raw[column]
        if column in ("case_id", "rationale"):
            row[column] = value
        elif column == "unallocated_budget_usd":
            if not value.is_finite():
                raise ValueError("unallocated budget must be finite")
            row[column] = format(value, "f")
        else:
            row[column] = _json_numeric(value)
    return row
