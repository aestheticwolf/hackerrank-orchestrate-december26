"""Validated request, evidence, and provenance models for campaign retrieval."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CaseArgs(StrictModel):
    case_id: str = Field(min_length=1, max_length=80, pattern=r"^case_[A-Za-z0-9_-]+$")


class MarketingRequest(StrictModel):
    case_id: str = Field(pattern=r"^case_[A-Za-z0-9_-]+$")
    campaign_id: str = Field(pattern=r"^campaign_[A-Za-z0-9_-]+$")
    question: str
    as_of: date
    decision_deadline: date
    budget_usd: Decimal
    objective: str
    success_event: str
    outcome_value_usd: Decimal | None
    incentive_cost_usd: Decimal | None
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: Decimal

    @field_validator("outcome_value_usd", "incentive_cost_usd", mode="before")
    @classmethod
    def blank_is_none(cls, value):
        return None if value is None or value == "" else value

    @field_validator("budget_usd", "outcome_value_usd", "incentive_cost_usd", "secondary_limit_pct")
    @classmethod
    def finite_decimal(cls, value):
        if value is not None and not value.is_finite():
            raise ValueError("request monetary and limit values must be finite")
        return value


class Provenance(StrictModel):
    source_db: Literal[
        "ads.sqlite", "case_scopes.sqlite", "delivery_report.sqlite",
        "outcome_reports.sqlite", "secondary_reports.sqlite", "ad_limits.sqlite",
        "ab_tests.sqlite", "video_segment_metrics.sqlite", "marketing_requests.csv",
        "campaign_briefs",
    ]
    source_table: str
    record_id: str
    campaign_id: str | None = None
    case_id: str | None = None
    scope_id: str | None = None
    ad_id: str | None = None
    delivery_id: str | None = None
    reported_on: date | None = None
    settles_on: date | None = None
    effective_on: date | None = None
    relative_path: str | None = None


class ScopeRecord(StrictModel):
    scope_id: str
    case_id: str | None
    country: str
    region: str | None
    audience: str
    platform: str
    channel: str
    device: str | None
    os: str | None
    language: str | None
    age_band: str | None
    eligible: bool | None
    max_spend_usd: Decimal | None
    scope_kind: Literal["eligible", "ineligible", "unassigned"]
    provenance: Provenance


class CaseScopeResult(StrictModel):
    request: MarketingRequest
    scopes: list[ScopeRecord]
    unassigned_scopes: list[ScopeRecord]


class MediaAsset(StrictModel):
    relative_path: str
    exists: bool
    status: Literal["available", "missing"]


class AdRecord(StrictModel):
    ad_id: str
    campaign_id: str
    ad_source: Literal["campaign", "peer"]
    brand: str
    ad_copy: str | None
    cta: str | None
    media_assets: list[MediaAsset]
    allocation_candidate: bool
    provenance: Provenance


class CampaignAdsResult(StrictModel):
    campaign_id: str
    campaign_ads: list[AdRecord]
    peer_ads: list[AdRecord]


class BriefResult(StrictModel):
    campaign_id: str
    brand: str
    relative_path: str
    markdown: str
    provenance: Provenance


class LimitRecord(StrictModel):
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: Decimal | None
    remaining_capacity: int | None
    effective_on: date
    reported_on: date
    reason: str
    target_status: Literal["single", "multiple_identical", "conflicting"]
    provenance: Provenance


class DeliveryRecord(StrictModel):
    delivery_id: str
    scope_id: str
    delivery_date: date
    impressions: int
    clicks: int
    interactions: int | None
    video_starts: int | None
    spend_usd: Decimal
    ad_id: str
    campaign_id: str
    ad_source: Literal["campaign", "peer"]
    scope_eligible: bool | None
    request_campaign_match: bool
    provenance: Provenance


class OutcomeRecord(StrictModel):
    report_id: str
    delivery_id: str
    event: str
    stage: Literal["funnel", "outcome"]
    count: int | None
    measurement_definition: str | None
    reported_on: date
    settles_on: date | None
    measurement_availability: Literal["measured", "unavailable"]
    status: Literal["settled", "pending", "unknown", "unavailable", "partial_window"]
    status_reason: str
    provenance: Provenance


class SecondaryRecord(StrictModel):
    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None
    denominator: int | None
    window_days: int
    reported_on: date
    settles_on: date | None
    measurement_availability: Literal["measured", "unavailable"]
    status: Literal["settled", "pending", "unknown", "unavailable", "partial_window"]
    status_reason: str
    provenance: Provenance


class ABTestRecord(StrictModel):
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: date
    provenance: Provenance


class VideoSegmentRecord(StrictModel):
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None
    reported_on: date
    is_outcome_evidence: Literal[False] = False
    provenance: Provenance
