"""Provider-compatible, explicitly allowlisted campaign evidence tools."""
from __future__ import annotations

from pydantic import BaseModel

from provider.ollama_provider import RegisteredTool, ToolRegistry
from .models import CaseArgs
from .store import EvidenceStore


def build_evidence_tool_registry(store: EvidenceStore, *, allowed_case_id: str | None = None) -> ToolRegistry:
    """Register fixed read-only handlers, optionally pinned to one canonical case."""
    registry = ToolRegistry()
    methods = (
        ("get_case_scope", "Retrieve canonical request fields and case scope eligibility.", store.get_case_scope),
        ("get_campaign_brief", "Resolve and retrieve the verified client campaign brief.", store.get_campaign_brief),
        ("get_campaign_ads", "Retrieve campaign-owned ads separately from peer ads and media.", store.get_campaign_ads),
        ("get_ad_constraints", "Retrieve case-scoped effective ad limits without collapsing repeats.", store.get_ad_constraints),
        ("get_delivery_evidence", "Retrieve delivery records for this case through its as_of date.", store.get_delivery_evidence),
        ("get_outcome_evidence", "Retrieve cutoff-eligible outcome reports with settlement state.", store.get_outcome_evidence),
        ("get_secondary_metric_evidence", "Retrieve cutoff-eligible secondary reports and denominators.", store.get_secondary_metric_evidence),
        ("get_ab_test_evidence", "Retrieve cutoff-eligible A/B design records by composite membership.", store.get_ab_test_evidence),
        ("get_video_segment_evidence", "Retrieve cutoff-eligible video segment diagnostics.", store.get_video_segment_evidence),
    )
    for name, description, handler in methods:
        def invoke(args: BaseModel, method=handler):
            if allowed_case_id is not None and args.case_id != allowed_case_id:
                raise ValueError(f"Tool is pinned to canonical case {allowed_case_id!r}")
            return method(args.case_id)
        registry.register(RegisteredTool(name=name, description=description,
                                         arguments_model=CaseArgs, handler=invoke))
    return registry
