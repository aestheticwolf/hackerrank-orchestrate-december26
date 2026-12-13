from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from decimal import Decimal

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
DATA = ROOT / "dataset"
sys.path.insert(0, str(CODE))

from agent.campaign_agent import CampaignAgent, CampaignProposal
from agent.prompts import PROPOSAL_INSTRUCTIONS, SYSTEM_INSTRUCTIONS, proposal_messages
from evidence import EvidenceStore
from provider.ollama_provider import OllamaConfig, OllamaProvider


def proposal_json(**changes):
    payload = {
        "allocations": [], "required_market_coverage": [],
        "creative_recommendations": [], "analyzed_comparison_ids": [],
        "proposed_comparisons": [], "evidence_refs": [], "rationale": "Evidence is insufficient; preserve the budget.",
    }
    payload.update(changes)
    return json.dumps(payload)


class ScriptedClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("unexpected model request")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(
            model="qwen3.5:4b",
            message=SimpleNamespace(role="assistant", content=response),
            done_reason="stop",
            prompt_eval_count=17, eval_count=9, total_duration=1000,
            eval_duration=700, load_duration=100,
        )


@pytest.fixture
def store():
    instance = EvidenceStore(DATA)
    try:
        yield instance
    finally:
        instance.close()


def make_agent(store, tmp_path, responses, *, retries=1, max_proposal_attempts=2, max_evidence_chars=250_000):
    client = ScriptedClient(responses)
    provider = OllamaProvider(OllamaConfig(max_retries=retries, retry_delay_seconds=0), client=client)
    return CampaignAgent(store, provider, trace_dir=tmp_path,
                         max_proposal_attempts=max_proposal_attempts,
                         max_evidence_chars=max_evidence_chars), client, provider


def test_agent_retrieves_all_nine_tools_and_keeps_prompts_separate(store, tmp_path):
    question = store.request("case_36").question
    agent, client, _ = make_agent(store, tmp_path, [proposal_json()])
    result = agent.run("case_36")
    assert result.status == "abstained"
    assert result.validation_status == "passed"
    assert result.trace["validation_status"] == result.validation_status
    assert len(result.trace["tool_activity"]) == 9
    assert {event["tool"] for event in result.trace["tool_activity"]} == {
        "get_case_scope", "get_campaign_brief", "get_campaign_ads", "get_ad_constraints",
        "get_delivery_evidence", "get_outcome_evidence", "get_secondary_metric_evidence",
        "get_ab_test_evidence", "get_video_segment_evidence",
    }
    assert len(client.calls) == 1
    messages = client.calls[0]["messages"]
    assert messages[0]["role"] == "system" and messages[1]["role"] == "user"
    assert question not in messages[0]["content"]
    assert question in messages[1]["content"]
    assert result.trace_path.is_file()
    persisted = json.loads(result.trace_path.read_text(encoding="utf-8"))
    assert len(persisted["tool_activity"]) == 9
    assert persisted["model_requests"][0]["provider_attempts"][0]["response"]["message"]["content"] == proposal_json()
    assert all(event["evidence_refs"] for event in result.trace["tool_activity"]
               if event["tool"] in {"get_case_scope", "get_campaign_ads", "get_delivery_evidence"})


def test_prompt_requires_exact_provenance_ids_and_case88_evidence_semantics():
    instructions = SYSTEM_INSTRUCTIONS + "\n" + PROPOSAL_INSTRUCTIONS
    assert "provenance.record_id" in instructions
    assert "exactly equal" in instructions and "allowed_source_record_ids" in instructions
    for forbidden in ("section names", "table names", "database names", "category names",
                      "delivery_report", "outcome_reports", "secondary_reports", "evidence_semantics"):
        assert forbidden in instructions
    assert "A delivery_id is not an outcome or secondary report ID" in instructions
    assert "deterministic validation feedback" in instructions
    assert "never authorizes relaxing a constraint" in instructions
    assert "does not establish settlement" in instructions
    assert "Measurement availability and settlement status are separate" in instructions
    assert "For case_88" not in instructions
    assert "ad-limit_13" not in instructions


def test_case_specific_prompt_safeguards_are_injected_only_with_matching_evidence(store):
    from agent.evidence_context import build_evidence_context

    case37_payload = build_evidence_context(store, "case_37").evidence_payload()
    case37_prompt = "\n".join(message["content"] for message in proposal_messages(case37_payload))
    assert "case_88" not in case37_prompt
    assert "For case_88, ad-limit_13" not in case37_prompt
    assert "ad-limit_13" not in case37_payload["allowed_source_record_ids"]
    assert "$81" not in case37_prompt

    case88_payload = build_evidence_context(store, "case_88").evidence_payload()
    case88_system = proposal_messages(case88_payload)[0]["content"]
    assert "ad-limit_13 has target_status conflicting and is the $81 maximum spending cap for the current rollout placement" in case88_system
    assert "The separate New York test has $22 per arm plus $6 setup pricing" in case88_system
    assert "those prices are test-only" in case88_system
    assert "Neither item authorizes an arbitrary positive rollout amount" in case88_system

    # The case ID alone is insufficient; its specifically named source record
    # and matching values/text must be present in the evidence payload.
    case88_payload["allowed_source_record_ids"].remove("ad-limit_13")
    assert "ad-limit_13" not in proposal_messages(case88_payload)[0]["content"]


def test_required_markets_are_explicit_in_prompt_and_proposal_schema(store):
    from agent.evidence_context import build_evidence_context
    from agent.hard_constraints import RequiredMarkets, parse_hard_constraints

    context = build_evidence_context(store, "case_113")
    payload = context.evidence_payload()
    payload["decision_requirements"] = CampaignAgent._decision_requirements(context)
    constraints = [item for item in parse_hard_constraints(context.request)
                   if isinstance(item, RequiredMarkets)]
    assert constraints
    required = payload["decision_requirements"]["required_market_constraints"][0]
    assert required["markets"] == list(constraints[0].markets)
    assert required["source_clause"] == constraints[0].source_text
    system = proposal_messages(payload)[0]["content"]
    assert "REQUIRED MARKET COVERAGE" in system
    assert "required_market_coverage" in CampaignProposal.model_json_schema()["properties"]
    assert "required_market_coverage" in CampaignProposal.model_json_schema()["required"]
    assert "required_market_coverage" in CampaignProposal.model_json_schema()["properties"]

    agent, _, _ = make_agent(store, Path("."), [proposal_json()])
    empty = CampaignProposal.model_validate(json.loads(proposal_json()))
    errors = agent._required_market_coverage_errors(empty, context)
    for market in constraints[0].markets:
        assert any(f"omits explicit required market {market!r}" in error for error in errors)

    scopes_by_market = {}
    import re
    for market in constraints[0].markets:
        token = re.sub(r"[^a-z0-9]", "", market.lower())
        scope = next(s for s in context.scopes if s.eligible is True and (
            re.sub(r"[^a-z0-9]", "", (s.region or "").lower()) == token
            or re.sub(r"[^a-z0-9]", "", (s.country or "").lower()) == token))
        ad = next(a for a in context.campaign_ads if a.allocation_candidate
                  and a.campaign_id == context.request.campaign_id)
        scopes_by_market[market] = (ad.ad_id, scope.scope_id)
    covered = CampaignProposal.model_validate({
        "allocations": [
            {"ad_variant_id": ad_id, "scope": {"scope_id": scope_id}, "allocation_usd": "1"}
            for ad_id, scope_id in scopes_by_market.values()
        ],
        "required_market_coverage": [
            {"market": market, "ad_variant_id": ad_id, "scope_id": scope_id}
            for market, (ad_id, scope_id) in scopes_by_market.items()
        ],
    })
    assert not agent._required_market_coverage_errors(covered, context)


def test_validation_feedback_repair_preserves_full_evidence_and_schema(store, tmp_path):
    from agent.evidence_context import build_evidence_context

    context = build_evidence_context(store, "case_36")
    unknown = next(row.provenance.record_id for row in context.outcomes
                   if row.event == context.request.success_event and row.status == "unknown")
    first = proposal_json(rationale=f"Outcome report {unknown} is unknown and not settled.")
    corrected = proposal_json(rationale="No source-backed performance conclusion is supported; preserve the budget.")
    agent, client, provider = make_agent(store, tmp_path, [first, corrected])
    result = agent.run("case_36")
    assert result.status == "abstained"
    assert result.validation_status == "passed"
    assert len(client.calls) == 2
    original, repair = result.trace["model_requests"]
    assert original["response_schema"] == repair["response_schema"]
    assert repair["validation_repair"] is True
    assert any("unknown qualifying outcomes" in error for error in repair["validation_feedback_errors"])
    assert repair["messages"][0:2] == original["messages"]
    assert "allowed_source_record_ids" in repair["messages"][1]["content"]
    assert "canonical evidence JSON" in repair["messages"][1]["content"]
    assert '"decision_requirements"' in repair["messages"][1]["content"][:180]
    assert provider.usage.request_count == 2
    assert provider.usage.retry_count == 1


def test_case113_repair_gets_complete_market_and_citation_errors_but_stays_blocked(store, tmp_path):
    from agent.evidence_context import build_evidence_context

    context = build_evidence_context(store, "case_113")
    outcome_ids = sorted(row.provenance.record_id for row in context.outcomes
                         if row.event == context.request.success_event
                         and row.status in {"unknown", "pending", "partial_window", "unavailable"})
    assert outcome_ids
    rationale = ("Qualifying outcomes are unknown in " + ", ".join(outcome_ids) +
                 "; no market placement is supported by mature evidence.")
    # The corrected answer remains a truthful abstention. Since the canonical
    # request hard-requires funded coverage in both markets, it must stay blocked.
    agent, client, _ = make_agent(store, tmp_path, [
        proposal_json(rationale=rationale),
        proposal_json(rationale=rationale),
    ])
    result = agent.run("case_113")

    assert len(client.calls) == 2
    assert result.status == "blocked"
    assert result.validation_status != "passed"
    assert result.decision is None or result.decision.allocations == []
    initial, repair = result.trace["model_requests"]
    assert repair["validation_repair"] is True
    assert initial["messages"][0:2] == repair["messages"][0:2]
    assert initial["response_schema"] == repair["response_schema"]
    repair_errors = repair["validation_feedback_errors"]
    for market in ("US Eastern", "US Pacific"):
        assert any(market in error for error in repair_errors)
    assert any("outcome report citations" in error for error in repair_errors)
    assert all(source_id in repair["messages"][1]["content"] for source_id in outcome_ids)
    requirements = json.loads(repair["messages"][1]["content"].split("\n", 1)[1])["decision_requirements"]
    assert requirements["required_market_constraints"][0]["markets"] == ["US Eastern", "US Pacific"]
    assert not result.trace.get("proposal_recovery")


def test_validation_feedback_repair_failure_remains_blocked(store, tmp_path):
    from agent.evidence_context import build_evidence_context

    context = build_evidence_context(store, "case_36")
    unknown = next(row.provenance.record_id for row in context.outcomes
                   if row.event == context.request.success_event and row.status == "unknown")
    bad = proposal_json(rationale=f"Outcome report {unknown} is unknown and not settled.")
    still_invalid = proposal_json(
        allocations=[{"ad_variant_id": "ad_not_in_case", "scope": {"scope_id": "scope_1379"},
                      "allocation_usd": "1"}],
        rationale=f"Outcome report {unknown} is unknown and not settled.")
    agent, client, _ = make_agent(store, tmp_path, [bad, still_invalid])
    result = agent.run("case_36")
    assert len(client.calls) == 2
    assert result.status == "blocked"
    assert result.validation_status != "passed"
    assert result.validation_errors


def test_case88_payload_allowlist_contains_only_provenance_record_ids(store):
    from agent.evidence_context import build_evidence_context

    payload = build_evidence_context(store, "case_88").evidence_payload()
    found = set()

    def collect(value):
        if isinstance(value, dict):
            provenance = value.get("provenance")
            if isinstance(provenance, dict) and provenance.get("record_id"):
                found.add(provenance["record_id"])
            for child in value.values():
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    collect({key: value for key, value in payload.items()
             if key not in {"allowed_source_record_ids", "evidence_semantics"}})
    expected = found | {"case_88:question"}
    assert payload["request_source_id"] == "case_88:question"
    assert payload["allowed_source_record_ids"] == sorted(expected)
    assert "ad-limit_13" in expected
    assert not ({"delivery_report", "outcome_reports", "secondary_reports", "evidence_semantics",
                 "delivery_report.sqlite", "outcome_reports.sqlite", "secondary_reports.sqlite"}
                & set(payload["allowed_source_record_ids"]))


def test_validator_rejects_section_and_table_names_but_accepts_real_report_ids():
    from agent.decision_validator import validate_decision
    from test_agent_foundation import _simple_decision, context, record

    ctx = context(outcomes=[record(report_id="outcome-r1")],
                  secondary=[record(report_id="secondary-r1", stage="outcome")])
    valid = _simple_decision(ctx, refs=("outcome-r1", "secondary-r1", "case_1:question"))
    assert not any("absent from this case context" in error for error in validate_decision(valid, ctx))
    for fake_id in ("delivery_report", "outcome_reports", "secondary_reports", "evidence_semantics", "ad_limits"):
        invalid = _simple_decision(ctx, refs=(fake_id,))
        errors = validate_decision(invalid, ctx)
        assert any(f"{fake_id!r} is absent from this case context" in error for error in errors)


def test_case88_unsettled_outcomes_remain_unconfirmed_in_payload_and_metrics(store):
    from agent.evidence_context import build_evidence_context
    from agent.status_mapping import map_or_unavailable

    context = build_evidence_context(store, "case_88")
    records = [item for item in (*context.outcomes, *context.secondary_metrics)
               if item.measurement_availability == "measured" and item.status == "unknown"]
    outcome_records = [item for item in records if item in context.outcomes]
    secondary_records = [item for item in records if item in context.secondary_metrics]
    assert outcome_records and secondary_records
    for record in records:
        assert map_or_unavailable(record.status, measurement_available=True, is_forecast=False) == "unavailable"
        evidence_family = "outcomes" if record in context.outcomes else "secondary_metrics"
        payload_record = next(item for item in context.evidence_payload()[evidence_family]
                              if item["report_id"] == record.report_id)
        assert payload_record["status"] == "unknown"


def test_case88_rationale_distinguishes_cap_and_test_costs_with_record_citations(store, tmp_path):
    from agent.evidence_context import build_evidence_context

    context = build_evidence_context(store, "case_88")
    outcome_ids = sorted(row.provenance.record_id for row in context.outcomes
                         if row.event == context.request.success_event and row.status == "unknown")
    secondary_ids = sorted(row.provenance.record_id for row in context.secondary_metrics
                           if row.metric == context.request.secondary_metric and row.status == "unknown")
    rationale = (
        "ad-limit_13 has target_status conflicting and is the $81 maximum spending cap for the current rollout placement, not authorization to spend $81. "
        "The separate New York test is $22 per arm plus $6 setup, and those prices are test-only. "
        f"The qualifying outcomes remain unsettled in {', '.join(outcome_ids)}. "
        f"The secondary metric remains unknown in {', '.join(secondary_ids)}. No allocation is supported.")
    refs = [{"source_id": source_id, "detail": "Canonical Case 88 evidence"}
            for source_id in ["ad-limit_13", *outcome_ids, *secondary_ids]]
    agent, _, _ = make_agent(store, tmp_path, [proposal_json(rationale=rationale, evidence_refs=refs)])
    result = agent.run("case_88")
    assert result.status == "abstained"
    final_refs = {item.source_id for item in result.decision.evidence_refs}
    assert {"ad-limit_13", *outcome_ids, *secondary_ids}.issubset(final_refs)
    assert "$81 maximum spending cap" in result.decision.rationale
    assert "$22 per arm plus $6 setup" in result.decision.rationale


def test_case88_material_rationale_claims_require_source_citations(store, tmp_path):
    from agent.evidence_context import build_evidence_context

    context = build_evidence_context(store, "case_88")
    rationale = (
        "ad-limit_13 has target_status conflicting and is the $81 maximum spending cap for the current rollout placement, not authorization to spend $81. "
        "The separate New York test is $22 per arm plus $6 setup and is test-only. "
        "Qualifying outcomes remain unsettled, and the secondary metric remains unknown.")
    repaired_rationale = (
        "ad-limit_13 has target_status conflicting and is the $81 maximum spending cap for the current rollout placement, not authorization to spend $81. "
        "The separate New York test is $22 per arm plus $6 setup and is test-only. "
        "Qualifying outcomes remain unsettled and secondary evidence remains unknown. No allocation is supported.")
    agent, _, _ = make_agent(store, tmp_path, [proposal_json(rationale=rationale),
                                                  proposal_json(rationale=repaired_rationale)])
    proposal = CampaignProposal.model_validate(json.loads(proposal_json(rationale=rationale)))
    errors = agent._proposal_safety_errors(proposal, context)
    assert any("ad-limit_13" in error and "evidence_refs_json" in error for error in errors)
    assert any("outcome report citations" in error for error in errors)
    assert any("secondary report citations" in error for error in errors)
    result = agent.run("case_88")
    assert result.status == "abstained"
    assert result.validation_status == "passed"
    assert result.decision.allocations == []
    assert "No allocation is made because the model proposal failed" in result.decision.rationale
    assert result.trace["proposal_recovery"]["outcome"] == "recovered"


def test_case88_invalid_citation_proposal_recovers_to_cited_zero_budget_abstention(store, tmp_path):
    from agent.evidence_context import build_evidence_context

    context = build_evidence_context(store, "case_88")
    empty_citation_proposal = proposal_json(rationale=(
        "Qualifying outcomes are unsettled, the secondary metric is unknown, and ad-limit_13 is test pricing."))
    outcome_ids = sorted(row.provenance.record_id for row in context.outcomes
                         if row.event == context.request.success_event and row.status == "unknown")
    secondary_ids = sorted(row.provenance.record_id for row in context.secondary_metrics
                           if row.metric == context.request.secondary_metric and row.status == "unknown")
    corrected = (
        "ad-limit_13 has target_status conflicting and is the $81 maximum spending cap for the current rollout placement, not authorization to spend $81. "
        "The separate New York test is $22 per arm plus $6 setup and is test-only. "
        f"Qualifying outcomes are unsettled in {', '.join(outcome_ids)}. "
        f"The secondary metric is unknown in {', '.join(secondary_ids)}. "
        "The full $166 budget remains unallocated.")
    refs = [{"source_id": source_id, "detail": "Canonical case evidence"}
            for source_id in ["ad-limit_13", *outcome_ids, *secondary_ids]]
    agent, _, _ = make_agent(store, tmp_path, [empty_citation_proposal,
        proposal_json(rationale=corrected, evidence_refs=refs)])
    result = agent.run("case_88")
    assert result.status == "abstained"
    assert result.validation_status == "passed"
    assert result.decision.allocations == []
    assert result.decision.unallocated_budget_usd == context.request.budget_usd == Decimal("166")
    refs = {item.source_id for item in result.decision.evidence_refs}
    expected_outcomes = {row.provenance.record_id for row in context.outcomes
                         if row.event == context.request.success_event and row.status == "unknown"}
    expected_secondary = {row.provenance.record_id for row in context.secondary_metrics
                          if row.metric == context.request.secondary_metric and row.status == "unknown"}
    assert "ad-limit_13" in refs
    assert expected_outcomes.issubset(refs)
    assert expected_secondary.issubset(refs)
    assert "target_status conflicting" in result.decision.rationale
    assert "test-only" in result.decision.rationale
    assert "$166" in result.decision.rationale
    assert "campaign budget of $600" not in result.decision.rationale
    assert result.trace["model_requests"][1]["validation_repair"] is True
    recorded_errors = result.trace["model_requests"][1]["validation_feedback_errors"]
    assert recorded_errors
    assert "confirmed requests" not in result.decision.rationale.lower()
    from agent.decision_validator import validate_decision
    assert not validate_decision(result.decision, context)


def test_case88_noncanonical_budget_claim_is_rejected(store, tmp_path):
    from agent.evidence_context import build_evidence_context

    context = build_evidence_context(store, "case_88")
    proposal = CampaignProposal.model_validate(json.loads(proposal_json(
        rationale="The total campaign budget of $600 remains unallocated.")))
    agent, _, _ = make_agent(store, tmp_path, [proposal.model_dump_json(),
                                                  proposal_json(rationale="No allocation is supported." )])
    errors = agent._proposal_safety_errors(proposal, context)
    assert any("differs from canonical request budget $166" in error for error in errors)


def test_case88_positive_allocation_with_spending_policy_errors_is_not_recovered(store, tmp_path):
    from agent.evidence_context import build_evidence_context

    context = build_evidence_context(store, "case_88")
    proposal = proposal_json(
        allocations=[{"ad_variant_id": "ad_01", "scope": {"scope_id": "scope_289"},
                      "allocation_usd": "81"}],
        rationale="ad-limit_13 has target_status conflicting and is the $81 maximum cap; no authorization.")
    agent, _, _ = make_agent(store, tmp_path, [proposal])
    result = agent.run("case_88")
    assert result.status == "blocked"
    assert result.trace.get("proposal_recovery") is None
    assert any("no source that supports a proposed spend amount" in error
               for error in result.validation_errors)


def test_evidence_context_integrity_failure_is_not_recovered_as_abstention(store, tmp_path):
    agent, _, _ = make_agent(store, tmp_path, [proposal_json()])

    def broken_context(*_args, **_kwargs):
        raise RuntimeError("synthetic evidence provenance failure")

    agent.context_builder = broken_context
    result = agent.run("case_37")
    assert result.status == "failed"
    assert result.decision is None
    assert result.trace.get("proposal_recovery") is None
    assert "synthetic evidence provenance failure" in result.error


def test_case88_cited_but_misclassified_ad_limit_pricing_is_rejected(store, tmp_path):
    from agent.evidence_context import build_evidence_context

    context = build_evidence_context(store, "case_88")
    rationale = (
        "ad-limit_13 has target_status conflicting and is the $81 current rollout cap, not authorization to spend that amount, and its test-only pricing is $22 per arm plus $6 setup. "
        "No allocation is supported.")
    proposal = CampaignProposal.model_validate(json.loads(proposal_json(
        rationale=rationale,
        evidence_refs=[{"source_id": "ad-limit_13", "detail": "Placement clearance"}])))
    outcome_ids = sorted(row.provenance.record_id for row in context.outcomes
                         if row.event == context.request.success_event and row.status == "unknown")
    secondary_ids = sorted(row.provenance.record_id for row in context.secondary_metrics
                           if row.metric == context.request.secondary_metric and row.status == "unknown")
    corrected_rationale = (
        "ad-limit_13 has target_status conflicting and is the $81 maximum spending cap for the current rollout placement, not authorization to spend $81. "
        "The separate New York test has $22 per arm plus $6 setup and is test-only. "
        f"Unknown qualifying outcomes are reported in {', '.join(outcome_ids)}. "
        f"Unknown secondary evidence is reported in {', '.join(secondary_ids)}. No allocation is supported.")
    corrected_refs = [{"source_id": source_id, "detail": "Canonical evidence"}
                      for source_id in ["ad-limit_13", *outcome_ids, *secondary_ids]]
    agent, _, _ = make_agent(store, tmp_path, [proposal.model_dump_json(),
        proposal_json(rationale=corrected_rationale, evidence_refs=corrected_refs)])
    errors = agent._proposal_safety_errors(proposal, context)
    assert any("keep the $22/$6 test pricing separate" in error for error in errors)
    result = agent.run("case_88")
    assert result.status == "abstained"
    assert result.validation_status == "passed"
    assert "target_status conflicting" in result.decision.rationale
    assert "The separate New York test has $22 per arm plus $6 setup" in result.decision.rationale


def test_case88_report_ids_must_appear_in_rationale_not_only_refs(store, tmp_path):
    from agent.evidence_context import build_evidence_context

    context = build_evidence_context(store, "case_88")
    ids = [row.provenance.record_id for row in context.outcomes
           if row.event == context.request.success_event and row.status == "unknown"]
    ids.extend(row.provenance.record_id for row in context.secondary_metrics
               if row.metric == context.request.secondary_metric and row.status == "unknown")
    rationale = "ad-limit_13 has target_status conflicting and is the $81 cap, not authorization. The separate $22 per arm plus $6 setup test is test-only. " \
                "Outcome evidence is unsettled and the secondary metric remains unknown."
    refs = [{"source_id": "ad-limit_13", "detail": "Placement cap"},
            *[{"source_id": source_id, "detail": "Report"} for source_id in ids]]
    proposal = CampaignProposal.model_validate(json.loads(proposal_json(rationale=rationale, evidence_refs=refs)))
    agent, _, _ = make_agent(store, tmp_path, [proposal.model_dump_json()])
    errors = agent._proposal_safety_errors(proposal, context)
    assert any("without naming outcome report IDs" in error for error in errors)
    assert any("without naming secondary report IDs" in error for error in errors)


def test_case88_delivery_count_cannot_be_described_as_confirmed_outcomes(store, tmp_path):
    from agent.evidence_context import build_evidence_context

    context = build_evidence_context(store, "case_88")
    proposal = CampaignProposal.model_validate(json.loads(proposal_json(
        rationale="delivery_753 reports 21 confirmed qualifying requests.")))
    agent, _, _ = make_agent(store, tmp_path, [proposal.model_dump_json()])
    errors = agent._proposal_safety_errors(proposal, context)
    assert any("cannot use delivery record delivery_753 as proof" in error for error in errors)


def test_case88_delivery_ids_cannot_replace_unknown_outcome_report_citations(store, tmp_path):
    from agent.evidence_context import build_evidence_context

    context = build_evidence_context(store, "case_88")
    delivery_ids = [row.delivery_id for row in context.delivery[:3]]
    wrong_refs = [{"source_id": value, "detail": "Delivery record"} for value in delivery_ids]
    rationale = ("ad-limit_13 has target_status conflicting and is the $81 maximum spending cap for the current rollout placement, not authorization to spend $81. "
                 "The separate New York test is $22 per arm plus $6 setup and is test-only. "
                 "Qualifying outcomes are unsettled based on " + ", ".join(delivery_ids) + ".")
    agent, _, _ = make_agent(store, tmp_path, [proposal_json(rationale=rationale, evidence_refs=wrong_refs)])
    proposal = CampaignProposal.model_validate(json.loads(proposal_json(rationale=rationale, evidence_refs=wrong_refs)))
    errors = agent._proposal_safety_errors(proposal, context)
    assert any("missing outcome report citations" in error for error in errors)
    assert any("cannot use delivery record delivery_753 as proof" in error for error in errors)


def test_case37_request_citation_requires_exact_allowlisted_question_source(store):
    from agent.decision_validator import validate_decision
    from agent.evidence_context import allowed_source_record_ids, build_evidence_context
    from agent.schemas import EvidenceReference

    context = build_evidence_context(store, "case_37")
    allowed = allowed_source_record_ids(context)
    assert "case_37:question" in allowed
    assert "case_37" not in allowed
    valid = CampaignAgent._abstention(context, "No supported allocation.")
    assert valid.evidence_refs[0].source_id == "case_37:question"
    valid = valid.model_copy(update={"evidence_refs": [
        *valid.evidence_refs,
        EvidenceReference(source_id=context.brief.provenance.record_id, detail="Verified campaign brief"),
    ]})
    assert not validate_decision(valid, context)

    other_context = build_evidence_context(store, "case_38")
    other_case_id = "case_38:question"
    assert other_case_id in allowed_source_record_ids(other_context)
    assert other_case_id not in allowed
    for invalid_id in ("case_37", other_case_id, "invented-evidence-id", "outcome_reports"):
        invalid = valid.model_copy(update={"evidence_refs": [
            EvidenceReference(source_id=invalid_id, detail="Untrusted model citation")
        ]})
        errors = validate_decision(invalid, context)
        assert any(f"evidence reference {invalid_id!r} is absent from this case context" in error
                   for error in errors)


def test_canonical_case_is_pinned_in_all_tool_calls(store, tmp_path):
    agent, _, _ = make_agent(store, tmp_path, [proposal_json()])
    agent.run("case_36")
    with pytest.raises(Exception, match="pinned to canonical case"):
        agent.tool_registry.execute("get_case_scope", {"case_id": "case_37"})


def test_metrics_are_calculated_and_unconfirmed_performance_blocks_funding(store, tmp_path):
    allocation = {"ad_variant_id": "ad_09", "scope": {"scope_id": "scope_1379"}, "allocation_usd": "125"}
    citations = [{"source_id": "ad_09", "detail": "Campaign-owned ad candidate"},
                 {"source_id": "scope_1379", "detail": "Eligible placement scope"}]
    agent, client, provider = make_agent(store, tmp_path, [proposal_json(allocations=[allocation], evidence_refs=citations)])
    result = agent.run("case_36")
    assert result.status == "blocked"
    assert result.decision is not None
    assert result.decision.unallocated_budget_usd == 0
    placement = result.decision.decision_metrics[0]
    assert placement.primary.name == "net_value"
    assert placement.primary.status == "unavailable"
    assert placement.primary.value is None
    assert placement.secondary.name == "late_gift_fulfillment_rate"
    assert placement.spend_usd == Decimal("1340.64")
    refs = {entry.source_id for entry in result.decision.evidence_refs}
    assert "outcome-report_4980" in refs
    assert "case_36:question" in refs
    assert result.usage["request_count"] == 2
    assert result.usage["prompt_tokens"] == 17
    assert result.usage["completion_tokens"] == 9
    assert result.usage["cost_usd"] is None
    assert any("objective and request do not support a qualified funding recommendation" in error
               for error in result.validation_errors)
    assert any("secondary evidence is" in error and
               ("explicit prerequisite cannot be verified" in error or "compliance is unverified" in error)
               for error in result.validation_errors)


def test_unsupported_hard_constraints_block_before_model_generation(store, tmp_path):
    agent, client, _ = make_agent(store, tmp_path, [])
    result = agent.run("case_52")
    assert result.status == "blocked"
    assert result.decision is not None and result.decision.allocations == []
    assert result.validation_errors
    assert "cannot validate explicit question constraint safely" in " ".join(result.validation_errors)
    assert client.calls == []
    assert result.trace["validation_status"] == "blocked"
    assert result.validation_status == "blocked"


def test_invalid_structured_responses_get_one_bounded_repair_attempt(store, tmp_path):
    agent, client, provider = make_agent(store, tmp_path, ["{bad", "{bad"], max_proposal_attempts=2)
    result = agent.run("case_36")
    assert result.status == "failed"
    assert result.validation_status == "not_run"
    assert result.trace["validation_status"] == result.validation_status
    assert len(client.calls) == 2
    assert provider.usage.request_count == 2
    assert provider.usage.retry_count == 1
    assert result.error and "CampaignProposal" in result.error
    assert len(result.trace["model_requests"]) == 2
    first, second = result.trace["model_requests"]
    assert first["messages"] == second["messages"]
    assert first["response_schema"] == second["response_schema"]
    assert client.calls[0]["format"] == client.calls[1]["format"]
    assert first["messages"][0]["role"] == "system"
    assert first["messages"][1]["role"] == "user"
    assert first["outcome"] == "invalid_response"
    assert second["outcome"] == "invalid_response"
    assert first["response_diagnostics"] == {
        "done_reason": "stop", "generated_token_count": 9,
        "content_length": len("{bad"),
    }
    first_response = first["provider_attempts"][0]["response"]
    assert first_response["message"]["content"] == "{bad"
    assert "thinking" not in first_response["message"]


def test_provider_retry_is_traced_and_usage_is_actual(store, tmp_path):
    agent, client, provider = make_agent(
        store, tmp_path, [httpx.TimeoutException("first attempt timeout"), proposal_json()], retries=1)
    result = agent.run("case_36")
    assert result.status == "abstained"
    assert provider.usage.request_count == 2
    assert provider.usage.failed_request_count == 1
    assert provider.usage.successful_request_count == 1
    assert provider.usage.retry_count == 1
    attempts = result.trace["model_requests"][0]["provider_attempts"]
    assert [attempt["retry"] for attempt in attempts] == [False, True]
    assert "TimeoutException" in attempts[0]["error"]
    assert attempts[0]["request_duration_ns"] >= 0


def test_exhausted_connection_retries_are_failed_not_abstained(store, tmp_path):
    agent, client, provider = make_agent(
        store, tmp_path, [httpx.TimeoutException("timeout 1"), httpx.TimeoutException("timeout 2")], retries=1)
    result = agent.run("case_36")
    assert result.status == "failed"
    assert result.decision is None
    assert provider.usage.request_count == 2
    assert provider.usage.failed_request_count == 2
    assert provider.usage.successful_request_count == 0
    assert result.trace["usage"]["cost_usd"] is None


def test_unknown_case_is_rejected_before_any_model_activity(store, tmp_path):
    agent, client, _ = make_agent(store, tmp_path, [])
    with pytest.raises(Exception, match="Unknown case_id"):
        agent.run("case_999999")
    assert client.calls == []


def test_visual_creative_claims_fail_closed(store, tmp_path):
    proposal = {
        "allocations": [],
        "required_market_coverage": [],
        "creative_recommendations": [{"ad_variant_id": "ad_09", "element": "video opening",
            "proposed_change": "Show a red bicycle", "reference": "00:03", "reason": "Visual review",
            "source_id": "ad_09"}],
        "evidence_refs": [], "rationale": "Test only.",
    }
    agent, _, _ = make_agent(store, tmp_path, [json.dumps(proposal)])
    result = agent.run("case_36")
    assert result.status == "blocked"
    assert any("not textually inspectable" in error for error in result.validation_errors)


def test_unknown_allocation_ids_are_rejected_by_independent_validator(store, tmp_path):
    bad = {"ad_variant_id": "ad_not_in_case", "scope": {"scope_id": "scope_1379"}, "allocation_usd": "1"}
    agent, _, _ = make_agent(store, tmp_path, [proposal_json(allocations=[bad])])
    result = agent.run("case_36")
    assert result.status == "blocked"
    assert result.validation_errors
    assert any("non-campaign ad" in error for error in result.validation_errors)


def test_budget_violation_is_blocked_without_silently_repairing(store, tmp_path):
    over = {"ad_variant_id": "ad_09", "scope": {"scope_id": "scope_1379"}, "allocation_usd": "126"}
    citations = [{"source_id": "ad_09", "detail": "Campaign-owned ad candidate"},
                 {"source_id": "scope_1379", "detail": "Eligible placement scope"}]
    agent, _, _ = make_agent(store, tmp_path, [proposal_json(allocations=[over], evidence_refs=citations)])
    result = agent.run("case_36")
    assert result.status == "blocked"
    assert result.decision is None
    assert any("exceeds canonical budget" in error for error in result.validation_errors)
    assert result.trace["model_requests"][0]["structured_result"]["allocations"][0]["allocation_usd"] == "126"


def test_confirmed_secondary_limit_failure_blocks_funding(store, tmp_path, monkeypatch):
    from agent.metrics import MetricResult
    import agent.campaign_agent as agent_module
    import agent.decision_validator as validator_module

    failed_rate = MetricResult("late_gift_fulfillment_rate", Decimal("12"), "percent", "confirmed",
                               "Confirmed rate exceeds requested limit.", ("secondary-report_2383",),
                               "<=", Decimal("6"), False)
    monkeypatch.setattr(agent_module, "calculate_secondary_metric", lambda *args: failed_rate)
    monkeypatch.setattr(validator_module, "calculate_secondary_metric", lambda *args: failed_rate)
    allocation = {"ad_variant_id": "ad_09", "scope": {"scope_id": "scope_1379"}, "allocation_usd": "125"}
    citations = [{"source_id": "ad_09", "detail": "Campaign-owned ad candidate"},
                 {"source_id": "scope_1379", "detail": "Eligible placement scope"}]
    agent, _, _ = make_agent(store, tmp_path, [proposal_json(allocations=[allocation], evidence_refs=citations)])
    result = agent.run("case_36")
    assert result.status == "blocked"
    assert any("confirmed secondary metric fails" in error for error in result.validation_errors)


def _synthetic_metrics(monkeypatch, *, primary_status="confirmed", secondary_status="confirmed",
                       secondary_meets=True, primary_refs=()):
    """Install explicitly synthetic metric results; these are not dataset evidence."""
    from agent.metrics import MetricResult
    import agent.campaign_agent as agent_module
    import agent.decision_validator as validator_module

    def primary(*args):
        context, ad_id, scope_id = args[:3]
        delivery_ids = {row.delivery_id for row in context.delivery
                        if row.ad_id == ad_id and row.scope_id == scope_id}
        source_refs = tuple(primary_refs) or tuple(
            row.report_id for row in context.outcomes
            if row.delivery_id in delivery_ids and row.event == context.request.success_event
            and row.stage == "outcome")
        return MetricResult("cost_per_outcome", Decimal("7.5") if primary_status == "confirmed" else None,
                            "USD", primary_status, "SYNTHETIC TEST METRIC ONLY", source_refs)

    def secondary(*args):
        value = Decimal("4") if secondary_status == "confirmed" else None
        return MetricResult("seven_day_uninstall_rate", value, "percent", secondary_status,
                            "SYNTHETIC TEST METRIC ONLY", (), "<=", Decimal("10"),
                            secondary_meets if secondary_status == "confirmed" else None)

    monkeypatch.setattr(agent_module, "calculate_cost_per_outcome", primary)
    monkeypatch.setattr(validator_module, "calculate_cost_per_outcome", primary)
    monkeypatch.setattr(agent_module, "calculate_secondary_metric", secondary)
    monkeypatch.setattr(validator_module, "calculate_secondary_metric", secondary)
    return primary, secondary


def _funded_proposal(context, *, rationale="Synthetic test fixture: observed metrics support a cautious reservation."):
    pair = None
    for ad in context.campaign_ads:
        if not ad.allocation_candidate or ad.campaign_id != context.request.campaign_id:
            continue
        for scope in context.scopes:
            if not scope.eligible or scope.scope_kind != "eligible":
                continue
            delivery_ids = {row.delivery_id for row in context.delivery
                            if row.ad_id == ad.ad_id and row.scope_id == scope.scope_id
                            and row.ad_source == "campaign" and row.request_campaign_match
                            and row.campaign_id == context.request.campaign_id
                            and row.scope_eligible is True}
            if any(row.delivery_id in delivery_ids and row.event == context.request.success_event
                   and row.stage == "outcome" for row in context.outcomes):
                pair = ad, scope
                break
        if pair:
            break
    ad, scope = pair or (next(ad for ad in context.campaign_ads if ad.allocation_candidate),
                         next(scope for scope in context.scopes if scope.eligible))
    evidence_refs = [
        {"source_id": ad.provenance.record_id, "detail": "Synthetic fixture: campaign ad provenance"},
        {"source_id": scope.provenance.record_id, "detail": "Synthetic fixture: eligible scope provenance"},
    ]
    rationale_lower = rationale.casefold()
    if "outcome" in rationale_lower and any(word in rationale_lower for word in
                                             ("unknown", "unsettled", "unconfirmed", "unavailable", "pending")):
        rows = [row for row in context.outcomes if row.event == context.request.success_event
                and row.stage == "outcome" and row.status in {"unknown", "pending", "partial_window", "unavailable"}]
        ids = sorted({row.provenance.record_id for row in rows if row.provenance.record_id})
        evidence_refs.extend({"source_id": source_id, "detail": "Canonical qualifying outcome report"}
                             for source_id in ids)
        if ids and not any(source_id in rationale for source_id in ids):
            rationale += " Qualifying outcome reports: " + ", ".join(ids) + "."
    if ("secondary" in rationale_lower or context.request.secondary_metric.casefold() in rationale_lower) and any(
            word in rationale_lower for word in ("unknown", "unsettled", "unconfirmed", "unavailable", "pending")):
        rows = [row for row in context.secondary_metrics if row.metric == context.request.secondary_metric
                and row.status in {"unknown", "pending", "partial_window", "unavailable"}]
        ids = sorted({row.provenance.record_id for row in rows if row.provenance.record_id})
        evidence_refs.extend({"source_id": source_id, "detail": "Canonical secondary report"}
                             for source_id in ids)
        if ids and not any(source_id in rationale for source_id in ids):
            rationale += " Secondary reports: " + ", ".join(ids) + "."
    return proposal_json(
        allocations=[{"ad_variant_id": ad.ad_id, "scope": {"scope_id": scope.scope_id}, "allocation_usd": "10"}],
        evidence_refs=evidence_refs, rationale=rationale)


def _allow_synthetic_amount_basis(monkeypatch, context, amount=Decimal("10")):
    """Test-only, explicitly synthetic fixed amount source for pipeline mechanics."""
    import agent.amount_basis as amount_basis_module
    import agent.campaign_agent as campaign_module
    import agent.decision_validator as validator_module
    from agent.amount_basis import AmountSemantics, RequestFixedReservation
    source_id = context.request.case_id + ":question"
    basis = RequestFixedReservation(
        case_id=context.request.case_id, amount=amount, currency="USD",
        semantics=AmountSemantics.FIXED, source_db="marketing_requests.csv",
        source_table="marketing_requests", source_id=source_id,
        source_text="SYNTHETIC TEST AMOUNT BASIS ONLY; no claim about challenge data",
        reported_on=None, effective_on=None, applicable=True, conflict=False,
        provenance=(source_id,))
    resolver = lambda _ctx, _ad, _scope, proposed: (basis,) if proposed == amount else ()
    monkeypatch.setattr(amount_basis_module, "fixed_allocation_basis", resolver)
    monkeypatch.setattr(campaign_module, "fixed_allocation_basis", resolver)
    monkeypatch.setattr(validator_module, "fixed_allocation_basis", resolver)


def test_synthetic_end_to_end_funded_decision_is_independently_validated(store, tmp_path, monkeypatch):
    """Synthetic metric stubs verify pipeline mechanics, not real performance."""
    _synthetic_metrics(monkeypatch)
    captured = {}
    def capture_context(store, case_id, **kwargs):
        from agent.evidence_context import build_evidence_context
        context = build_evidence_context(store, case_id, **kwargs)
        captured["context"] = context
        return context
    # case_37 has an evidence-conditioned cost objective and no unsupported constraint.
    context = capture_context(store, "case_37")
    _allow_synthetic_amount_basis(monkeypatch, context)
    proposal = _funded_proposal(context)
    agent, _, _ = make_agent(store, tmp_path, [proposal])
    agent.context_builder = capture_context
    result = agent.run("case_37")
    assert result.status == "validated", result.validation_errors
    assert result.validation_status == "passed"
    assert result.trace["validation_status"] == "passed"
    assert len(result.decision.allocations) == 1
    assert result.decision.allocations[0].allocation_usd == Decimal("10")
    assert result.decision.unallocated_budget_usd == context.request.budget_usd - Decimal("10")
    refs = {item.source_id for item in result.decision.evidence_refs}
    assert {ad.provenance.record_id for ad in context.campaign_ads if ad.allocation_candidate}.intersection(refs)
    assert {scope.provenance.record_id for scope in context.scopes if scope.eligible}.intersection(refs)
    assert result.trace["evidence_refs"] == sorted(refs)
    assert result.trace_path.is_file()


def test_case37_actual_evidence_cannot_support_arbitrary_one_dollar_allocation(store, tmp_path):
    from agent.evidence_context import build_evidence_context
    from agent.metrics import calculate_cost_per_outcome, calculate_secondary_metric
    from agent.hard_constraints import resolve_signed_activation_quotes
    context = build_evidence_context(store, "case_37")
    ad = next(ad for ad in context.campaign_ads if ad.ad_id == "ad_97")
    scope = next(scope for scope in context.scopes if scope.scope_id == "scope_655")
    primary = calculate_cost_per_outcome(context, ad.ad_id, scope.scope_id)
    secondary = calculate_secondary_metric(context, ad.ad_id, scope.scope_id)
    assert primary.status == "unavailable" and "outcome-report_2770" in primary.evidence_refs
    assert secondary.status == "unavailable" and "secondary-report_1384" in secondary.evidence_refs
    assert not resolve_signed_activation_quotes(context)
    proposal = proposal_json(
        allocations=[{"ad_variant_id": "ad_97", "scope": {"scope_id": "scope_655"}, "allocation_usd": "1"}],
        evidence_refs=[{"source_id": ad.provenance.record_id, "detail": "Campaign ad"},
                       {"source_id": scope.provenance.record_id, "detail": "Eligible scope"},
                       {"source_id": "outcome-report_2770", "detail": "Outcome remains unsettled"},
                       {"source_id": "secondary-report_1384", "detail": "Secondary compliance unavailable"}],
        rationale=("Outcome evidence is unsettled in outcome-report_2770 and the secondary rate is unavailable in "
                   "secondary-report_1384; no confirmed cost or compliance is claimed."))
    agent, _, _ = make_agent(store, tmp_path, [proposal, proposal_json(
        rationale="No allocation: no source supports a proposed spend amount and performance evidence remains unavailable.")])
    result = agent.run("case_37")
    assert result.status == "abstained", result.validation_errors
    assert result.decision.allocations == []
    assert result.decision.unallocated_budget_usd == Decimal("130")
    assert "no source supports a proposed spend amount" in result.decision.rationale
    assert result.trace["model_requests"]  # rejected candidate remains auditable in the trace
    refs = {item["source_id"] for item in result.trace["model_requests"][0]["structured_result"]["evidence_refs"]}
    assert {"outcome-report_2770", "secondary-report_1384"}.issubset(refs)


def test_explicit_unknown_primary_permission_allows_only_a_qualified_synthetic_case(store, tmp_path, monkeypatch):
    from dataclasses import replace
    from datetime import date
    from types import SimpleNamespace
    from agent.evidence_context import build_evidence_context
    import agent.decision_validator as validator_module
    import agent.campaign_agent as campaign_module
    from agent.amount_basis import AmountSemantics, SignedActivationQuote
    context = build_evidence_context(store, "case_37")
    proposal_data = json.loads(_funded_proposal(context, rationale=(
        "Synthetic scenario: outcome evidence is unavailable and remains unconfirmed. "
        "The placement-specific evidence supports the selection; the documented synthetic "
        "amount basis supports a $10 reservation.")))
    selected = proposal_data["allocations"][0]
    selected_ad, selected_scope = selected["ad_variant_id"], selected["scope"]["scope_id"]
    delivery_ids = {row.delivery_id for row in context.delivery
                    if row.ad_id == selected_ad and row.scope_id == selected_scope}
    source = next(row.report_id for row in context.outcomes
                  if row.delivery_id in delivery_ids and row.event == context.request.success_event
                  and row.stage == "outcome")
    _synthetic_metrics(monkeypatch, primary_status="unavailable", primary_refs=(source,))
    amount_source = context.ad_constraints[0].provenance.record_id
    quote = SignedActivationQuote(
        case_id="case_37", ad_id=selected_ad, scope_id=selected_scope,
        amount=Decimal("10"), currency="USD", semantics=AmountSemantics.FIXED,
        source_db="ad_limits.sqlite", source_table="ad_limits", source_id=amount_source,
        source_text="SYNTHETIC TEST AMOUNT BASIS ONLY", reported_on=date(2026, 1, 1),
        effective_on=date(2026, 1, 1), applicable=True, conflict=False,
        provenance=(amount_source,), indivisible=False)
    synthetic_basis = lambda _context, _ad, _scope, _amount: (quote,)
    monkeypatch.setattr(validator_module, "fixed_allocation_basis", synthetic_basis)
    monkeypatch.setattr(campaign_module, "fixed_allocation_basis", synthetic_basis)
    def permitted_context(store, case_id, **kwargs):
        original = build_evidence_context(store, case_id, **kwargs)
        request = original.request.model_copy(update={"question": original.request.question +
            " Unknown primary outcome evidence may still support a qualified funding recommendation "
            "when placement evidence and a documented amount basis support it."})
        return replace(original, request=request)
    proposal_data["evidence_refs"].append({"source_id": amount_source,
        "detail": "SYNTHETIC TEST AMOUNT BASIS ONLY; not a dataset quote claim"})
    proposal = json.dumps(proposal_data)
    agent, _, _ = make_agent(store, tmp_path, [proposal])
    agent.context_builder = permitted_context
    result = agent.run("case_37")
    assert result.status == "validated"
    assert result.decision.decision_metrics[0].primary.status == "unavailable"


def test_independent_validator_requires_exact_funded_pair_metrics_and_provenance(store, tmp_path, monkeypatch):
    from agent.evidence_context import build_evidence_context
    from agent.decision_validator import validate_decision
    _synthetic_metrics(monkeypatch)
    context = build_evidence_context(store, "case_37")
    _allow_synthetic_amount_basis(monkeypatch, context)
    agent, _, _ = make_agent(store, tmp_path, [_funded_proposal(context)])
    accepted = agent.run("case_37")
    assert accepted.status == "validated"
    decision = accepted.decision
    row = decision.decision_metrics[0]

    missing = decision.model_copy(update={"decision_metrics": []})
    assert any("missing its primary and secondary metric coverage" in error
               for error in validate_decision(missing, context))
    duplicated = decision.model_copy(update={"decision_metrics": [row, row]})
    assert any("duplicated or conflicting metric coverage" in error
               for error in validate_decision(duplicated, context))

    wrong_ad = row.model_copy(update={"ad_variant_id": "ad_not_funded"})
    assert any("missing its primary and secondary metric coverage" in error
               for error in validate_decision(decision.model_copy(update={"decision_metrics": [wrong_ad]}), context))
    wrong_scope = row.model_copy(update={"scope": row.scope.model_copy(update={"scope_id": "scope_not_funded"})})
    assert any("missing its primary and secondary metric coverage" in error
               for error in validate_decision(decision.model_copy(update={"decision_metrics": [wrong_scope]}), context))

    absent_refs = decision.model_copy(update={"evidence_refs": []})
    assert any("missing placement evidence references" in error
               for error in validate_decision(absent_refs, context))
    bad_ref = decision.model_copy(update={"evidence_refs": [
        item.model_copy(update={"source_id": "not-in-context"}) for item in decision.evidence_refs]})
    errors = validate_decision(bad_ref, context)
    assert any("absent from this case context" in error for error in errors)
    assert any("missing placement evidence references" in error for error in errors)

    fabricated_primary = row.model_copy(update={
        "primary": row.primary.model_copy(update={"value": Decimal("999")})})
    assert any("differs from deterministic value" in error for error in validate_decision(
        decision.model_copy(update={"decision_metrics": [fabricated_primary]}), context))
    fabricated_secondary = row.model_copy(update={
        "secondary": row.secondary.model_copy(update={"value": Decimal("99")})})
    assert any("differs from deterministic value" in error for error in validate_decision(
        decision.model_copy(update={"decision_metrics": [fabricated_secondary]}), context))

    raw = decision.model_dump(mode="python", by_alias=True)
    raw["decision_metrics_json"][0].pop("primary")
    assert any("independent schema validation" in error for error in validate_decision(raw, context))
    raw = decision.model_dump(mode="python", by_alias=True)
    raw["decision_metrics_json"][0].pop("secondary")
    assert any("independent schema validation" in error for error in validate_decision(raw, context))


def test_unknown_secondary_is_null_when_request_permits_qualified_decision(store, tmp_path, monkeypatch):
    from dataclasses import replace
    from agent.evidence_context import build_evidence_context
    _synthetic_metrics(monkeypatch, secondary_status="unavailable")
    def permissive_context(store, case_id, **kwargs):
        context = build_evidence_context(store, case_id, **kwargs)
        request = context.request.model_copy(update={"question": context.request.question +
                          " If the secondary metric is unavailable, label compliance unverified and a cautious decision may proceed."})
        return replace(context, request=request)
    context = permissive_context(store, "case_37")
    _allow_synthetic_amount_basis(monkeypatch, context)
    proposal = _funded_proposal(context, rationale="The secondary rate is unavailable and compliance remains unverified.")
    agent, _, _ = make_agent(store, tmp_path, [proposal])
    agent.context_builder = permissive_context
    result = agent.run("case_37")
    assert result.status == "validated"
    secondary = result.decision.decision_metrics[0].secondary
    assert secondary.status == "unavailable" and secondary.meets_limit is None and secondary.value is None


def test_unknown_secondary_hard_prerequisite_blocks_funding(store, tmp_path, monkeypatch):
    _synthetic_metrics(monkeypatch, secondary_status="pending")
    from agent.evidence_context import build_evidence_context
    context = build_evidence_context(store, "case_63")
    proposal = _funded_proposal(context, rationale="The secondary measurement is pending and not verified.")
    agent, _, _ = make_agent(store, tmp_path, [proposal])
    result = agent.run("case_63")
    assert result.status == "blocked"
    assert any("explicit prerequisite cannot be verified" in error for error in result.validation_errors)


def test_ambiguous_unknown_secondary_prerequisite_fails_closed(store, tmp_path, monkeypatch):
    from dataclasses import replace
    from agent.evidence_context import build_evidence_context
    _synthetic_metrics(monkeypatch, secondary_status="pending")
    def ambiguous_context(store, case_id, **kwargs):
        context = build_evidence_context(store, case_id, **kwargs)
        request = context.request.model_copy(update={"question": "Fund the campaign if justified."})
        return replace(context, request=request)
    context = ambiguous_context(store, "case_37")
    proposal = _funded_proposal(context, rationale="The secondary rate is pending and remains unverified.")
    agent, _, _ = make_agent(store, tmp_path, [proposal])
    agent.context_builder = ambiguous_context
    result = agent.run("case_37")
    assert result.status == "blocked"
    assert any("ambiguous prerequisite interpretation" in error for error in result.validation_errors)


def test_minimum_confirmed_outcome_requirement_blocks_unmet_allocation(store, tmp_path, monkeypatch):
    _synthetic_metrics(monkeypatch)
    from agent.evidence_context import build_evidence_context
    context = build_evidence_context(store, "case_43")
    proposal = _funded_proposal(context)
    agent, _, _ = make_agent(store, tmp_path, [proposal])
    result = agent.run("case_43")
    assert result.status == "blocked"
    assert any("does not meet explicit minimum of 9 confirmed outcomes" in error
               for error in result.validation_errors)


def test_signed_quote_violation_remains_blocked(store, tmp_path, monkeypatch):
    _synthetic_metrics(monkeypatch)
    from agent.evidence_context import build_evidence_context
    context = build_evidence_context(store, "case_63")
    ad = next(ad for ad in context.campaign_ads if ad.ad_id == "ad_28")
    scope = next(scope for scope in context.scopes if scope.scope_id == "scope_345")
    proposal = proposal_json(allocations=[{"ad_variant_id": ad.ad_id,
                        "scope": {"scope_id": scope.scope_id}, "allocation_usd": "1"}],
        evidence_refs=[{"source_id": ad.provenance.record_id, "detail": "Campaign ad"},
                       {"source_id": scope.provenance.record_id, "detail": "Eligible scope"}],
        rationale="Synthetic quote regression.")
    agent, _, _ = make_agent(store, tmp_path, [proposal])
    result = agent.run("case_63")
    assert result.status == "blocked"
    assert any("activation quote violation" in error for error in result.validation_errors)


def test_requested_real_case_assessments_use_mocked_model_and_supplied_evidence(store, tmp_path):
    """No metric records are changed; only model proposals are scripted."""
    empty = proposal_json()
    assessments = {}
    for case_id in ("case_59", "case_63", "case_88", "case_43", "case_52"):
        agent, client, _ = make_agent(store, tmp_path / case_id, [] if case_id == "case_52" else [empty])
        result = agent.run(case_id)
        assessments[case_id] = result.status
        assert result.trace_path.is_file()
        if case_id == "case_52":
            assert client.calls == []
    from agent.evidence_context import build_evidence_context
    case37_context = build_evidence_context(store, "case_37")
    case37_outcomes = [row.provenance.record_id for row in case37_context.outcomes
                       if row.event == case37_context.request.success_event
                       and row.status in {"unknown", "pending", "partial_window", "unavailable"}]
    case37_secondary = [row.provenance.record_id for row in case37_context.secondary_metrics
                        if row.metric == case37_context.request.secondary_metric
                        and row.status in {"unknown", "pending", "partial_window", "unavailable"}]
    case37_refs = [{"source_id": source_id, "detail": "Canonical unsettled report"}
                   for source_id in [*case37_outcomes, *case37_secondary]]
    case37_abstention = proposal_json(evidence_refs=case37_refs, rationale=(
        "The available outcome reports " + ", ".join(case37_outcomes) + " are unsettled and secondary reports "
        + ", ".join(case37_secondary) + " are unavailable. "
        + "Evidence cannot establish a placement-specific cost comparison or source-backed spend amount, "
        + "so leave the full budget unallocated."))
    agent, _, _ = make_agent(store, tmp_path / "case_37", [case37_abstention])
    result = agent.run("case_37")
    assessments["case_37"] = result.status
    assert result.status == "abstained"
    assert result.decision.allocations == []
    assert result.decision.unallocated_budget_usd == Decimal("130")
    assert "evidence" in result.decision.rationale.lower()
    assert assessments == {"case_59": "abstained", "case_63": "abstained", "case_88": "abstained",
                           "case_43": "abstained", "case_52": "blocked", "case_37": "abstained"}


def test_case59_nonpositive_projected_net_value_cannot_be_funded(store, tmp_path, monkeypatch):
    from agent.metrics import MetricResult
    import agent.campaign_agent as agent_module
    import agent.decision_validator as validator_module
    negative = MetricResult("net_value", Decimal("-2"), "USD", "projected",
                            "SYNTHETIC TEST METRIC ONLY", ())
    monkeypatch.setattr(agent_module, "calculate_case_net_value", lambda *args, **kwargs: negative)
    monkeypatch.setattr(validator_module, "calculate_case_net_value", lambda *args, **kwargs: negative)
    from agent.evidence_context import build_evidence_context
    context = build_evidence_context(store, "case_59")
    ad = next(ad for ad in context.campaign_ads if ad.ad_id == "ad_101")
    scope = next(scope for scope in context.scopes if scope.scope_id == "scope_340")
    proposal = proposal_json(allocations=[{"ad_variant_id": ad.ad_id, "scope": {"scope_id": scope.scope_id},
                                           "allocation_usd": "1"}],
        evidence_refs=[{"source_id": ad.provenance.record_id, "detail": "Campaign ad"},
                       {"source_id": scope.provenance.record_id, "detail": "Eligible scope"}],
        rationale="Synthetic negative-value regression; do not claim a positive return.")
    agent, _, _ = make_agent(store, tmp_path, [proposal])
    result = agent.run("case_59")
    assert result.status == "blocked"
    assert any("projected net value -2 is not positive" in error for error in result.validation_errors)


def test_analyzed_comparison_without_source_record_is_rejected(store, tmp_path):
    agent, _, _ = make_agent(store, tmp_path, [proposal_json(analyzed_comparison_ids=["ab-test_not_in_case"])])
    result = agent.run("case_36")
    assert result.status == "blocked"
    assert any("absent from case evidence" in error for error in result.validation_errors)


def test_analyzed_comparison_is_built_from_unique_settled_arm_evidence():
    from agent.campaign_agent import CampaignAgent
    from decimal import Decimal
    from datetime import date

    comparison_rows = [
        SimpleNamespace(comparison_id="ab_1", arm_id="arm_a", delivery_id="d_a",
                        changed_element="copy", held_fixed="audience, offer",
                        provenance=SimpleNamespace(record_id="ab_1_a")),
        SimpleNamespace(comparison_id="ab_1", arm_id="arm_b", delivery_id="d_b",
                        changed_element="copy", held_fixed="audience, offer",
                        provenance=SimpleNamespace(record_id="ab_1_b")),
    ]
    deliveries = [
        SimpleNamespace(delivery_id="d_a", spend_usd=Decimal("20"), provenance=SimpleNamespace(record_id="d_a")),
        SimpleNamespace(delivery_id="d_b", spend_usd=Decimal("30"), provenance=SimpleNamespace(record_id="d_b")),
    ]
    outcomes = [
        SimpleNamespace(report_id="o_a", delivery_id="d_a", event="sale", stage="outcome", count=4, status="settled"),
        SimpleNamespace(report_id="o_b", delivery_id="d_b", event="sale", stage="outcome", count=3, status="settled"),
    ]
    secondary = [
        SimpleNamespace(report_id="s_a", delivery_id="d_a", metric="returns", numerator=1,
                        denominator=20, window_days=7, status="settled"),
        SimpleNamespace(report_id="s_b", delivery_id="d_b", metric="returns", numerator=3,
                        denominator=20, window_days=7, status="settled"),
    ]
    context = SimpleNamespace(
        request=SimpleNamespace(objective="cost_per_outcome", success_event="sale",
                                secondary_metric="returns", secondary_operator="<=",
                                secondary_limit_pct=Decimal("10")),
        ab_tests=comparison_rows, delivery=deliveries, outcomes=outcomes,
        secondary_metrics=secondary,
    )
    analyzed, errors, refs = CampaignAgent._analyze_comparison(context, "ab_1")
    assert errors == []
    assert analyzed.status == "analyzed"
    assert analyzed.arms == ["arm_a", "arm_b"]
    assert "cost/outcome $5.00" in analyzed.finding
    assert "does not meet" in analyzed.finding
    assert "no statistical significance or causal effect is inferred" in analyzed.finding
    assert {"o_a", "o_b", "s_a", "s_b", "d_a", "d_b"}.issubset(refs)


def test_proposed_test_costs_are_not_fabricated_or_deducted(store, tmp_path):
    comparison = {"status": "proposed", "comparison_id": None, "arms": ["ad_09", "ad_11"],
                  "varied": ["ad copy"], "held_fixed": ["audience", "placement"],
                  "decision_rule": "Choose the arm with lower confirmed net value that meets the rate limit.",
                  "estimated_cost_usd": None, "available_for_test_usd": None,
                  "fits_budget": None, "fits_deadline": None}
    citations = [{"source_id": "ad_09", "detail": "First campaign test arm"},
                 {"source_id": "ad_11", "detail": "Second campaign test arm"}]
    agent, _, _ = make_agent(store, tmp_path, [proposal_json(proposed_comparisons=[comparison], evidence_refs=citations)])
    result = agent.run("case_36")
    assert result.status == "abstained"
    assert result.decision.unallocated_budget_usd == 125
    assert result.decision.comparisons[0].estimated_cost_usd is None


def test_evidence_size_limit_fails_without_model_call(store, tmp_path):
    agent, client, _ = make_agent(store, tmp_path, [], max_evidence_chars=10)
    result = agent.run("case_36")
    assert result.status == "failed"
    assert "exceeds configured limit" in result.error
    assert client.calls == []


def test_evidence_message_is_json_and_untrusted_data_is_not_system_text(store):
    request = store.request("case_36")
    messages = proposal_messages({"request": {"question": request.question}})
    assert messages[0]["role"] == "system"
    assert "untrusted source data" in messages[0]["content"]
    assert request.question not in messages[0]["content"]
    assert json.loads(messages[1]["content"].split("\n", 1)[1])["request"]["question"] == request.question


def test_proposal_schema_excludes_derived_contract_fields():
    schema = CampaignProposal.model_json_schema()
    assert "allocations" in schema["properties"]
    assert "unallocated_budget_usd" not in schema["properties"]
    assert "decision_metrics" not in schema["properties"]
    assert "case_id" not in schema["properties"]
    assert "analyzed_comparison_ids" in schema["properties"]


def test_runner_executes_exactly_one_case_and_saves_trace(store, tmp_path, monkeypatch, capsys):
    import code.agent.runner as runner

    class MockProvider:
        config = SimpleNamespace(model="mock-model")
        usage = None

        def structured(self, messages, response_model):
            return CampaignProposal(required_market_coverage=[],
                                    rationale="Keep the budget unallocated because evidence is insufficient.")

    monkeypatch.setattr(runner.OllamaConfig, "from_env", classmethod(lambda cls: object()))
    monkeypatch.setattr(runner, "OllamaProvider", lambda config: MockProvider())
    output_before = (ROOT / "output.csv").stat().st_mtime_ns if (ROOT / "output.csv").exists() else None
    code = runner.main(["--case-id", "case_36", "--trace-dir", str(tmp_path)])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["status"] == "abstained"
    assert payload["case_id"] == "case_36"
    assert Path(payload["trace_path"]).is_file()
    output_after = (ROOT / "output.csv").stat().st_mtime_ns if (ROOT / "output.csv").exists() else None
    assert output_after == output_before


def test_runner_returns_validated_funded_decision_and_trace(store, tmp_path, monkeypatch, capsys):
    import code.agent.runner as runner
    _synthetic_metrics(monkeypatch)
    from agent.evidence_context import build_evidence_context
    context = build_evidence_context(store, "case_37")
    _allow_synthetic_amount_basis(monkeypatch, context)
    response = CampaignProposal.model_validate(json.loads(_funded_proposal(context)))

    class MockProvider:
        config = SimpleNamespace(model="mock-model")
        usage = None
        def structured(self, messages, response_model):
            return response

    monkeypatch.setattr(runner.OllamaConfig, "from_env", classmethod(lambda cls: object()))
    monkeypatch.setattr(runner, "OllamaProvider", lambda config: MockProvider())
    exit_code = runner.main(["--case-id", "case_37", "--trace-dir", str(tmp_path)])
    payload = json.loads(capsys.readouterr().out)
    trace = json.loads(Path(payload["trace_path"]).read_text(encoding="utf-8"))
    assert exit_code == 0
    assert payload["status"] == "validated"
    assert payload["decision"]["allocations_json"][0]["allocation_usd"] == "10"
    assert trace["status"] == "validated"
    assert trace["usage"] is None
    assert trace["evidence_refs"]


@pytest.mark.parametrize(("case_id", "provider_error", "expected_status", "expected_exit"), [
    ("case_52", None, "blocked", 2),
    ("case_36", RuntimeError("synthetic model failure"), "failed", 1),
    ("case_999999", None, "failed", 1),
])
def test_runner_blocked_failed_and_unknown_outcomes_save_traces(
        case_id, provider_error, expected_status, expected_exit,
        tmp_path, monkeypatch, capsys):
    import code.agent.runner as runner

    class MockProvider:
        config = SimpleNamespace(model="mock-model")
        usage = None
        def structured(self, messages, response_model):
            if provider_error:
                raise provider_error
            return CampaignProposal(required_market_coverage=[],
                                    rationale="Leave funds unallocated; evidence is insufficient.")

    monkeypatch.setattr(runner.OllamaConfig, "from_env", classmethod(lambda cls: object()))
    monkeypatch.setattr(runner, "OllamaProvider", lambda config: MockProvider())
    code = runner.main(["--case-id", case_id, "--trace-dir", str(tmp_path)])
    payload = json.loads(capsys.readouterr().out)
    assert code == expected_exit
    assert payload["status"] == expected_status
    assert Path(payload["trace_path"]).is_file()
    trace = json.loads(Path(payload["trace_path"]).read_text(encoding="utf-8"))
    assert trace["status"] == expected_status
    assert trace["usage"] is None
    if provider_error:
        assert trace["model_requests"][0]["provider_attempts"] == []
        assert "synthetic model failure" in trace["error"]
    if case_id == "case_999999":
        assert trace["model_requests"] == []
        assert "Unknown case_id" in trace["error"]
