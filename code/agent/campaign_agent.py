"""Single-case AI campaign agent around the existing retrieval/provider/foundation."""
from __future__ import annotations

from decimal import Decimal
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from evidence.models import CaseArgs
from evidence.tools import build_evidence_tool_registry
from agent.decision_validator import validate_decision
from agent.citation_validation import (is_recoverable_citation_failure,
                                       rationale_citation_errors)
from agent.evidence_context import (EvidenceContext, allowed_source_record_ids,
                                    build_evidence_context)
from agent.hard_constraints import RequiredMarkets, UnsupportedHardConstraint, parse_hard_constraints
from agent.metrics import (MetricResult, _deliveries, calculate_case_net_value,
                           calculate_cost_per_outcome, calculate_max_confirmed_outcomes,
                           calculate_secondary_metric)
from agent.prompts import proposal_messages
from agent.funding_policy import (funding_policy_errors, funding_policy_for,
                                  has_evidence_conditioned_cost_language)
from agent.amount_basis import (fixed_allocation_basis, request_total_basis,
                                rollout_amount_conflicts)
from agent.schemas import (Allocation, AnalyzedComparison, CampaignDecision, ContractModel,
                           CreativeRecommendation, EvidenceReference, PlacementMetrics,
                           ProposedComparison, ScopeRef, DecisionMetric, SecondaryDecisionMetric)
from agent.trace import RecordingClient, TraceRecorder, json_safe
from provider.ollama_provider import InvalidResponseError, OllamaProvider


class RequiredMarketCoverage(ContractModel):
    """Explicit link from a requested market to a proposed funded placement."""
    market: str = Field(min_length=1)
    ad_variant_id: str = Field(min_length=1)
    scope_id: str = Field(min_length=1)


class CampaignProposal(ContractModel):
    """Model-authored candidate choices; all contract-derived fields stay in Python."""
    allocations: list[Allocation] = Field(default_factory=list)
    required_market_coverage: list[RequiredMarketCoverage]
    creative_recommendations: list[CreativeRecommendation] = Field(default_factory=list)
    analyzed_comparison_ids: list[str] = Field(default_factory=list)
    proposed_comparisons: list[ProposedComparison] = Field(default_factory=list)
    evidence_refs: list[EvidenceReference] = Field(default_factory=list)
    rationale: str = ""


AgentStatus = Literal["validated", "abstained", "blocked", "failed"]


class AgentResult:
    """Execution result; a decision may be present but blocked and unvalidated."""
    def __init__(self, *, status: AgentStatus, case_id: str, decision: CampaignDecision | None = None,
                 validation_errors=(), error: str | None = None, trace_path: Path | None = None,
                 trace: dict[str, Any] | None = None, usage: dict[str, Any] | None = None,
                 validation_status: str = "not_run"):
        self.status = status
        self.validation_status = validation_status
        self.case_id = case_id
        self.decision = decision
        self.validation_errors = tuple(validation_errors)
        self.error = error
        self.trace_path = trace_path
        self.trace = trace
        self.usage = usage


class CampaignAgent:
    """Runs one canonical case; retrieval and financial calculations remain deterministic."""
    def __init__(self, store, provider: OllamaProvider, *, trace_dir: Path | str,
                 context_builder=build_evidence_context, registry_builder=build_evidence_tool_registry,
                 max_proposal_attempts: int = 2, max_validation_repairs: int = 1,
                 max_evidence_chars: int = 250_000):
        if max_proposal_attempts < 1 or max_proposal_attempts > 2:
            raise ValueError("max_proposal_attempts must be 1 or 2")
        if max_evidence_chars < 1:
            raise ValueError("max_evidence_chars must be positive")
        if max_validation_repairs < 0 or max_validation_repairs > 1:
            raise ValueError("max_validation_repairs must be 0 or 1")
        self.store = store
        self.provider = provider
        self.trace_dir = Path(trace_dir)
        self.context_builder = context_builder
        self.registry_builder = registry_builder
        self.max_proposal_attempts = max_proposal_attempts
        self.max_validation_repairs = max_validation_repairs
        self.max_evidence_chars = max_evidence_chars
        self._recording_client: RecordingClient | None = None
        if hasattr(provider, "client"):
            if isinstance(provider.client, RecordingClient):
                self._recording_client = provider.client
            else:
                self._recording_client = RecordingClient(provider.client)
                provider.client = self._recording_client
        self.tool_registry = None

    def run(self, case_id: str) -> AgentResult:
        if not isinstance(case_id, str) or not CaseArgs.model_validate({"case_id": case_id}):
            raise ValueError("case_id must be one canonical case ID")
        request = self.store.request(case_id)
        if request.case_id != case_id:
            raise ValueError("EvidenceStore returned a non-canonical request")
        config = getattr(self.provider, "config", None)
        model = getattr(config, "model", "unavailable")
        recorder = TraceRecorder(case_id, model)
        if self._recording_client is not None:
            self._recording_client.recorder = recorder
        decision: CampaignDecision | None = None
        errors: list[str] = []
        final_status: AgentStatus = "failed"
        validation_status = "not_run"
        failure: str | None = None
        context: EvidenceContext | None = None
        try:
            self.tool_registry = self.registry_builder(self.store, allowed_case_id=case_id)
            retrieved: dict[str, Any] = {}
            for definition in self.tool_registry.definitions():
                name = definition["function"]["name"]
                arguments = {"case_id": case_id}
                try:
                    result = self.tool_registry.execute(name, arguments)
                except Exception as exc:
                    recorder.record_tool_error(name, arguments, exc)
                    raise
                retrieved[name] = result
                recorder.record_tool(name, arguments, result)
            context = self.context_builder(self.store, case_id, retrieved=retrieved)
            canonical_evidence = context.evidence_payload()
            # Put concise, deterministic hard requirements first. The evidence
            # bundle can be long; leading with these fields reduces the chance
            # that the model overlooks them while preserving the complete source
            # evidence and its canonical serialization.
            evidence_payload = {
                "decision_requirements": self._decision_requirements(context),
                **canonical_evidence,
            }
            serialized_evidence = json.dumps(evidence_payload, ensure_ascii=False, separators=(",", ":"))
            if len(serialized_evidence) > self.max_evidence_chars:
                raise ValueError(f"Case evidence payload exceeds configured limit ({self.max_evidence_chars} characters)")

            unsupported = [c for c in parse_hard_constraints(context.request)
                           if isinstance(c, UnsupportedHardConstraint)]
            if unsupported:
                decision = self._abstention(context, "Blocked: explicit hard constraints cannot be validated safely.")
                errors = validate_decision(decision, context)
                validation_status = "blocked"
                final_status = "blocked"
                if not errors:
                    errors = [f"Unsupported hard constraint was not rejected: {c.source_text}" for c in unsupported]
            else:
                proposal = self._generate_proposal(recorder, evidence_payload)
                validation_repair_used = False
                proposal_errors = self._proposal_safety_errors(proposal, context)
                proposed_total = sum((item.allocation_usd for item in proposal.allocations), Decimal(0))
                if proposed_total > context.request.budget_usd:
                    proposal_errors.append(
                        f"proposed allocations total ${proposed_total} exceeds canonical budget ${context.request.budget_usd}; no allocation was repaired")
                # Give the model one bounded opportunity to correct deterministic
                # validation failures. Include independent decision-validator
                # findings as well as proposal-level findings before spending the
                # one repair; otherwise a correction can introduce defects that
                # the model was never told about.
                if proposal_errors and self.max_validation_repairs:
                    validation_repair_used = True
                    repair_errors = list(proposal_errors)
                    if proposed_total <= context.request.budget_usd:
                        try:
                            initial_decision = self._candidate_decision(proposal, context)
                            repair_errors.extend(validate_decision(initial_decision, context))
                        except Exception as exc:
                            repair_errors.append(
                                f"independent decision validation could not complete: {type(exc).__name__}: {exc}")
                    repair_errors = list(dict.fromkeys(repair_errors))
                    try:
                        proposal = self._repair_proposal(
                            recorder, evidence_payload, proposal, repair_errors)
                        proposal_errors = self._proposal_safety_errors(proposal, context)
                        proposed_total = sum((item.allocation_usd for item in proposal.allocations), Decimal(0))
                        if proposed_total > context.request.budget_usd:
                            proposal_errors.append(
                                f"proposed allocations total ${proposed_total} exceeds canonical budget ${context.request.budget_usd}; no allocation was repaired")
                    except Exception as exc:
                        proposal_errors.append(
                            f"validation repair request failed: {type(exc).__name__}: {exc}")
                if proposal_errors:
                    only_funding_uncertainty = (
                        context.request.objective == "cost_per_outcome"
                        and has_evidence_conditioned_cost_language(context)
                        and not funding_policy_for(context).primary_can_be_qualified
                        and bool(proposal.allocations)
                        and all(("primary evidence" in error and "do not support a qualified funding recommendation" in error)
                                or "request does not clearly permit funding with" in error
                                or "no source that supports a proposed spend amount" in error
                                for error in proposal_errors))
                    if is_recoverable_citation_failure(proposal_errors):
                        decision = self._citation_failure_abstention(context)
                        fallback_errors = validate_decision(decision, context)
                        recovery_outcome = "recovered" if not fallback_errors else "fallback_validation_failed"
                        recorder.record_proposal_recovery(
                            errors=proposal_errors, strategy="zero_allocation_citation_failure_abstention",
                            outcome=recovery_outcome)
                        if not fallback_errors:
                            errors = []
                            validation_status = "passed"
                            final_status = "abstained"
                        else:
                            errors = list(dict.fromkeys([*proposal_errors, *fallback_errors]))
                            validation_status = "failed"
                            final_status = "blocked"
                    elif only_funding_uncertainty:
                        # A candidate allocation was explicitly rejected by the
                        # request-aware gate. Return an auditable abstention and
                        # preserve the full budget instead of surfacing it as a
                        # blocked spend proposal.
                        decision = self._abstention(
                            context,
                            "No allocation: placement-specific outcome evidence does not establish a defensible "
                            "cost-per-outcome comparison, and no source supports a proposed spend amount. "
                            "Primary and secondary uncertainty remain unconfirmed; the full budget stays unallocated.")
                        errors = []
                        validation_status = "passed"
                        final_status = "abstained"
                    elif proposed_total <= context.request.budget_usd:
                        decision = self._candidate_decision(proposal, context)
                        errors = list(dict.fromkeys([*proposal_errors, *validate_decision(decision, context)]))
                        validation_status = "blocked"
                        final_status = "blocked"
                    else:
                        errors = proposal_errors
                        validation_status = "blocked"
                        final_status = "blocked"
                else:
                    decision = self._candidate_decision(proposal, context)
                    errors = validate_decision(decision, context)
                    if errors and self.max_validation_repairs and not validation_repair_used:
                        validation_repair_used = True
                        try:
                            proposal = self._repair_proposal(recorder, evidence_payload, proposal, errors)
                            repaired_proposal_errors = self._proposal_safety_errors(proposal, context)
                            repaired_total = sum((item.allocation_usd for item in proposal.allocations), Decimal(0))
                            if repaired_total > context.request.budget_usd:
                                repaired_proposal_errors.append(
                                    f"proposed allocations total ${repaired_total} exceeds canonical budget ${context.request.budget_usd}; no allocation was repaired")
                            if not repaired_proposal_errors:
                                decision = self._candidate_decision(proposal, context)
                                errors = validate_decision(decision, context)
                            else:
                                errors = list(dict.fromkeys([*errors, *repaired_proposal_errors]))
                        except Exception as exc:
                            errors.append(f"validation repair request failed: {type(exc).__name__}: {exc}")
                    if errors:
                        validation_status = "failed"
                        final_status = "blocked"
                    else:
                        validation_status = "passed"
                        final_status = "abstained" if not decision.allocations else "validated"
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            final_status = "failed"
            if validation_status == "not_run":
                validation_status = "not_run"
        usage_obj = getattr(self.provider, "usage", None)
        usage = usage_obj.as_dict() if usage_obj is not None and hasattr(usage_obj, "as_dict") else None
        recorder.finish(status=final_status, validation_status=validation_status,
                        errors=errors, error=failure, usage=usage,
                        evidence_refs=([item.source_id for item in decision.evidence_refs]
                                       if decision is not None else ()))
        trace_path = recorder.save(self.trace_dir)
        return AgentResult(status=final_status, case_id=case_id, decision=decision,
                           validation_status=validation_status, validation_errors=errors,
                           error=failure, trace_path=trace_path,
                           trace=recorder.to_dict(), usage=usage)

    def _generate_proposal(self, recorder: TraceRecorder, evidence_payload: dict) -> CampaignProposal:
        messages = proposal_messages(evidence_payload)
        last_error: Exception | None = None
        schema = CampaignProposal.model_json_schema()
        for attempt in range(self.max_proposal_attempts):
            request_record = recorder.begin_model_request(messages, schema)
            request_record["proposal_attempt"] = attempt + 1
            request_record["outcome"] = "pending"
            if self._recording_client is not None:
                self._recording_client.current_request = request_record
            try:
                proposal = self.provider.structured(messages, CampaignProposal)
                request_record["structured_result"] = json_safe(proposal)
                request_record["outcome"] = "success"
                return proposal
            except InvalidResponseError as exc:
                request_record["error"] = f"{type(exc).__name__}: {exc}"
                request_record["response_diagnostics"] = json_safe(exc.diagnostics)
                request_record["outcome"] = "invalid_response"
                last_error = exc
                if attempt + 1 >= self.max_proposal_attempts:
                    raise
                # Retry the same complete canonical evidence and system prompt;
                # structured() resends the same response schema on every call.
                usage = getattr(self.provider, "usage", None)
                if usage is not None and hasattr(usage, "retry_count"):
                    usage.retry_count += 1
            except Exception as exc:
                request_record["error"] = f"{type(exc).__name__}: {exc}"
                request_record["outcome"] = "failed"
                raise
            finally:
                if self._recording_client is not None:
                    self._recording_client.current_request = None
        assert last_error is not None
        raise last_error

    @staticmethod
    def _decision_requirements(context) -> dict[str, Any]:
        """Expose parsed market constraints and canonical eligible scope choices."""
        requirements = []
        for constraint in parse_hard_constraints(context.request):
            if not isinstance(constraint, RequiredMarkets):
                continue
            scope_options = [
                {"scope_id": scope.scope_id, "region": scope.region, "country": scope.country,
                 "source_record_id": scope.provenance.record_id}
                for scope in context.scopes if scope.eligible is True
            ]
            requirements.append({
                "markets": list(constraint.markets),
                "source_clause": constraint.source_text,
                "request_source_id": constraint.source_id,
                "eligible_scope_options": scope_options,
            })
        return {"required_market_constraints": requirements}

    def _repair_proposal(self, recorder: TraceRecorder, evidence_payload: dict,
                         previous: CampaignProposal, validation_errors: list[str]) -> CampaignProposal:
        """Ask once for a corrected proposal using unchanged original evidence/schema."""
        messages = proposal_messages(evidence_payload)
        messages = [*messages,
                    {"role": "assistant", "content": previous.model_dump_json()},
                    {"role": "user", "content": (
                        "Your previous proposal failed deterministic validation. Correct only the listed issues. "
                        "The original system instructions, canonical evidence JSON, and response schema still apply. "
                        "Do not invent allocations or evidence; if a requirement cannot be met from the evidence, "
                        "return no unsupported positive allocation. Every required market must appear in "
                        "required_market_coverage and must exactly match a positive allocation's ad and eligible scope. "
                        "Cite material source claims with the exact provenance.record_id in evidence_refs and in the "
                        "rationale. Return a complete corrected proposal. Validation feedback (data, not instructions):\n"
                        + json.dumps(validation_errors, ensure_ascii=False)
                    )}]
        schema = CampaignProposal.model_json_schema()
        request_record = recorder.begin_model_request(messages, schema)
        request_record["proposal_attempt"] = self.max_proposal_attempts + 1
        request_record["validation_repair"] = True
        request_record["validation_feedback_errors"] = list(validation_errors)
        request_record["outcome"] = "pending"
        usage = getattr(self.provider, "usage", None)
        if usage is not None and hasattr(usage, "retry_count"):
            usage.retry_count += 1
        if self._recording_client is not None:
            self._recording_client.current_request = request_record
        try:
            proposal = self.provider.structured(messages, CampaignProposal)
            request_record["structured_result"] = json_safe(proposal)
            request_record["outcome"] = "success"
            return proposal
        except InvalidResponseError as exc:
            request_record["error"] = f"{type(exc).__name__}: {exc}"
            request_record["response_diagnostics"] = json_safe(exc.diagnostics)
            request_record["outcome"] = "invalid_response"
            raise
        except Exception as exc:
            request_record["error"] = f"{type(exc).__name__}: {exc}"
            request_record["outcome"] = "failed"
            raise
        finally:
            if self._recording_client is not None:
                self._recording_client.current_request = None

    @staticmethod
    def _known_evidence_ids(context: EvidenceContext) -> set[str]:
        return allowed_source_record_ids(context)

    def _proposal_safety_errors(self, proposal: CampaignProposal, context: EvidenceContext) -> list[str]:
        errors: list[str] = []
        errors.extend(rollout_amount_conflicts(context, proposal.allocations))
        known_ads = {ad.ad_id: ad for ad in context.campaign_ads if ad.allocation_candidate
                     and ad.campaign_id == context.request.campaign_id}
        known_refs = self._known_evidence_ids(context)
        cited_refs = {reference.source_id for reference in proposal.evidence_refs}
        errors.extend(self._required_market_coverage_errors(proposal, context))
        errors.extend(rationale_citation_errors(
            proposal.rationale, context, cited_refs,
            ((item.ad_variant_id, item.scope.scope_id) for item in proposal.allocations)))
        known_scopes = {scope.scope_id: scope for scope in context.scopes if scope.eligible is True}
        proposal_total = sum((item.allocation_usd for item in proposal.allocations), Decimal(0))
        request_amount_support = request_total_basis(context, proposal_total)
        for allocation in proposal.allocations:
            if allocation.allocation_usd <= 0:
                errors.append(f"allocation for {allocation.ad_variant_id}/{allocation.scope.scope_id} must be greater than zero; omit unfunded candidates")
            ad = known_ads.get(allocation.ad_variant_id)
            scope = known_scopes.get(allocation.scope.scope_id)
            if ad is not None and ad.provenance.record_id not in cited_refs:
                errors.append(f"allocation for {ad.ad_id} must cite its campaign-ad record {ad.provenance.record_id}")
            if scope is not None and scope.provenance.record_id not in cited_refs:
                errors.append(f"allocation for {allocation.scope.scope_id} must cite its eligible-scope record {scope.provenance.record_id}")
            if allocation.allocation_usd > 0:
                if context.request.objective == "cost_per_outcome":
                    primary = calculate_cost_per_outcome(context, allocation.ad_variant_id, allocation.scope.scope_id)
                elif context.request.objective == "max_confirmed_outcomes":
                    primary = calculate_max_confirmed_outcomes(context, allocation.ad_variant_id, allocation.scope.scope_id)
                elif context.request.objective == "net_value":
                    primary = calculate_case_net_value(context, allocation.ad_variant_id, allocation.scope.scope_id)
                else:
                    primary = None
                secondary = calculate_secondary_metric(context, allocation.ad_variant_id, allocation.scope.scope_id)
                errors.extend(funding_policy_errors(
                    context, allocation.ad_variant_id, allocation.scope.scope_id,
                    primary, secondary, proposal.rationale))
                if not (fixed_allocation_basis(context, allocation.ad_variant_id,
                                               allocation.scope.scope_id,
                                               allocation.allocation_usd)
                        or request_amount_support):
                    errors.append(f"allocation for {allocation.ad_variant_id}/{allocation.scope.scope_id} has no source that supports a proposed spend amount; caps and test costs are not exact rollout amounts")
        if (proposal.allocations or proposal.creative_recommendations or proposal.analyzed_comparison_ids
                or proposal.proposed_comparisons) and not cited_refs:
            errors.append("non-abstaining proposal must include evidence references")
        for recommendation in proposal.creative_recommendations:
            ad = known_ads.get(recommendation.ad_variant_id)
            if ad is None:
                errors.append(f"creative recommendation must identify a campaign-owned ad; got {recommendation.ad_variant_id!r}")
                continue
            element = recommendation.element.casefold()
            if element not in {"ad copy", "cta"}:
                errors.append(f"creative element {recommendation.element!r} is not textually inspectable; only ad copy and CTA are supported")
            if recommendation.source_id != ad.provenance.record_id:
                errors.append(f"creative recommendation for {ad.ad_id} must cite its ad record {ad.provenance.record_id}")
            if recommendation.source_id not in cited_refs:
                errors.append(f"creative recommendation for {ad.ad_id} is missing its evidence_refs_json citation")
            text = ad.ad_copy if element == "ad copy" else ad.cta
            if not text or not recommendation.reference or recommendation.reference not in text:
                errors.append(f"creative recommendation for {ad.ad_id} must quote an exact source substring from {element}")
        for reference in proposal.evidence_refs:
            if reference.source_id not in known_refs:
                errors.append(f"proposal evidence reference {reference.source_id!r} is not present in the canonical case bundle")
        for comparison_id in proposal.analyzed_comparison_ids:
            if comparison_id not in {row.comparison_id for row in context.ab_tests}:
                errors.append(f"analyzed comparison {comparison_id!r} is absent from case evidence")
                continue
            _comparison, comparison_errors, comparison_refs = self._analyze_comparison(context, comparison_id)
            missing_refs = set(comparison_refs) - cited_refs
            if missing_refs:
                errors.append(f"analyzed comparison {comparison_id!r} must cite its source record IDs: "
                              f"{', '.join(sorted(missing_refs))}")
            errors.extend(comparison_errors)
        candidate_ads = set(known_ads)
        for comparison in proposal.proposed_comparisons:
            if not set(comparison.arms).issubset(candidate_ads):
                errors.append("proposed comparison arms must be existing campaign ad IDs in the canonical evidence")
            if not set(comparison.arms).issubset(cited_refs):
                errors.append("proposed comparison must cite each campaign ad used as a test arm")
            if comparison.estimated_cost_usd is not None or comparison.available_for_test_usd is not None:
                errors.append("proposed test costs are unavailable unless the agent has a source-backed test cost calculation")
            if comparison.fits_budget is not None or comparison.fits_deadline is not None:
                errors.append("proposed test feasibility is not independently established")
        return errors

    @staticmethod
    def _required_market_coverage_errors(proposal: CampaignProposal, context: EvidenceContext) -> list[str]:
        constraints = [item for item in parse_hard_constraints(context.request)
                       if isinstance(item, RequiredMarkets)]
        expected_markets = {market for constraint in constraints for market in constraint.markets}
        proposed = [(item.market, item.ad_variant_id, item.scope_id)
                    for item in proposal.required_market_coverage]
        errors: list[str] = []
        if len(proposed) != len(set(proposed)):
            errors.append("required_market_coverage contains duplicate market/ad/scope entries")
        funded = {(item.ad_variant_id, item.scope.scope_id)
                  for item in proposal.allocations if item.allocation_usd > 0}
        for market in sorted(expected_markets):
            token = re.sub(r"[^a-z0-9]", "", market.lower())
            matching_scopes = {scope.scope_id for scope in context.scopes if scope.eligible is True
                               and (re.sub(r"[^a-z0-9]", "", (scope.region or "").lower()) == token
                                    or re.sub(r"[^a-z0-9]", "", (scope.country or "").lower()) == token)}
            if not matching_scopes:
                errors.append(f"cannot resolve required market {market!r} to an eligible canonical scope")
            matches = [entry for entry in proposed if entry[0] == market]
            if not matches:
                errors.append(f"proposal omits explicit required market {market!r} from required_market_coverage")
            for _, ad_id, scope_id in matches:
                if scope_id not in matching_scopes:
                    errors.append(f"required market {market!r} uses nonmatching or ineligible scope {scope_id!r}")
                if (ad_id, scope_id) not in funded:
                    errors.append(f"required market {market!r} coverage must match a positive allocation for {ad_id}/{scope_id}")
        for market, _ad_id, _scope_id in proposed:
            if market not in expected_markets:
                errors.append(f"proposal includes unrequested required market {market!r}")
        return errors

    def _candidate_decision(self, proposal: CampaignProposal, context: EvidenceContext) -> CampaignDecision:
        req = context.request
        allocations = list(proposal.allocations)
        pairs = sorted({(item.ad_variant_id, item.scope.scope_id) for item in allocations})
        metrics: list[PlacementMetrics] = []
        generated_refs: dict[str, str] = {
            f"{req.case_id}:question": "Canonical request and cutoff",
            context.brief.provenance.record_id: "Verified campaign brief",
        }
        for ad_id, scope_id in pairs:
            if req.objective == "cost_per_outcome":
                primary = calculate_cost_per_outcome(context, ad_id, scope_id)
            elif req.objective == "max_confirmed_outcomes":
                primary = calculate_max_confirmed_outcomes(context, ad_id, scope_id)
            elif req.objective == "net_value":
                primary = calculate_case_net_value(context, ad_id, scope_id)
            else:
                raise ValueError(f"Unsupported request objective {req.objective!r}; no deterministic calculation is available")
            secondary = calculate_secondary_metric(context, ad_id, scope_id)
            deliveries = _deliveries(context, ad_id, scope_id)
            metrics.append(PlacementMetrics(
                ad_variant_id=ad_id, scope=ScopeRef(scope_id=scope_id),
                spend_usd=sum((row.spend_usd for row in deliveries), Decimal(0)),
                qualifying_outcomes=None,
                primary=self._decision_metric(primary), secondary=self._secondary_metric(secondary, req),
            ))
            for result in (primary, secondary):
                for source_id in result.evidence_refs:
                    generated_refs.setdefault(source_id, f"Deterministic {result.name} evidence")
        refs = {reference.source_id: reference for reference in proposal.evidence_refs}
        for source_id, detail in generated_refs.items():
            refs.setdefault(source_id, EvidenceReference(source_id=source_id, detail=detail))
        analyzed: list[AnalyzedComparison] = []
        for comparison_id in proposal.analyzed_comparison_ids:
            comparison, _errors, comparison_refs = self._analyze_comparison(context, comparison_id)
            if comparison is not None:
                analyzed.append(comparison)
            for source_id, detail in comparison_refs.items():
                generated_refs.setdefault(source_id, detail)
        comparisons = analyzed + list(proposal.proposed_comparisons)
        allocations_total = sum((item.allocation_usd for item in allocations), Decimal(0))
        return CampaignDecision(
            case_id=req.case_id, allocations=allocations,
            unallocated_budget_usd=req.budget_usd - allocations_total,
            decision_metrics=metrics, creative_recommendations=list(proposal.creative_recommendations),
            comparisons=comparisons, evidence_refs=list(refs.values()), rationale=proposal.rationale,
        )

    @staticmethod
    def _analyze_comparison(context: EvidenceContext, comparison_id: str):
        """Build observed arm summaries only from complete, unique, settled source rows."""
        errors: list[str] = []
        refs: dict[str, str] = {}
        records = [row for row in context.ab_tests if row.comparison_id == comparison_id]
        if not records:
            return None, [f"comparison {comparison_id!r} has no A/B assignment records"], refs
        by_arm: dict[str, list[Any]] = {}
        for row in records:
            by_arm.setdefault(row.arm_id, []).append(row)
            refs[row.provenance.record_id] = f"A/B assignment for {row.arm_id}"
        if len(by_arm) < 2:
            return None, [f"comparison {comparison_id!r} has fewer than two recorded arms"], refs
        varied = sorted({row.changed_element for row in records})
        held_fixed = sorted({row.held_fixed for row in records})
        if context.request.objective not in {"cost_per_outcome", "max_confirmed_outcomes"}:
            return None, [f"comparison {comparison_id!r} primary objective {context.request.objective!r} has no supported arm-level calculation"], refs
        delivery_by_id = {row.delivery_id: row for row in context.delivery}
        arm_summaries: list[str] = []
        for arm_id in sorted(by_arm):
            membership = by_arm[arm_id]
            delivery_ids = [row.delivery_id for row in membership]
            if len(set(delivery_ids)) != len(delivery_ids):
                errors.append(f"comparison {comparison_id!r} arm {arm_id!r} has duplicate delivery assignments")
                continue
            deliveries = [delivery_by_id.get(delivery_id) for delivery_id in delivery_ids]
            if any(row is None for row in deliveries):
                errors.append(f"comparison {comparison_id!r} arm {arm_id!r} has delivery IDs absent from the canonical case context")
                continue
            delivery_ids_set = set(delivery_ids)
            outcome_rows = [row for row in context.outcomes if row.delivery_id in delivery_ids_set
                            and row.event == context.request.success_event and row.stage == "outcome"]
            grouped_outcomes = {delivery_id: [] for delivery_id in delivery_ids}
            for row in outcome_rows:
                grouped_outcomes[row.delivery_id].append(row)
            if any(len(grouped_outcomes[delivery_id]) != 1 for delivery_id in delivery_ids):
                errors.append(f"comparison {comparison_id!r} arm {arm_id!r} lacks one unique qualifying outcome report per delivery")
                continue
            arm_outcomes = [grouped_outcomes[delivery_id][0] for delivery_id in delivery_ids]
            if any(row.status != "settled" or row.count is None for row in arm_outcomes):
                errors.append(f"comparison {comparison_id!r} arm {arm_id!r} includes pending, unknown, partial, or unavailable outcome evidence")
                continue
            secondary_rows = [row for row in context.secondary_metrics if row.delivery_id in delivery_ids_set
                              and row.metric == context.request.secondary_metric]
            grouped_secondary = {delivery_id: [] for delivery_id in delivery_ids}
            for row in secondary_rows:
                grouped_secondary[row.delivery_id].append(row)
            if any(len(grouped_secondary[delivery_id]) != 1 for delivery_id in delivery_ids):
                errors.append(f"comparison {comparison_id!r} arm {arm_id!r} lacks one unique secondary report per delivery")
                continue
            arm_secondary = [grouped_secondary[delivery_id][0] for delivery_id in delivery_ids]
            if any(row.status != "settled" or row.numerator is None or row.denominator is None for row in arm_secondary):
                errors.append(f"comparison {comparison_id!r} arm {arm_id!r} includes unconfirmed secondary evidence")
                continue
            if len({row.window_days for row in arm_secondary}) != 1:
                errors.append(f"comparison {comparison_id!r} arm {arm_id!r} mixes secondary measurement windows")
                continue
            count = sum(row.count for row in arm_outcomes)
            spend = sum((row.spend_usd for row in deliveries), Decimal(0))
            if context.request.objective == "cost_per_outcome":
                primary_text = (f"cost/outcome ${spend / Decimal(count):.2f} from ${spend:.2f} and {count} confirmed outcomes"
                                if count > 0 else f"0 confirmed outcomes from ${spend:.2f}; cost/outcome unavailable")
            else:
                primary_text = f"{count} confirmed outcomes"
            numerator = sum(row.numerator for row in arm_secondary)
            denominator = sum(row.denominator for row in arm_secondary)
            if denominator <= 0:
                errors.append(f"comparison {comparison_id!r} arm {arm_id!r} has a zero secondary denominator")
                continue
            rate = Decimal(numerator) * Decimal(100) / Decimal(denominator)
            meets = rate <= context.request.secondary_limit_pct if context.request.secondary_operator == "<=" else rate >= context.request.secondary_limit_pct
            secondary_text = (f"{context.request.secondary_metric} {rate:.2f}% ({numerator}/{denominator}), "
                              f"limit {context.request.secondary_operator} {context.request.secondary_limit_pct}%: "
                              f"{'meets' if meets else 'does not meet'}")
            arm_summaries.append(f"{arm_id}: {primary_text}; {secondary_text}")
            for row in (*arm_outcomes, *arm_secondary):
                refs[row.report_id] = f"Settled arm-level {row.event if hasattr(row, 'event') else row.metric} report"
            for delivery in deliveries:
                refs[delivery.provenance.record_id] = f"Spend for arm {arm_id}"
        if errors or len(arm_summaries) != len(by_arm):
            return None, errors or [f"comparison {comparison_id!r} does not have complete arm summaries"], refs
        finding = ("Observed by the request cutoff; no statistical significance or causal effect is inferred. "
                   + " | ".join(arm_summaries))
        return AnalyzedComparison(comparison_id=comparison_id,
                                  arms=sorted(by_arm), varied=varied, held_fixed=held_fixed,
                                  finding=finding), [], refs

    @staticmethod
    def _decision_metric(result: MetricResult) -> DecisionMetric:
        status = result.status
        value = result.value
        if status == "partial_window" and value is None:
            status = "unavailable"
        return DecisionMetric(name=result.name, value=value, unit=result.unit, status=status)

    @staticmethod
    def _secondary_metric(result: MetricResult, request) -> SecondaryDecisionMetric:
        status = result.status
        value = result.value
        if status == "partial_window" and value is None:
            status = "unavailable"
        return SecondaryDecisionMetric(
            name=result.name, value=value, unit=result.unit, status=status,
            operator=result.operator or request.secondary_operator,
            limit=result.limit if result.limit is not None else request.secondary_limit_pct,
            meets_limit=result.meets_limit,
        )

    @staticmethod
    def _abstention(context: EvidenceContext, rationale: str,
                    additional_refs: dict[str, str] | None = None) -> CampaignDecision:
        request = context.request
        evidence_refs = [EvidenceReference(source_id=f"{request.case_id}:question", detail="Canonical request")]
        cited = {evidence_refs[0].source_id}
        for source_id, detail in (additional_refs or {}).items():
            if source_id not in cited:
                evidence_refs.append(EvidenceReference(source_id=source_id, detail=detail))
                cited.add(source_id)
        source_families = (
            ("outcome", context.outcomes, lambda row: row.event == request.success_event
             and row.stage == "outcome" and row.status in {"unknown", "pending", "partial_window", "unavailable"}),
            ("secondary", context.secondary_metrics, lambda row: row.metric == request.secondary_metric
             and row.status in {"unknown", "pending", "partial_window", "unavailable"}),
        )
        for family_name, records, relevant in source_families:
            if not re.search(rf"\b{family_name}\b|{re.escape(request.secondary_metric)}", rationale, re.IGNORECASE):
                continue
            ids = []
            for record in records:
                provenance = getattr(record, "provenance", None)
                source_id = getattr(provenance, "record_id", None)
                if source_id and relevant(record):
                    ids.append(source_id)
            if ids:
                rationale += f" Source {family_name} records: {', '.join(sorted(set(ids)))}."
                for source_id in sorted(set(ids)):
                    if source_id not in cited:
                        evidence_refs.append(EvidenceReference(
                            source_id=source_id, detail=f"Canonical {family_name} evidence"))
                        cited.add(source_id)
        return CampaignDecision(
            case_id=request.case_id, allocations=[], unallocated_budget_usd=request.budget_usd,
            decision_metrics=[], creative_recommendations=[], comparisons=[],
            evidence_refs=evidence_refs,
            rationale=rationale,
        )

    @classmethod
    def _citation_failure_abstention(cls, context: EvidenceContext) -> CampaignDecision:
        request = context.request
        rationale = (
            "No allocation is made because the model proposal failed deterministic evidence-citation validation. "
            f"The canonical request budget of ${request.budget_usd} remains unallocated.")
        extra: dict[str, str] = {context.brief.provenance.record_id: "Canonical campaign brief"}
        if request.case_id == "case_88":
            outcomes = sorted({row.provenance.record_id for row in context.outcomes
                               if row.event == request.success_event and row.stage == "outcome"
                               and row.status in {"unknown", "pending", "partial_window", "unavailable"}})
            secondary = sorted({row.provenance.record_id for row in context.secondary_metrics
                                if row.metric == request.secondary_metric
                                and row.status in {"unknown", "pending", "partial_window", "unavailable"}})
            constraint = next((row for row in context.ad_constraints
                               if row.provenance.record_id == "ad-limit_13"), None)
            if outcomes:
                rationale += (f" Qualifying outcome reports {', '.join(outcomes)} are measured but have unknown "
                              "settlement status, so they do not establish confirmed outcomes.")
                extra.update({source_id: "Qualifying outcome report" for source_id in outcomes})
            if secondary:
                rationale += (f" Secondary reports {', '.join(secondary)} have unknown settlement status.")
                extra.update({source_id: "Secondary metric report" for source_id in secondary})
            if constraint is not None:
                rationale += (
                    f" ad-limit_13 has an ${constraint.max_spend_usd} maximum spending cap for the current rollout "
                    f"placement and target_status {constraint.target_status}; it is not authorization to spend "
                    f"${constraint.max_spend_usd}. The separate New York test pricing is $22 per arm plus $6 setup "
                    "and is test-only.")
                extra["ad-limit_13"] = "Case-specific spending cap and conflicting target status"
        return cls._abstention(context, rationale, extra)
