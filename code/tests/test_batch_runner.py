from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal
import json
import multiprocessing
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code"))

from code.agent import batch_runner as batch
from code.agent.schemas import CampaignDecision, OUTPUT_COLUMNS, decision_to_output_row


@dataclass
class Config:
    model: str = "mock-model:1b"
    base_url: str = "http://localhost:11434"
    timeout_seconds: float = 3
    max_retries: int = 1
    retry_delay_seconds: float = 0
    temperature: float = 0
    num_ctx: int | None = None
    num_predict: int = 128
    think: bool = False
    max_tool_rounds: int = 2


class FakeStore:
    def __init__(self, data_dir, ids):
        self.data_dir = Path(data_dir)
        self.case_ids = tuple(ids)
        self.closed = False

    def request(self, case_id):
        if case_id not in self.case_ids:
            raise KeyError(case_id)
        return SimpleNamespace(case_id=case_id, budget_usd=Decimal("20"), question="ordinary request")

    def close(self):
        self.closed = True


class FakeProvider:
    def __init__(self, config):
        self.config = config
        self.chat_calls = 0
        self.usage = SimpleNamespace(as_dict=lambda: {"request_count": self.chat_calls,
                                                       "prompt_tokens": None, "cost_usd": None})


def write_inputs(root: Path, ids: list[str], *, sample_ids=("case_sample_only",)) -> tuple[Path, Path]:
    dataset = root / "dataset"
    dataset.mkdir(parents=True)
    requests = dataset / "marketing_requests.csv"
    with requests.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_id", "objective"])
        writer.writeheader()
        for case_id in ids:
            writer.writerow({"case_id": case_id, "objective": "cost_per_outcome"})
    with (dataset / "sample_marketing_requests.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_id"])
        writer.writeheader()
        for case_id in sample_ids:
            writer.writerow({"case_id": case_id})
    contract = dataset / "output.csv"
    contract.write_text(",".join(OUTPUT_COLUMNS) + "\n", encoding="utf-8")
    return dataset, requests


def decision(case_id: str, *, budget="20", rationale="No supported allocation.") -> CampaignDecision:
    return CampaignDecision(
        case_id=case_id, allocations_json=[], unallocated_budget_usd=Decimal(budget),
        decision_metrics_json=[], creative_recommendations_json=[], comparisons_json=[],
        evidence_refs_json=[], rationale=rationale)


class ScriptedAgent:
    def __init__(self, store, provider, *, trace_dir, outcomes, tracker):
        self.store = store
        self.provider = provider
        self.trace_dir = Path(trace_dir)
        self.outcomes = outcomes
        self.tracker = tracker

    def run(self, case_id):
        self.tracker["active"] += 1
        self.tracker["max_active"] = max(self.tracker["max_active"], self.tracker["active"])
        try:
            outcome = self.outcomes[case_id].pop(0) if isinstance(self.outcomes[case_id], list) else self.outcomes[case_id]
            trace = self.trace_dir / f"{case_id}-{len(list(self.trace_dir.glob(case_id + '-*.json')))}.json"
            trace.parent.mkdir(parents=True, exist_ok=True)
            trace.write_text(json.dumps({"case_id": case_id, "status": outcome["status"]}), encoding="utf-8")
            self.tracker["calls"].append(case_id)
            return SimpleNamespace(case_id=case_id, trace_path=trace, **outcome)
        finally:
            self.tracker["active"] -= 1


def make_runner(tmp_path, ids, outcomes, *, expected_count=None, config=None,
                validator=None, revision="test-revision", sample_ids=("case_sample_only",)):
    dataset, requests = write_inputs(tmp_path, ids, sample_ids=sample_ids)
    tracker = {"active": 0, "max_active": 0, "calls": []}
    store_factory = lambda path: FakeStore(path, ids)
    context_builder = lambda store, case_id: SimpleNamespace(
        request=SimpleNamespace(case_id=case_id, budget_usd=Decimal("20"), question="ordinary request"))

    def agent_factory(store, provider, *, trace_dir):
        tracker.setdefault("providers", []).append(provider)
        return ScriptedAgent(store, provider, trace_dir=trace_dir, outcomes=outcomes, tracker=tracker)

    runner = batch.BatchRunner(
        repo_root=tmp_path, dataset_dir=dataset, requests_csv=requests,
        output_csv=tmp_path / "output.csv", trace_dir=tmp_path / "traces",
        state_dir=tmp_path / "state", expected_count=expected_count or len(ids),
        config=config or Config(), store_factory=store_factory, provider_factory=FakeProvider,
        agent_factory=agent_factory, context_builder=context_builder,
        validator=validator or (lambda decision, context: []),
        revision_getter=lambda _root: revision)
    return runner, tracker, dataset, requests


def outcome(case_id, *, status="abstained", validation_status="passed", budget="20",
            errors=(), decision_obj=None, error=None):
    return {"status": status, "validation_status": validation_status,
            "validation_errors": tuple(errors), "decision": decision_obj or decision(case_id, budget=budget),
            "usage": {"request_count": 0, "cost_usd": None}, "error": error}


class _PausingProcessAgent:
    def __init__(self, store, provider, *, trace_dir, entered_path, release_path):
        self.store = store
        self.provider = provider
        self.trace_dir = Path(trace_dir)
        self.entered_path = Path(entered_path)
        self.release_path = Path(release_path)

    def run(self, case_id):
        from code.agent.trace import TraceRecorder
        self.entered_path.write_text(case_id, encoding="utf-8")
        deadline = time.monotonic() + 20
        while not self.release_path.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("test process was not released")
            time.sleep(0.02)
        recorder = TraceRecorder(case_id, self.provider.config.model)
        recorder.finish(status="abstained", validation_status="passed", usage={"request_count": 0})
        trace_path = recorder.save(self.trace_dir)
        return SimpleNamespace(case_id=case_id, trace_path=trace_path, **outcome(case_id))


def _batch_lock_worker(dataset, requests, output, state, traces, entered, release, result_queue):
    try:
        runner = batch.BatchRunner(
            repo_root=Path(dataset).parent, dataset_dir=dataset, requests_csv=requests,
            output_csv=output, trace_dir=traces, state_dir=state, expected_count=1,
            config=Config(), store_factory=lambda path: FakeStore(path, ["case_1"]),
            provider_factory=FakeProvider,
            agent_factory=lambda _store, provider, *, trace_dir: _PausingProcessAgent(
                _store, provider, trace_dir=trace_dir, entered_path=entered, release_path=release),
            context_builder=lambda _store, case_id: SimpleNamespace(
                request=SimpleNamespace(case_id=case_id, budget_usd=Decimal("20"), question="ordinary request")),
            validator=lambda _decision, _context: [], revision_getter=lambda _root: "multiprocess-test")
        result_queue.put({"status": "returned", "result": runner.execute()["status"]})
    except BaseException as exc:
        result_queue.put({"status": "error", "error": f"{type(exc).__name__}: {exc}"})


def _run_competing_process_test(tmp_path, *, same_state):
    ids = ["case_1"]
    dataset, requests = write_inputs(tmp_path, ids)
    output = tmp_path / "shared-output.csv"
    state_a = tmp_path / "state-a"
    state_b = state_a if same_state else tmp_path / "state-b"
    trace_a, trace_b = tmp_path / "trace-a", tmp_path / "trace-b"
    entered_a, entered_b = tmp_path / "entered-a", tmp_path / "entered-b"
    release = tmp_path / "release"
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    common = (str(dataset), str(requests), str(output))
    first = context.Process(target=_batch_lock_worker,
                            args=(*common, str(state_a), str(trace_a), str(entered_a), str(release), results))
    second = context.Process(target=_batch_lock_worker,
                             args=(*common, str(state_b), str(trace_b), str(entered_b), str(release), results))
    first.start()
    try:
        deadline = time.monotonic() + 20
        while not entered_a.exists() and first.is_alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert entered_a.exists(), "first process did not enter case execution"
        second.start()
        second.join(20)
        assert second.exitcode == 0
        second_result = results.get(timeout=3)
        assert second_result["status"] == "error"
        assert "owns required lock" in second_result["error"]
        assert not entered_b.exists(), "competing process executed a case despite the lock"
    finally:
        release.touch()
        first.join(20)
        if first.is_alive():
            first.terminate()
            first.join(5)
        if second.is_alive():
            second.terminate()
            second.join(5)
    assert first.exitcode == 0
    assert results.get(timeout=3)["status"] == "returned"


@pytest.mark.parametrize("same_state", [True, False], ids=["same-state", "same-output"])
def test_separate_processes_cannot_execute_same_state_or_publish_same_output(tmp_path, same_state):
    _run_competing_process_test(tmp_path, same_state=same_state)


def test_preflight_requires_500_unique_canonical_cases_and_exact_header(tmp_path):
    ids = [f"case_{number:03d}" for number in range(500)]
    runner, _tracker, _dataset, _requests = make_runner(tmp_path, ids, {})
    result = runner.preflight()
    assert result["request_count"] == 500
    assert result["case_ids"] == ids
    assert result["sample_requests_excluded"] is True
    assert result["header"] == list(OUTPUT_COLUMNS)


def test_data_only_preflight_does_not_load_or_call_provider_configuration(tmp_path, monkeypatch):
    runner, _tracker, _dataset, _requests = make_runner(
        tmp_path, [f"case_{number}" for number in range(500)], {})
    runner._config = None
    monkeypatch.setenv("OLLAMA_NUM_PREDICT", "invalid-provider-config")
    assert runner.preflight()["request_count"] == 500
    assert runner._config is None


def test_preflight_rejects_duplicate_and_missing_ids(tmp_path):
    duplicate_root = tmp_path / "duplicate"
    duplicate_root.mkdir()
    dataset, requests = write_inputs(duplicate_root, ["case_1", "case_1"])
    with pytest.raises(batch.BatchRunError, match="duplicate"):
        batch.load_canonical_requests(requests, expected_count=2)

    missing_root = tmp_path / "missing"
    missing_root.mkdir()
    _dataset, missing = write_inputs(missing_root, ["case_1"])
    with pytest.raises(batch.BatchRunError, match="Expected exactly 2"):
        batch.load_canonical_requests(missing, expected_count=2)


def test_preflight_rejects_unexpected_case_ids_and_wrong_contract_header(tmp_path):
    runner, _tracker, dataset, _requests = make_runner(tmp_path, ["case_1", "case_2"], {})
    runner.store_factory = lambda path: FakeStore(path, ["case_1", "case_extra"])
    # The store comparison occurs before any agent factory is invoked.
    with pytest.raises(batch.BatchRunError, match="case IDs/order differ"):
        runner.execute()
    bad_contract = dataset / "bad-output.csv"
    bad_contract.write_text("case_id,rationale\n", encoding="utf-8")
    with pytest.raises(batch.BatchRunError, match="header mismatch"):
        batch.verify_output_contract_header(bad_contract)


def test_samples_are_never_added_to_scored_preflight(tmp_path):
    runner, _tracker, dataset, _requests = make_runner(
        tmp_path, ["case_1", "case_2"], {}, sample_ids=("case_1", "reference_only_case"))
    assert runner.preflight()["case_ids"] == ["case_1", "case_2"]
    original_fingerprint = runner._fingerprint()["input_fingerprint"]
    (dataset / "sample_marketing_requests.csv").write_text("case_id\ncase_changed\n", encoding="utf-8")
    assert runner._fingerprint()["input_fingerprint"] == original_fingerprint


def test_successful_run_is_sequential_ordered_and_independently_validated(tmp_path):
    ids = ["case_3", "case_1", "case_2"]
    outcomes = {case_id: outcome(case_id) for case_id in ids}
    runner, tracker, _dataset, _requests = make_runner(tmp_path, ids, outcomes)
    result = runner.execute()
    assert result["status"] == "complete"
    assert tracker["calls"] == ids
    assert tracker["max_active"] == 1
    assert len({id(provider) for provider in tracker["providers"]}) == len(ids)
    with (tmp_path / "output.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == OUTPUT_COLUMNS
        rows = list(reader)
    assert [row["case_id"] for row in rows] == ids
    assert all(json.loads(row[column]) == [] for row in rows for column in batch.JSON_COLUMNS)
    assert batch._decision_from_row(rows[0]).unallocated_budget_usd == Decimal("20")
    assert runner.validate_output()["status"] == "valid"


def test_batch_runner_accepts_campaign_agent_result_with_passed_validation_status(tmp_path):
    from agent.campaign_agent import AgentResult
    from agent.trace import TraceRecorder

    runner, _tracker, _dataset, _requests = make_runner(
        tmp_path, ["case_1"], {"case_1": outcome("case_1")})

    class ResultAgent:
        def __init__(self, _store, provider, *, trace_dir):
            self.provider = provider
            self.trace_dir = Path(trace_dir)

        def run(self, case_id):
            result_decision = decision(case_id)
            usage = {"request_count": 0, "cost_usd": None}
            recorder = TraceRecorder(case_id, self.provider.config.model)
            recorder.finish(status="abstained", validation_status="passed", usage=usage)
            trace_path = recorder.save(self.trace_dir)
            return AgentResult(
                status="abstained", case_id=case_id, decision=result_decision,
                validation_status="passed", trace_path=trace_path,
                trace=recorder.to_dict(), usage=usage)

    runner.agent_factory = ResultAgent
    result = runner.execute()
    assert result["status"] == "complete"
    checkpoint = json.loads(runner.checkpoint_path.read_text(encoding="utf-8"))
    assert checkpoint["cases"]["case_1"]["execution_status"] == "abstained"
    assert checkpoint["cases"]["case_1"]["validation_status"] == "passed"


def test_batch_runner_publishes_deterministic_abstention_for_invalid_model_citation(tmp_path):
    from evidence import EvidenceStore
    from provider.ollama_provider import OllamaConfig, OllamaProvider

    _temp_dataset, requests = write_inputs(tmp_path / "inputs", ["case_37"])
    bad_citation = json.dumps({
        "allocations": [], "required_market_coverage": [],
        "creative_recommendations": [], "analyzed_comparison_ids": [],
        "proposed_comparisons": [],
        "evidence_refs": [{"source_id": "case_37", "detail": "Canonical request"}],
        "rationale": "Preserve the budget because evidence is insufficient.",
    })

    class MockClient:
        def chat(self, **_kwargs):
            return SimpleNamespace(
                model="mock-model:1b",
                message=SimpleNamespace(role="assistant", content=bad_citation),
                done_reason="stop", prompt_eval_count=10, eval_count=20,
                total_duration=1, eval_duration=1, load_duration=0)

    class OneCaseStore:
        def __init__(self, path):
            self.inner = EvidenceStore(path)
            self.case_ids = ("case_37",)

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def close(self):
            self.inner.close()

    config = OllamaConfig(model="mock-model:1b", max_retries=0)
    runner = batch.BatchRunner(
        repo_root=ROOT, dataset_dir=ROOT / "dataset", requests_csv=requests,
        contract_csv=ROOT / "dataset" / "output.csv", output_csv=tmp_path / "published.csv",
        trace_dir=tmp_path / "traces", state_dir=tmp_path / "state", expected_count=1,
        config=config, store_factory=OneCaseStore,
        provider_factory=lambda cfg: OllamaProvider(cfg, client=MockClient()),
        revision_getter=lambda _root: "citation-regression-test")
    result = runner.execute()
    checkpoint = json.loads(runner.checkpoint_path.read_text(encoding="utf-8"))
    record = checkpoint["cases"]["case_37"]
    assert result["status"] == "complete"
    assert record["publishable"] is True
    assert record["execution_status"] == "abstained"
    assert runner.output_csv.exists()
    row = batch._read_rows(runner.output_csv)[1][0]
    decision = batch._decision_from_row(row)
    assert decision.allocations == []
    assert decision.unallocated_budget_usd == Decimal("130")
    assert "case_37" not in {item.source_id for item in decision.evidence_refs}
    trace = json.loads(Path(record["trace_location"]).read_text(encoding="utf-8"))
    assert trace["proposal_recovery"]["outcome"] == "recovered"


def test_safe_blocked_no_allocation_row_is_preserved_without_model_calls(tmp_path):
    ids = ["case_52"]
    blocked = outcome("case_52", status="blocked", validation_status="blocked")
    runner, tracker, _dataset, _requests = make_runner(tmp_path, ids, {"case_52": blocked})
    result = runner.execute()
    assert result["status"] == "complete"
    assert tracker["calls"] == ["case_52"]  # The mocked CampaignAgent returns its preblocked result.
    checkpoint = json.loads((tmp_path / "state" / "checkpoint.json").read_text())
    assert checkpoint["cases"]["case_52"]["execution_status"] == "blocked"
    assert checkpoint["cases"]["case_52"]["publishable"] is True


def test_failed_and_truncated_response_never_publish_or_replace_existing_output(tmp_path):
    ids = ["case_1", "case_2"]
    target = tmp_path / "output.csv"
    target.write_text("preexisting-output\n", encoding="utf-8")
    outcomes = {
        "case_1": outcome("case_1", status="failed", validation_status="not_run",
                          decision_obj=None, error="InvalidResponseError: truncated response done_reason=length"),
        "case_2": outcome("case_2"),
    }
    outcomes["case_1"]["decision"] = None
    runner, _tracker, _dataset, _requests = make_runner(tmp_path, ids, outcomes)
    result = runner.execute()
    assert result["status"] == "incomplete"
    assert result["incomplete_case_ids"] == ["case_1"]
    assert target.read_text(encoding="utf-8") == "preexisting-output\n"
    checkpoint = json.loads((tmp_path / "state" / "checkpoint.json").read_text())
    assert "truncated response" in checkpoint["cases"]["case_1"]["error_information"]


def test_real_agent_treats_mocked_length_response_as_failure_not_abstention(tmp_path):
    from agent.campaign_agent import CampaignAgent
    from evidence import EvidenceStore as ActualEvidenceStore
    from provider.ollama_provider import OllamaProvider

    class TruncatedClient:
        def __init__(self):
            self.calls = []

        def chat(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(model="mock-model:1b", message=SimpleNamespace(
                role="assistant", content="  ", thinking="ignored"), done_reason="length",
                prompt_eval_count=50, eval_count=128, total_duration=1, eval_duration=1, load_duration=0)

    client = TruncatedClient()
    with ActualEvidenceStore(ROOT / "dataset") as store:
        provider = OllamaProvider(Config(), client=client)
        agent = CampaignAgent(store, provider, trace_dir=tmp_path)
        result = agent.run("case_36")
    assert result.status == "failed"
    assert result.decision is None
    assert len(client.calls) == 2  # bounded structured retries, each with canonical evidence/schema
    assert result.usage["request_count"] == 2
    trace = json.loads(result.trace_path.read_text(encoding="utf-8"))
    assert [request["outcome"] for request in trace["model_requests"]] == ["invalid_response", "invalid_response"]
    assert all(request["response_diagnostics"]["done_reason"] == "length"
               for request in trace["model_requests"])
    assert trace["model_requests"][0]["messages"] == trace["model_requests"][1]["messages"]
    assert trace["model_requests"][0]["response_schema"] == trace["model_requests"][1]["response_schema"]


def test_validation_rejection_is_not_repaired_into_abstention(tmp_path):
    ids = ["case_1"]
    runner, tracker, _dataset, _requests = make_runner(
        tmp_path, ids, {"case_1": outcome("case_1")},
        validator=lambda _decision, _context: ["independent validation rejected decision"])
    result = runner.execute()
    assert result["status"] == "incomplete"
    assert tracker["calls"] == ["case_1"]
    case = json.loads((tmp_path / "state" / "checkpoint.json").read_text())["cases"]["case_1"]
    assert case["publishable"] is False
    assert "independent validation rejected" in case["error_information"]
    assert not (tmp_path / "output.csv").exists()


def test_resume_skips_completed_cases_and_retry_failed_is_explicit(tmp_path):
    ids = ["case_1", "case_2"]
    outcomes = {"case_1": [outcome("case_1", status="failed", validation_status="not_run",
                                  decision_obj=None, error="temporary provider failure"), outcome("case_1")],
                "case_2": outcome("case_2")}
    outcomes["case_1"][0]["decision"] = None
    runner, tracker, _dataset, _requests = make_runner(tmp_path, ids, outcomes)
    assert runner.execute()["status"] == "incomplete"
    assert tracker["calls"] == ids
    assert runner.execute(resume=True)["status"] == "incomplete"
    assert tracker["calls"] == ids  # Failed cases require explicit retry.
    assert runner.execute(resume=True, retry_failed=True)["status"] == "complete"
    assert tracker["calls"] == ["case_1", "case_2", "case_1"]
    checkpoint = json.loads((tmp_path / "state" / "checkpoint.json").read_text())
    assert len(checkpoint["cases"]["case_1"]["attempts"]) == 2
    assert checkpoint["cases"]["case_2"]["attempts"][0]["execution_status"] == "abstained"
    completed = checkpoint["cases"]["case_2"]
    assert completed["trace_sha256"]
    assert batch._trace_is_valid(
        completed["trace_location"], case_id="case_2", expected_status="abstained",
        expected_dir=runner._run_trace_dir(completed["run_id"]), run_id=completed["run_id"],
        attempt_id=completed["attempt_id"], expected_checksum=completed["trace_sha256"])


def test_resume_rejects_trace_content_tampering(tmp_path):
    runner, _tracker, _dataset, _requests = make_runner(
        tmp_path, ["case_1"], {"case_1": outcome("case_1")})
    runner.execute()
    checkpoint = json.loads(runner.checkpoint_path.read_text(encoding="utf-8"))
    trace = Path(checkpoint["cases"]["case_1"]["trace_location"])
    trace.write_text(trace.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert runner.execute(resume=True)["status"] == "incomplete"


def test_resume_rejects_stale_record_and_trace_from_an_older_run(tmp_path):
    runner, _tracker, _dataset, _requests = make_runner(
        tmp_path, ["case_1"], {"case_1": outcome("case_1")})
    runner.execute()
    metadata = json.loads(runner.metadata_path.read_text(encoding="utf-8"))
    checkpoint = json.loads(runner.checkpoint_path.read_text(encoding="utf-8"))
    old_record = checkpoint["cases"]["case_1"]
    old_run_id = checkpoint["run_id"]
    new_run_id = "newer-active-run"
    metadata["run_id"] = new_run_id
    checkpoint["run_id"] = new_run_id
    # Preserve the old record, trace, spool row, checksums, and active fingerprint.
    assert old_record["run_id"] == old_run_id
    runner.metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    runner.checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    with pytest.raises(batch.BatchRunError, match="identity or latest attempt mismatch"):
        runner.execute(resume=True)


@pytest.mark.parametrize("mismatch", ["case_id", "run_id", "latest_attempt_id"])
def test_resume_rejects_checkpoint_identity_mismatches(tmp_path, mismatch):
    runner, _tracker, _dataset, _requests = make_runner(
        tmp_path, ["case_1"], {"case_1": outcome("case_1")})
    runner.execute()
    checkpoint = json.loads(runner.checkpoint_path.read_text(encoding="utf-8"))
    record = checkpoint["cases"]["case_1"]
    if mismatch == "case_id":
        record["case_id"] = "case_other"
    elif mismatch == "run_id":
        record["run_id"] = "other-run"
    else:
        record["attempt_id"] = "not-the-latest-attempt"
    runner.checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    with pytest.raises(batch.BatchRunError, match="identity or latest attempt mismatch"):
        runner.execute(resume=True)


def test_current_run_identity_and_latest_attempt_are_accepted(tmp_path):
    runner, _tracker, _dataset, requests = make_runner(
        tmp_path, ["case_1"], {"case_1": outcome("case_1")})
    runner.execute()
    fingerprint = runner._fingerprint()
    metadata, checkpoint = runner._load_resume_state(fingerprint, [{"case_id": "case_1"}])
    assert metadata["run_id"] == checkpoint["run_id"]
    assert runner._case_record_identity_valid(
        checkpoint["cases"]["case_1"], "case_1", metadata["run_id"])


def test_output_validation_rejects_stale_record_run_id(tmp_path):
    runner, _tracker, _dataset, requests = make_runner(
        tmp_path, ["case_1"], {"case_1": outcome("case_1")})
    runner.execute()
    metadata = json.loads(runner.metadata_path.read_text(encoding="utf-8"))
    checkpoint = json.loads(runner.checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["cases"]["case_1"]["run_id"] = "copied-from-stale-run"
    store = FakeStore(runner.dataset_dir, ["case_1"])
    errors = runner._validate_final_csv(
        runner.output_csv, ["case_1"], checkpoint["cases"], store,
        metadata["fingerprint"]["input_fingerprint"], metadata["run_id"])
    assert any("checkpoint identity or latest attempt mismatch" in error for error in errors)


@pytest.mark.parametrize("mismatch", ["case_id", "run_id", "attempt_id", "replacement", "outside", "missing"])
def test_resume_rejects_wrong_missing_or_replaced_trace_binding(tmp_path, mismatch):
    runner, _tracker, _dataset, _requests = make_runner(
        tmp_path, ["case_1"], {"case_1": outcome("case_1")})
    runner.execute()
    checkpoint = json.loads(runner.checkpoint_path.read_text(encoding="utf-8"))
    record = checkpoint["cases"]["case_1"]
    trace_path = Path(record["trace_location"])
    if mismatch == "missing":
        trace_path.unlink()
    else:
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        if mismatch == "case_id":
            trace["case_id"] = "case_other"
        elif mismatch == "run_id":
            trace["batch_binding"]["run_id"] = "other-run"
        elif mismatch == "attempt_id":
            trace["batch_binding"]["attempt_id"] = "other-attempt"
        elif mismatch == "replacement":
            trace["batch_binding"]["run_id"] = "replacement-from-another-run"
        elif mismatch == "outside":
            external = tmp_path / "outside-trace.json"
            external.write_text(json.dumps(trace), encoding="utf-8")
            record["trace_location"] = str(external)
            record["trace_sha256"] = batch._sha256_file(external)
        if mismatch != "outside":
            trace_path.write_text(json.dumps(trace), encoding="utf-8")
            record["trace_sha256"] = batch._sha256_file(trace_path)
    runner.checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    assert runner.execute(resume=True)["status"] == "incomplete"


def test_resume_rejects_changed_git_revision_dataset_or_model_configuration(tmp_path):
    ids = ["case_1"]
    outcomes = {"case_1": outcome("case_1")}
    runner, _tracker, dataset, _requests = make_runner(tmp_path, ids, outcomes)
    runner.execute()
    runner.revision_getter = lambda _root: "changed-revision"
    with pytest.raises(batch.FingerprintMismatchError, match="Git revision"):
        runner.execute(resume=True)

    runner.revision_getter = lambda _root: "test-revision"
    (dataset / "changed-input.txt").write_text("dataset changed", encoding="utf-8")
    with pytest.raises(batch.FingerprintMismatchError, match="dataset"):
        runner.execute(resume=True)

    (dataset / "changed-input.txt").unlink()
    runner._config = Config(model="different-model:1b")
    with pytest.raises(batch.FingerprintMismatchError, match="configuration"):
        runner.execute(resume=True)


def test_corrupt_resume_spool_duplicate_rows_are_rejected(tmp_path):
    ids = ["case_1", "case_2"]
    runner, _tracker, _dataset, _requests = make_runner(
        tmp_path, ids, {case_id: outcome(case_id) for case_id in ids})
    runner.execute()
    contents = runner.spool_path.read_text(encoding="utf-8")
    runner.spool_path.write_text(contents + contents.splitlines()[1] + "\n", encoding="utf-8")
    with pytest.raises(batch.BatchRunError, match="duplicate case_id"):
        runner.execute(resume=True)


def test_invalid_json_columns_and_budget_mismatch_are_rejected(tmp_path):
    row = decision_to_output_row(decision("case_1"))
    row["allocations_json"] = "{}"
    with pytest.raises(ValueError, match="JSON array"):
        batch._decision_from_row(row)

    runner, _tracker, _dataset, _requests = make_runner(
        tmp_path, ["case_1"], {"case_1": outcome("case_1", budget="19")})
    assert runner.execute()["status"] == "incomplete"
    case = json.loads((tmp_path / "state" / "checkpoint.json").read_text())["cases"]["case_1"]
    assert "budget conservation" in case["error_information"]


def test_output_validation_rejects_duplicate_rows_and_preserves_header_order(tmp_path):
    ids = ["case_1", "case_2"]
    runner, _tracker, _dataset, _requests = make_runner(
        tmp_path, ids, {case_id: outcome(case_id) for case_id in ids})
    runner.execute()
    contents = runner.output_csv.read_text(encoding="utf-8")
    header, first, second = contents.splitlines()
    runner.output_csv.write_text("\n".join([header, first, first]) + "\n", encoding="utf-8")
    with pytest.raises(batch.OutputValidationError, match="duplicate output case IDs"):
        runner.validate_output()
    assert tuple(header.split(",")) == OUTPUT_COLUMNS


def test_atomic_publication_failure_preserves_existing_output_and_candidate(tmp_path, monkeypatch):
    ids = ["case_1"]
    runner, _tracker, _dataset, _requests = make_runner(
        tmp_path, ids, {"case_1": outcome("case_1")})
    runner.output_csv.write_text("original artifact\n", encoding="utf-8")
    real_replace = batch.os.replace

    def fail_final_replace(source, destination):
        if Path(destination) == runner.output_csv:
            raise PermissionError("simulated locked output")
        return real_replace(source, destination)

    monkeypatch.setattr(batch.os, "replace", fail_final_replace)
    with pytest.raises(batch.OutputValidationError, match="atomic publication failed") as captured:
        runner.execute()
    assert runner.output_csv.read_text(encoding="utf-8") == "original artifact\n"
    assert captured.value.candidate_path and captured.value.candidate_path.exists()
    assert (tmp_path / "state" / "publication_error.json").exists()


def test_previous_output_backup_hash_is_verified_before_successful_publication(tmp_path):
    runner, _tracker, _dataset, _requests = make_runner(
        tmp_path, ["case_1"], {"case_1": outcome("case_1")})
    original = b"previous output artifact\n"
    runner.output_csv.write_bytes(original)
    result = runner.execute()
    intent = json.loads((runner.state_dir / "publication_intent.json").read_text(encoding="utf-8"))
    backup = Path(intent["previous_output_backup"])
    assert result["status"] == "complete"
    assert intent["previous_output_sha256"] == batch._sha256_bytes(original)
    assert intent["previous_output_backup_sha256"] == batch._sha256_bytes(original)
    assert batch._sha256_file(backup) == intent["previous_output_sha256"]


def test_corrupted_previous_output_backup_aborts_before_replacement(tmp_path, monkeypatch):
    runner, _tracker, _dataset, _requests = make_runner(
        tmp_path, ["case_1"], {"case_1": outcome("case_1")})
    original = b"previous output artifact\n"
    runner.output_csv.write_bytes(original)
    real_atomic_write = batch._atomic_write_bytes

    def corrupt_backup(path, data):
        if Path(path).name.startswith("previous-output-"):
            return real_atomic_write(path, b"corrupted backup\n")
        return real_atomic_write(path, data)

    monkeypatch.setattr(batch, "_atomic_write_bytes", corrupt_backup)
    with pytest.raises(batch.OutputValidationError, match="backup verification failed"):
        runner.execute()
    assert runner.output_csv.read_bytes() == original
    error = json.loads((runner.state_dir / "publication_error.json").read_text(encoding="utf-8"))
    assert "backup checksum does not match" in error["error"]


def test_resume_recovers_crash_immediately_after_atomic_publication_without_reexecution(tmp_path, monkeypatch):
    ids = ["case_1"]
    runner, tracker, _dataset, _requests = make_runner(
        tmp_path, ids, {"case_1": outcome("case_1")})
    real_replace = batch.os.replace

    class SimulatedProcessCrash(BaseException):
        pass

    def replace_then_crash(source, destination):
        real_replace(source, destination)
        if Path(destination) == runner.output_csv:
            raise SimulatedProcessCrash("simulated interruption after output replace")

    monkeypatch.setattr(batch.os, "replace", replace_then_crash)
    with pytest.raises(SimulatedProcessCrash):
        runner.execute()
    assert tracker["calls"] == ids
    assert runner.output_csv.is_file()
    intent = json.loads((runner.state_dir / "publication_intent.json").read_text(encoding="utf-8"))
    assert intent["candidate_validated"] is True
    assert intent["row_count"] == 1
    monkeypatch.setattr(batch.os, "replace", real_replace)
    result = runner.execute(resume=True)
    assert result["status"] == "complete"
    assert result["recovered_publication"] is True
    assert tracker["calls"] == ids


def test_candidate_validation_failure_retains_candidate_and_diagnostics(tmp_path):
    ids = ["case_1"]
    runner, _tracker, _dataset, _requests = make_runner(
        tmp_path, ids, {"case_1": outcome("case_1")})
    runner.output_csv.write_text("original artifact\n", encoding="utf-8")
    runner._validate_final_csv = lambda *_args: ["mocked CSV validation failure"]
    with pytest.raises(batch.OutputValidationError, match="mocked CSV validation") as captured:
        runner.execute()
    assert runner.output_csv.read_text(encoding="utf-8") == "original artifact\n"
    assert captured.value.candidate_path and captured.value.candidate_path.exists()
    diagnostic = json.loads((tmp_path / "state" / "publication_validation_errors.json").read_text())
    assert diagnostic["errors"] == ["mocked CSV validation failure"]


def test_actual_unsupported_case_short_circuits_mock_provider(tmp_path):
    from agent.campaign_agent import CampaignAgent
    from evidence import EvidenceStore as ActualEvidenceStore
    from provider.ollama_provider import OllamaProvider

    class NoNetworkClient:
        def __init__(self):
            self.chat_calls = 0

        def chat(self, **kwargs):
            self.chat_calls += 1
            raise AssertionError("unsupported hard-constraint case must not call the provider")

    client = NoNetworkClient()
    with ActualEvidenceStore(ROOT / "dataset") as store:
        agent = CampaignAgent(store, OllamaProvider(Config(), client=client), trace_dir=tmp_path)
        result = agent.run("case_52")
    assert result.status == "blocked"
    assert result.decision is not None and not result.decision.allocations
    assert client.chat_calls == 0
