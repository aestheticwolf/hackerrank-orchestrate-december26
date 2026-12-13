from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code"))

from code.agent import batch_runner as batch
from code.agent.recovery_runner import RecoveryError, RecoveryRunner
from code.agent.schemas import CampaignDecision, OUTPUT_COLUMNS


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

    def request(self, case_id):
        if case_id not in self.case_ids:
            raise KeyError(case_id)
        return SimpleNamespace(case_id=case_id, budget_usd=Decimal("20"), question="ordinary request")

    def close(self):
        pass


class FakeProvider:
    def __init__(self, config):
        self.config = config
        self.usage = SimpleNamespace(as_dict=lambda: {"request_count": 0, "cost_usd": None})


def _write_dataset(root: Path, requests: list[dict[str, str]]) -> Path:
    dataset = root / "dataset"
    dataset.mkdir(parents=True)
    request_path = dataset / "marketing_requests.csv"
    with request_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_id", "objective", "question"])
        writer.writeheader()
        writer.writerows(requests)
    (dataset / "sample_marketing_requests.csv").write_text("case_id\ncase_sample\n", encoding="utf-8")
    (dataset / "output.csv").write_text(",".join(OUTPUT_COLUMNS) + "\n", encoding="utf-8")
    return dataset


def _decision(case_id: str) -> CampaignDecision:
    return CampaignDecision(case_id=case_id, allocations_json=[], unallocated_budget_usd=Decimal("20"),
                            decision_metrics_json=[], creative_recommendations_json=[],
                            comparisons_json=[], evidence_refs_json=[], rationale="No supported allocation.")


class ScriptedAgent:
    def __init__(self, _store, provider, *, trace_dir, responses, tracker):
        self.provider = provider
        self.trace_dir = Path(trace_dir)
        self.responses = responses
        self.tracker = tracker

    def run(self, case_id):
        self.tracker.append(case_id)
        response = self.responses[case_id]
        status = response.pop(0) if isinstance(response, list) else response
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        trace = self.trace_dir / f"{case_id}-{len(list(self.trace_dir.glob(case_id + '-*.json')))}.json"
        trace.write_text(json.dumps({"case_id": case_id, "status": status,
                                     "validation_status": "passed" if status == "abstained" else "not_run"}),
                         encoding="utf-8")
        return SimpleNamespace(case_id=case_id, status=status,
                               validation_status="passed" if status == "abstained" else "not_run",
                               validation_errors=(), decision=_decision(case_id) if status == "abstained" else None,
                               error=None if status == "abstained" else "mock inference failure",
                               usage={"request_count": 0, "cost_usd": None}, trace_path=trace)


def _context_builder(store, case_id):
    return SimpleNamespace(request=store.request(case_id))


def _source_run(tmp_path: Path, requests: list[dict[str, str]], *, failed_ids=None):
    dataset = _write_dataset(tmp_path, requests)
    ids = [row["case_id"] for row in requests]
    responses = {case_id: "abstained" for case_id in ids}
    for case_id in (failed_ids or [ids[-1]]):
        responses[case_id] = "failed"
    calls: list[str] = []
    runner = batch.BatchRunner(
        repo_root=tmp_path, dataset_dir=dataset, requests_csv=dataset / "marketing_requests.csv",
        contract_csv=dataset / "output.csv", output_csv=tmp_path / "source-output.csv",
        trace_dir=tmp_path / "source-traces", state_dir=tmp_path / "source-state",
        expected_count=len(ids), config=Config(),
        store_factory=lambda path: FakeStore(path, ids), provider_factory=FakeProvider,
        agent_factory=lambda store, provider, *, trace_dir: ScriptedAgent(
            store, provider, trace_dir=trace_dir, responses=responses, tracker=calls),
        context_builder=_context_builder, validator=lambda _decision, _context: [],
        revision_getter=lambda _root: "source-revision")
    result = runner.execute()
    assert result["status"] == "incomplete"
    return runner, dataset, ids, calls


def _recovery(source_runner, dataset, tmp_path, ids, responses, calls, *, validator=None,
              num_predict=2048, case_ids=None):
    return RecoveryRunner(
        dataset_dir=dataset, source_state_dir=source_runner.state_dir,
        source_trace_dir=source_runner.trace_dir, recovery_dir=tmp_path / "recovery",
        output_csv=tmp_path / "output.csv", source_run_id=batch._read_json(source_runner.metadata_path)["run_id"],
        expected_count=len(ids), config=Config(), num_predict=num_predict,
        case_ids=case_ids,
        store_factory=lambda path: FakeStore(path, ids), provider_factory=FakeProvider,
        agent_factory=lambda store, provider, *, trace_dir: ScriptedAgent(
            store, provider, trace_dir=trace_dir, responses=responses, tracker=calls),
        context_builder=_context_builder, validator=validator or (lambda _decision, _context: []),
        revision_getter=lambda _root: "recovery-revision")


def test_prepare_targets_only_unpublishable_cases_and_keeps_source_artifacts_unchanged(tmp_path):
    requests = [{"case_id": f"case_{n}", "objective": "cost_per_outcome", "question": "ordinary"}
                for n in range(1, 4)]
    source, dataset, ids, _calls = _source_run(tmp_path, requests)
    before = {path.name: batch._sha256_file(path) for path in
              (source.metadata_path, source.checkpoint_path, source.spool_path)}
    recover = _recovery(source, dataset, tmp_path, ids, {"case_3": "abstained"}, [])
    result = recover.prepare()
    assert result["recovery_case_ids"] == ["case_3"]
    with recover.target_requests_path.open(encoding="utf-8", newline="") as handle:
        targeted = list(csv.DictReader(handle))
    assert [row["case_id"] for row in targeted] == ["case_3"]
    assert {path.name: batch._sha256_file(path) for path in
            (source.metadata_path, source.checkpoint_path, source.spool_path)} == before
    manifest = json.loads(recover.manifest_path.read_text(encoding="utf-8"))
    assert manifest["source_run_id"] == result["run_id"]
    assert manifest["source_row_checksums"].keys() == {"case_1", "case_2"}


def test_single_case_recovery_probe_isolated_and_cannot_merge_partial_rows(tmp_path):
    requests = [{"case_id": f"case_{n}", "objective": "cost_per_outcome", "question": "ordinary request"}
                for n in range(1, 5)]
    ids = [row["case_id"] for row in requests]
    source, dataset, ids, _source_calls = _source_run(tmp_path, requests, failed_ids=ids[2:])
    source_hashes = {path: batch._sha256_file(path)
                     for path in (source.metadata_path, source.checkpoint_path, source.spool_path)}
    calls: list[str] = []
    recover = _recovery(source, dataset, tmp_path / "probe", ids, {"case_3": "abstained"}, calls,
                        case_ids=["case_3"])
    prepared = recover.prepare()
    assert prepared["recovery_case_ids"] == ["case_3"]
    manifest = json.loads(recover.manifest_path.read_text(encoding="utf-8"))
    assert manifest["subset_only"] is True
    assert manifest["source_missing_case_ids"] == ["case_3", "case_4"]
    assert recover.execute()["status"] == "complete"
    assert calls == ["case_3"]
    with pytest.raises(RecoveryError, match="subset-only probe cannot be merged"):
        recover.merge()
    assert {path: batch._sha256_file(path) for path in source_hashes} == source_hashes


def test_targeted_recovery_uses_fresh_config_and_merge_preserves_original_row_checksums(tmp_path):
    requests = [{"case_id": f"case_{n}", "objective": "cost_per_outcome", "question": "ordinary"}
                for n in range(1, 4)]
    source, dataset, ids, _source_calls = _source_run(tmp_path, requests)
    original_checkpoint = json.loads(source.checkpoint_path.read_text(encoding="utf-8"))
    original_checksums = {case_id: original_checkpoint["cases"][case_id]["output_row_checksum"]
                          for case_id in ids[:2]}
    original_source_files = {path: batch._sha256_file(path) for path in
                             (source.metadata_path, source.checkpoint_path, source.spool_path)}
    calls: list[str] = []
    recover = _recovery(source, dataset, tmp_path, ids, {"case_3": "abstained"}, calls)
    recover.prepare()
    assert recover.config.num_predict == 2048
    result = recover.execute()
    assert result["status"] == "complete"
    assert calls == ["case_3"]
    recovery_meta = json.loads((recover.recovery_state_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert recovery_meta["fingerprint"]["configuration"]["num_predict"] == 2048
    assert recovery_meta["run_id"] != recover.source_run_id

    recover.output_csv.write_text("preexisting output remains until merge\n", encoding="utf-8")
    merged = recover.merge()
    assert merged["status"] == "complete"
    assert merged["rows"] == 3
    assert [row["case_id"] for row in batch._read_rows(recover.output_csv)[1]] == ids
    for case_id, checksum in original_checksums.items():
        row = next(row for row in batch._read_rows(recover.output_csv)[1] if row["case_id"] == case_id)
        assert batch._row_checksum(row) == checksum
    assert {path: batch._sha256_file(path) for path in original_source_files} == original_source_files


def test_targeted_retry_requires_explicit_flag_and_retries_only_unpublishable_ids(tmp_path):
    requests = [{"case_id": f"case_{n}", "objective": "cost_per_outcome", "question": "ordinary"}
                for n in range(1, 4)]
    source, dataset, ids, _source_calls = _source_run(tmp_path, requests)
    calls: list[str] = []
    recover = _recovery(source, dataset, tmp_path, ids, {"case_3": ["failed", "abstained"]}, calls)
    recover.prepare()
    assert recover.execute()["status"] == "incomplete"
    assert calls == ["case_3"]
    assert recover.execute(resume=True)["status"] == "incomplete"
    assert calls == ["case_3"]
    assert recover.execute(resume=True, retry_failed=True)["status"] == "complete"
    assert calls == ["case_3", "case_3"]
    recovery_checkpoint = json.loads((recover.recovery_state_dir / "checkpoint.json").read_text(encoding="utf-8"))
    assert len(recovery_checkpoint["cases"]["case_3"]["attempts"]) == 2


def test_prepare_preserves_replacement_character_in_canonical_request_text(tmp_path):
    question = "Use the Dallas\ufffdFort Worth market when supported by canonical scopes."
    requests = [{"case_id": "case_233", "objective": "cost_per_outcome", "question": question}]
    source, dataset, ids, _calls = _source_run(tmp_path, requests)
    recover = _recovery(source, dataset, tmp_path, ids, {"case_233": "abstained"}, [])
    recover.prepare()
    with recover.target_requests_path.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["question"] == question
    assert "\ufffd" in row["question"]


def test_recovery_refuses_changed_source_checkpoint_after_prepare(tmp_path):
    requests = [{"case_id": f"case_{n}", "objective": "cost_per_outcome", "question": "ordinary"}
                for n in range(1, 4)]
    source, dataset, ids, _calls = _source_run(tmp_path, requests)
    recover = _recovery(source, dataset, tmp_path, ids, {"case_3": "abstained"}, [])
    recover.prepare()
    checkpoint = json.loads(source.checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["cases"]["case_1"]["error_information"] = "changed"
    source.checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    with pytest.raises(RecoveryError, match="changed after recovery preparation"):
        recover.execute()


def test_recovery_allows_num_predict_change_but_rejects_other_model_configuration_changes(tmp_path):
    requests = [{"case_id": f"case_{n}", "objective": "cost_per_outcome", "question": "ordinary"}
                for n in range(1, 4)]
    source, dataset, ids, _calls = _source_run(tmp_path, requests)
    recover = _recovery(source, dataset, tmp_path, ids, {"case_3": "abstained"}, [])
    recover.prepare()
    recover._config = Config(model="different-model:1b", num_predict=2048)
    with pytest.raises(batch.FingerprintMismatchError, match="outside num_predict"):
        recover.execute()


def test_invalid_recovery_decision_cannot_replace_existing_output(tmp_path):
    requests = [{"case_id": f"case_{n}", "objective": "cost_per_outcome", "question": "ordinary"}
                for n in range(1, 4)]
    source, dataset, ids, _source_calls = _source_run(tmp_path, requests)
    calls: list[str] = []
    recover = _recovery(source, dataset, tmp_path, ids, {"case_3": "abstained"}, calls)
    recover.prepare()
    assert recover.execute()["status"] == "complete"
    recover.output_csv.write_text("existing final output\n", encoding="utf-8")
    recover.validator = lambda _decision, context: (
        ["simulated independent validation failure"] if context.request.case_id == "case_3" else [])
    with pytest.raises(batch.OutputValidationError, match="independent validator rejected"):
        recover.merge()
    assert recover.output_csv.read_text(encoding="utf-8") == "existing final output\n"


def test_atomic_merge_failure_keeps_existing_output_and_retains_candidate(tmp_path, monkeypatch):
    requests = [{"case_id": f"case_{n}", "objective": "cost_per_outcome", "question": "ordinary"}
                for n in range(1, 4)]
    source, dataset, ids, _source_calls = _source_run(tmp_path, requests)
    calls: list[str] = []
    recover = _recovery(source, dataset, tmp_path, ids, {"case_3": "abstained"}, calls)
    recover.prepare()
    assert recover.execute()["status"] == "complete"
    original = b"original output stays until complete candidate publication\n"
    recover.output_csv.write_bytes(original)
    real_replace = batch.os.replace

    def fail_final_replace(source_path, target_path):
        if Path(target_path) == recover.output_csv:
            raise PermissionError("simulated destination lock")
        return real_replace(source_path, target_path)

    monkeypatch.setattr(batch.os, "replace", fail_final_replace)
    with pytest.raises(batch.OutputValidationError, match="atomic merged output publication failed") as raised:
        recover.merge()
    assert recover.output_csv.read_bytes() == original
    assert raised.value.candidate_path and raised.value.candidate_path.exists()


def test_merge_recovers_interruption_after_atomic_replace_without_model_calls(tmp_path, monkeypatch):
    requests = [{"case_id": f"case_{n}", "objective": "cost_per_outcome", "question": "ordinary"}
                for n in range(1, 4)]
    source, dataset, ids, _source_calls = _source_run(tmp_path, requests)
    calls: list[str] = []
    recover = _recovery(source, dataset, tmp_path, ids, {"case_3": "abstained"}, calls)
    recover.prepare()
    assert recover.execute()["status"] == "complete"
    original = b"prior output\n"
    recover.output_csv.write_bytes(original)
    real_replace = batch.os.replace

    class SimulatedCrash(BaseException):
        pass

    def replace_then_crash(source_path, target_path):
        real_replace(source_path, target_path)
        if Path(target_path) == recover.output_csv:
            raise SimulatedCrash("after merged output replacement")

    monkeypatch.setattr(batch.os, "replace", replace_then_crash)
    with pytest.raises(SimulatedCrash):
        recover.merge()
    assert recover.output_csv.read_bytes() != original
    monkeypatch.setattr(batch.os, "replace", real_replace)
    result = recover.merge()
    assert result["status"] == "complete"
    assert result["recovered_publication"] is True
    assert calls == ["case_3"]
