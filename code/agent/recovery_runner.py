"""Targeted recovery and checksum-preserving merge for an incomplete batch.

Recovery never edits the source run. It derives a request subset from that
run's nonpublishable checkpoint records, executes only those canonical cases
in a fresh BatchRunner state, and merges the source/recovery rows only after
both provenance chains and every decision pass independent validation.
"""
from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable
import uuid

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from . import batch_runner as batch
from agent.decision_validator import validate_decision
from agent.evidence_context import build_evidence_context
from agent.hard_constraints import UnsupportedHardConstraint, parse_hard_constraints
from agent.schemas import OUTPUT_COLUMNS
from evidence import EvidenceStore
from provider.ollama_provider import OllamaConfig, OllamaProvider


DEFAULT_SOURCE_RUN_ID = "3cc1d6f578c443aa9218d312bca3d4dd"
DEFAULT_SOURCE_STATE = REPO_ROOT / "agent_traces" / "final-gpu-state-20261213"
DEFAULT_SOURCE_TRACES = REPO_ROOT / "agent_traces" / "final-gpu-traces-20261213"
DEFAULT_RECOVERY_DIR = REPO_ROOT / "agent_traces" / "final-gpu-recovery-20261213"
DEFAULT_OUTPUT = REPO_ROOT / "output.csv"


class RecoveryError(batch.BatchRunError):
    """Recovery inputs or merged output failed provenance validation."""


class _CaseSubsetStore:
    """Expose only the targeted IDs to BatchRunner while retaining canonical data access."""

    def __init__(self, store: Any, case_ids: list[str]):
        self._store = store
        self.case_ids = tuple(case_ids)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)

    def close(self) -> None:
        close = getattr(self._store, "close", None)
        if callable(close):
            close()


def _write_request_subset(path: Path, header: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temp = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=header, extrasaction="raise", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


class RecoveryRunner:
    """Run only failed canonical IDs in isolated state, then merge safely."""

    def __init__(self, *, dataset_dir: Path | str = batch.DEFAULT_DATASET,
                 source_state_dir: Path | str = DEFAULT_SOURCE_STATE,
                 source_trace_dir: Path | str = DEFAULT_SOURCE_TRACES,
                 recovery_dir: Path | str = DEFAULT_RECOVERY_DIR,
                 output_csv: Path | str = DEFAULT_OUTPUT,
                 source_run_id: str = DEFAULT_SOURCE_RUN_ID,
                 expected_count: int = 500,
                 config: Any | None = None,
                 num_predict: int | None = None,
                 case_ids: list[str] | None = None,
                 store_factory: Callable[..., Any] = EvidenceStore,
                 provider_factory: Callable[[Any], Any] = OllamaProvider,
                 agent_factory: Callable[..., Any] | None = None,
                 context_builder: Callable[..., Any] = build_evidence_context,
                 validator: Callable[..., list[str]] = validate_decision,
                 revision_getter: Callable[[Path], str] = batch.git_revision):
        self.dataset_dir = Path(dataset_dir).resolve()
        self.source_state_dir = Path(source_state_dir).resolve()
        self.source_trace_dir = Path(source_trace_dir).resolve()
        self.recovery_dir = Path(recovery_dir).resolve()
        self.output_csv = Path(output_csv).resolve()
        self.source_run_id = source_run_id
        self.expected_count = expected_count
        self._config = config
        self.num_predict = num_predict
        self.case_ids = tuple(case_ids) if case_ids is not None else None
        self.store_factory = store_factory
        self.provider_factory = provider_factory
        self.agent_factory = agent_factory or batch.CampaignAgent
        self.context_builder = context_builder
        self.validator = validator
        self.revision_getter = revision_getter
        self.source_metadata_path = self.source_state_dir / "run_metadata.json"
        self.source_checkpoint_path = self.source_state_dir / "checkpoint.json"
        self.source_spool_path = self.source_state_dir / "rows.csv"
        self.manifest_path = self.recovery_dir / "recovery_manifest.json"
        self.target_requests_path = self.recovery_dir / "target_requests.csv"
        self.recovery_state_dir = self.recovery_dir / "state"
        self.recovery_trace_dir = self.recovery_dir / "traces"
        self.recovered_output_path = self.recovery_dir / "recovered.csv"

    @property
    def config(self) -> Any:
        if self._config is None:
            self._config = OllamaConfig.from_env()
        if self.num_predict is not None and getattr(self._config, "num_predict", None) != self.num_predict:
            self._config = replace(self._config, num_predict=self.num_predict)
        return self._config

    def _canonical(self) -> tuple[list[dict[str, str]], list[str]]:
        requests = batch.load_canonical_requests(self.dataset_dir / "marketing_requests.csv",
                                                 expected_count=self.expected_count)
        batch.verify_output_contract_header(self.dataset_dir / "output.csv")
        with (self.dataset_dir / "marketing_requests.csv").open("r", encoding="utf-8-sig", newline="") as handle:
            header = list(csv.DictReader(handle).fieldnames or ())
        return requests, header

    def _read_source(self) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, str]],
                                    list[dict[str, str]], list[str]]:
        requests, _header = self._canonical()
        if not all(path.is_file() for path in (self.source_metadata_path,
                                               self.source_checkpoint_path, self.source_spool_path)):
            raise RecoveryError("Source metadata, checkpoint, or row spool is missing")
        metadata = batch._read_json(self.source_metadata_path)
        checkpoint = batch._read_json(self.source_checkpoint_path)
        if metadata.get("run_id") != self.source_run_id or checkpoint.get("run_id") != self.source_run_id:
            raise RecoveryError("Source run ID does not match the requested completed batch")
        if metadata.get("status") != "incomplete":
            raise RecoveryError("Source run must remain incomplete; recovery does not rewrite source metadata")
        fingerprint = metadata.get("fingerprint") or {}
        if checkpoint.get("fingerprint") != fingerprint.get("input_fingerprint"):
            raise RecoveryError("Source checkpoint and metadata fingerprints disagree")
        if (fingerprint.get("request_csv_sha256") != batch._sha256_file(self.dataset_dir / "marketing_requests.csv")
                or fingerprint.get("dataset_sha256") != batch._hash_tree(
                    self.dataset_dir, include=lambda path: path.name not in {
                        "sample_marketing_requests.csv", "sample_output.csv"})):
            raise RecoveryError("Canonical request or dataset files differ from the source run")
        canonical_ids = [row["case_id"].strip() for row in requests]
        if (metadata.get("canonical_case_order") != canonical_ids
                or len(checkpoint.get("cases", {})) != self.expected_count
                or set(checkpoint.get("cases", {})) != set(canonical_ids)):
            raise RecoveryError("Source checkpoint does not cover the exact canonical request set/order")
        _header, rows = batch._read_rows(self.source_spool_path)
        row_map: dict[str, dict[str, str]] = {}
        for row in rows:
            case_id = row.get("case_id", "")
            if case_id in row_map:
                raise RecoveryError(f"Source row spool contains duplicate case_id {case_id!r}")
            row_map[case_id] = row
        if set(row_map) - set(canonical_ids):
            raise RecoveryError("Source row spool contains noncanonical case IDs")
        case_records = checkpoint["cases"]
        if set(row_map) != {case_id for case_id, record in case_records.items() if record.get("publishable") is True}:
            raise RecoveryError("Source spool IDs do not exactly match source publishable checkpoint records")
        missing_ids = [case_id for case_id in canonical_ids if not case_records[case_id].get("publishable")]
        if len(row_map) + len(missing_ids) != self.expected_count:
            raise RecoveryError("Source publishable and unpublishable counts do not reconcile")
        return metadata, checkpoint, row_map, requests, missing_ids

    def _record_trace_valid(self, record: dict[str, Any], case_id: str, run_id: str,
                            trace_root: Path, fingerprint_id: str) -> bool:
        if not batch.BatchRunner._case_record_identity_valid(record, case_id, run_id):
            return False
        latest = record["attempts"][-1]
        return (record.get("input_fingerprint") == fingerprint_id
                and latest.get("trace_location") == record.get("trace_location")
                and latest.get("trace_sha256") == record.get("trace_sha256")
                and batch._trace_is_valid(
                    record.get("trace_location"), case_id=case_id,
                    expected_status=record.get("execution_status"),
                    expected_dir=trace_root / run_id, run_id=run_id,
                    attempt_id=record.get("attempt_id", ""),
                    expected_checksum=record.get("trace_sha256")))

    def _validate_row_decision(self, row: dict[str, str], record: dict[str, Any], store: Any,
                               case_id: str, label: str) -> list[str]:
        errors: list[str] = []
        try:
            decision = batch._decision_from_row(row)
            context = self.context_builder(store, case_id)
            validation_errors = list(self.validator(decision, context))
            status = record.get("execution_status")
            if status not in {"validated", "abstained", "blocked"}:
                errors.append(f"{label}: unsupported publishable execution status {status!r} for {case_id}")
            if status == "blocked":
                unsupported = [c for c in parse_hard_constraints(context.request)
                               if isinstance(c, UnsupportedHardConstraint)]
                expected = [e for e in validation_errors if e.startswith(
                    f"{case_id} cannot validate explicit question constraint safely:")]
                safe = (not decision.allocations and not decision.decision_metrics
                        and not decision.creative_recommendations and not decision.comparisons
                        and decision.unallocated_budget_usd == store.request(case_id).budget_usd
                        and bool(unsupported) and bool(expected) and len(expected) == len(validation_errors)
                        and record.get("validation_status") == "blocked")
                if not safe:
                    errors.append(f"{label}: blocked case {case_id} is not a safe complete no-allocation decision")
            else:
                if record.get("validation_status") != "passed":
                    errors.append(f"{label}: {case_id} has non-passed validation status {record.get('validation_status')!r}")
                if validation_errors:
                    errors.append(f"{label}: independent validator rejected {case_id}: {validation_errors}")
            allocated = sum((item.allocation_usd for item in decision.allocations), start=0)
            if allocated + decision.unallocated_budget_usd != store.request(case_id).budget_usd:
                errors.append(f"{label}: budget conservation failed for {case_id}")
            if status == "abstained" and decision.allocations:
                errors.append(f"{label}: abstained case {case_id} contains allocations")
        except Exception as exc:
            errors.append(f"{label}: could not independently validate {case_id}: {type(exc).__name__}: {exc}")
        return errors

    def _verify_source_rows(self, metadata: dict[str, Any], checkpoint: dict[str, Any],
                            row_map: dict[str, dict[str, str]]) -> None:
        run_id = metadata["run_id"]
        fingerprint_id = metadata["fingerprint"]["input_fingerprint"]
        store = self.store_factory(self.dataset_dir)
        errors = []
        try:
            for case_id, record in checkpoint["cases"].items():
                if not self._record_trace_valid(record, case_id, run_id, self.source_trace_dir, fingerprint_id):
                    errors.append(f"source trace/checkpoint identity or checksum invalid for {case_id}")
                    continue
                if record.get("publishable"):
                    row = row_map[case_id]
                    if batch._row_checksum(row) != record.get("output_row_checksum"):
                        errors.append(f"source output-row checksum mismatch for {case_id}")
                    errors.extend(self._validate_row_decision(row, record, store, case_id, "source"))
                elif record.get("output_row_checksum") is not None:
                    errors.append(f"unpublishable source case {case_id} unexpectedly has a row checksum")
        finally:
            close = getattr(store, "close", None)
            if callable(close):
                close()
        if errors:
            raise RecoveryError("Source rows failed provenance/decision checks: " + "; ".join(errors[:12]))

    def prepare(self) -> dict[str, Any]:
        metadata, checkpoint, row_map, requests, missing_ids = self._read_source()
        self._verify_source_rows(metadata, checkpoint, row_map)
        if self.manifest_path.exists():
            manifest = batch._read_json(self.manifest_path)
            self._verify_manifest(manifest)
            return {"status": "prepared", "run_id": self.source_run_id,
                    "recovery_case_count": len(manifest["recovery_case_ids"]),
                    "recovery_case_ids": manifest["recovery_case_ids"], "reused_manifest": True}
        self.recovery_dir.mkdir(parents=True, exist_ok=True)
        _requests, header = self._canonical()
        if self.case_ids is not None:
            if len(set(self.case_ids)) != len(self.case_ids):
                raise RecoveryError("Requested targeted case IDs contain duplicates")
            unknown = set(self.case_ids) - set(missing_ids)
            if unknown:
                raise RecoveryError("Single-case probe IDs must be currently unpublishable source cases: "
                                    + ", ".join(sorted(unknown)))
            recovery_case_ids = [case_id for case_id in missing_ids if case_id in set(self.case_ids)]
            if not recovery_case_ids:
                raise RecoveryError("At least one currently unpublishable case ID must be selected")
        else:
            recovery_case_ids = missing_ids
        target_rows = [row for row in requests if row["case_id"].strip() in set(recovery_case_ids)]
        unexpected_files = [path for path in self.recovery_dir.iterdir()
                            if path != self.target_requests_path]
        if unexpected_files:
            raise RecoveryError(f"Recovery directory contains unrelated files and has no manifest: {self.recovery_dir}")
        if self.target_requests_path.exists():
            try:
                with self.target_requests_path.open("r", encoding="utf-8-sig", newline="") as handle:
                    existing_reader = csv.DictReader(handle)
                    existing_rows = list(existing_reader)
                    existing_header = list(existing_reader.fieldnames or ())
            except (OSError, csv.Error) as exc:
                raise RecoveryError(f"Orphaned targeted request subset is unreadable: {exc}") from exc
            if existing_header != header or existing_rows != target_rows:
                raise RecoveryError("Orphaned targeted request subset differs from canonical source rows")
        else:
            _write_request_subset(self.target_requests_path, header, target_rows)
        source_hashes = {"metadata_sha256": batch._sha256_file(self.source_metadata_path),
                         "checkpoint_sha256": batch._sha256_file(self.source_checkpoint_path),
                         "rows_sha256": batch._sha256_file(self.source_spool_path)}
        manifest = {"schema_version": 1, "source_run_id": self.source_run_id,
                    "source_state_dir": str(self.source_state_dir),
                    "source_trace_dir": str(self.source_trace_dir),
                    "source_fingerprint": metadata["fingerprint"],
                    "source_file_hashes": source_hashes,
                    "source_row_checksums": {case_id: checkpoint["cases"][case_id]["output_row_checksum"]
                                             for case_id in row_map},
                    "canonical_case_count": self.expected_count,
                    "recovery_case_ids": recovery_case_ids,
                    "source_missing_case_ids": missing_ids,
                    "subset_only": recovery_case_ids != missing_ids,
                    "target_requests_sha256": batch._sha256_file(self.target_requests_path),
                    "created_at": datetime.now(timezone.utc).isoformat()}
        batch._atomic_write_json(self.manifest_path, manifest)
        return {"status": "prepared", "run_id": self.source_run_id,
                "recovery_case_count": len(recovery_case_ids), "recovery_case_ids": recovery_case_ids,
                "reused_manifest": False}

    def _verify_manifest(self, manifest: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any],
                                                                 dict[str, dict[str, str]], list[dict[str, str]], list[str]]:
        if manifest.get("source_run_id") != self.source_run_id:
            raise RecoveryError("Recovery manifest is bound to a different source run")
        metadata, checkpoint, row_map, requests, missing_ids = self._read_source()
        current_hashes = {"metadata_sha256": batch._sha256_file(self.source_metadata_path),
                          "checkpoint_sha256": batch._sha256_file(self.source_checkpoint_path),
                          "rows_sha256": batch._sha256_file(self.source_spool_path)}
        if current_hashes != manifest.get("source_file_hashes"):
            raise RecoveryError("Source run files changed after recovery preparation; refusing to merge")
        if missing_ids != manifest.get("source_missing_case_ids", manifest.get("recovery_case_ids")):
            raise RecoveryError("Source unpublishable case set changed after preparation")
        recovery_ids = manifest.get("recovery_case_ids")
        if (not isinstance(recovery_ids, list) or not recovery_ids
                or len(recovery_ids) != len(set(recovery_ids))
                or any(case_id not in missing_ids for case_id in recovery_ids)
                or recovery_ids != [case_id for case_id in missing_ids if case_id in set(recovery_ids)]):
            raise RecoveryError("Recovery manifest case IDs are not a canonical subset of source failures")
        if self.case_ids is not None and list(self.case_ids) != recovery_ids:
            raise RecoveryError("Requested case IDs differ from the prepared recovery manifest")
        if (not self.target_requests_path.is_file()
                or batch._sha256_file(self.target_requests_path) != manifest.get("target_requests_sha256")):
            raise RecoveryError("Targeted request subset is missing or changed")
        _canonical, expected_header = self._canonical()
        expected_rows = [row for row in requests if row["case_id"].strip() in set(recovery_ids)]
        try:
            with self.target_requests_path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                actual_rows = list(reader)
                actual_header = list(reader.fieldnames or ())
        except (OSError, csv.Error) as exc:
            raise RecoveryError(f"Targeted request subset is unreadable: {exc}") from exc
        if actual_header != expected_header or actual_rows != expected_rows:
            raise RecoveryError("Targeted request subset does not match canonical selected case rows")
        self._verify_source_rows(metadata, checkpoint, row_map)
        return metadata, checkpoint, row_map, requests, missing_ids

    def _make_batch_runner(self) -> batch.BatchRunner:
        if not self.manifest_path.is_file():
            raise RecoveryError("Run --prepare before starting targeted recovery")
        manifest = batch._read_json(self.manifest_path)
        source_metadata, _checkpoint, _rows, _requests, _missing = self._verify_manifest(manifest)
        source_config = source_metadata.get("configuration") or {}
        active_config = batch.public_configuration(self.config)
        mismatches = [key for key, value in source_config.items()
                      if key != "num_predict" and active_config.get(key) != value]
        if mismatches:
            raise batch.FingerprintMismatchError(
                "Recovery configuration differs from source run outside num_predict: "
                + ", ".join(sorted(mismatches)))
        old_limit = source_config.get("num_predict")
        new_limit = active_config.get("num_predict")
        if old_limit is not None and new_limit is not None and new_limit < old_limit:
            raise batch.FingerprintMismatchError("Recovery num_predict cannot be lower than the source run")
        case_ids = manifest["recovery_case_ids"]

        def subset_store_factory(path):
            return _CaseSubsetStore(self.store_factory(path), case_ids)

        return batch.BatchRunner(
            repo_root=REPO_ROOT, dataset_dir=self.dataset_dir, requests_csv=self.target_requests_path,
            contract_csv=self.dataset_dir / "output.csv", output_csv=self.recovered_output_path,
            trace_dir=self.recovery_trace_dir, state_dir=self.recovery_state_dir,
            expected_count=len(case_ids), config=self.config, store_factory=subset_store_factory,
            provider_factory=self.provider_factory, agent_factory=self.agent_factory,
            context_builder=self.context_builder, validator=self.validator,
            revision_getter=self.revision_getter)

    def execute(self, *, resume: bool = False, retry_failed: bool = False) -> dict[str, Any]:
        return self._make_batch_runner().execute(resume=resume, retry_failed=retry_failed)

    def _record_sources(self, source_metadata: dict[str, Any], source_checkpoint: dict[str, Any],
                        recovery_metadata: dict[str, Any], recovery_checkpoint: dict[str, Any]
                        ) -> dict[str, tuple[dict[str, Any], str, Path, str]]:
        result = {}
        for metadata, checkpoint, trace_root in (
                (source_metadata, source_checkpoint, self.source_trace_dir),
                (recovery_metadata, recovery_checkpoint, self.recovery_trace_dir)):
            run_id = metadata.get("run_id")
            fingerprint_id = (metadata.get("fingerprint") or {}).get("input_fingerprint")
            if checkpoint.get("run_id") != run_id or not fingerprint_id:
                raise RecoveryError("A merged run has inconsistent metadata/checkpoint identity")
            for case_id, record in checkpoint.get("cases", {}).items():
                if not batch.BatchRunner._case_record_identity_valid(record, case_id, run_id):
                    raise RecoveryError(f"Case record is not bound to its active run: {case_id}")
                if not self._record_trace_valid(record, case_id, run_id, trace_root, fingerprint_id):
                    raise RecoveryError(f"Trace is missing, altered, or mismatched for {case_id}")
                result[case_id] = (record, run_id, trace_root, fingerprint_id)
        return result

    def _validate_merged_rows(self, path: Path, canonical_ids: list[str], row_sources: dict[str, tuple],
                              store: Any) -> list[str]:
        errors: list[str] = []
        try:
            _header, rows = batch._read_rows(path)
        except batch.BatchRunError as exc:
            return [str(exc)]
        actual_ids = [row.get("case_id", "") for row in rows]
        if actual_ids != canonical_ids:
            errors.append("merged output case IDs are missing, duplicated, unexpected, or out of canonical order")
        if len(rows) != len(canonical_ids):
            errors.append(f"expected {len(canonical_ids)} merged rows; found {len(rows)}")
        for line, row in enumerate(rows, start=2):
            case_id = row.get("case_id", "")
            source = row_sources.get(case_id)
            if source is None:
                errors.append(f"CSV line {line}: no source checkpoint record for {case_id}")
                continue
            record, run_id, trace_root, _fingerprint = source
            try:
                batch._decision_from_row(row)
            except Exception as exc:
                errors.append(f"CSV line {line}: invalid decision/JSON for {case_id}: {exc}")
                continue
            if not record.get("publishable") or record.get("case_id") != case_id:
                errors.append(f"CSV line {line}: nonpublishable or mismatched source record for {case_id}")
            if batch._row_checksum(row) != record.get("output_row_checksum"):
                errors.append(f"CSV line {line}: row checksum mismatch for {case_id}")
            if not batch._trace_is_valid(
                    record.get("trace_location"), case_id=case_id,
                    expected_status=record.get("execution_status"), expected_dir=trace_root / run_id,
                    run_id=run_id, attempt_id=record.get("attempt_id", ""),
                    expected_checksum=record.get("trace_sha256")):
                errors.append(f"CSV line {line}: trace binding/checksum invalid for {case_id}")
            errors.extend(self._validate_row_decision(row, record, store, case_id, f"CSV line {line}"))
        return errors

    def _publish_merge(self, rows: list[dict[str, str]], canonical_ids: list[str], row_sources: dict[str, tuple],
                       store: Any, source_run_id: str, recovery_run_id: str) -> dict[str, Any]:
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        merge_state = self.recovery_dir / "merge-state"
        merge_state.mkdir(parents=True, exist_ok=True)
        intent_path = merge_state / "publication_intent.json"
        if intent_path.is_file():
            old_intent = batch._read_json(intent_path)
            if (old_intent.get("source_run_id") == source_run_id
                    and old_intent.get("recovery_run_id") == recovery_run_id
                    and self.output_csv.is_file()
                    and batch._sha256_file(self.output_csv) == old_intent.get("expected_sha256")):
                errors = self._validate_merged_rows(self.output_csv, canonical_ids, row_sources, store)
                if not errors:
                    old_intent["state"] = "published_verified"
                    old_intent["published_at"] = old_intent.get("published_at") or datetime.now(timezone.utc).isoformat()
                    batch._atomic_write_json(intent_path, old_intent)
                    return {"status": "complete", "output_csv": str(self.output_csv),
                            "output_sha256": old_intent["expected_sha256"], "rows": len(rows),
                            "recovered_publication": True}
            if (old_intent.get("source_run_id") == source_run_id
                    and old_intent.get("recovery_run_id") == recovery_run_id):
                current_sha = batch._sha256_file(self.output_csv) if self.output_csv.is_file() else None
                expected_previous = old_intent.get("previous_output_sha256")
                if ((old_intent.get("previous_output_existed") and current_sha != expected_previous)
                        or (not old_intent.get("previous_output_existed") and current_sha is not None)):
                    self._restore_interrupted_merge_output(old_intent, current_sha)
                    raise RecoveryError("Output differs from both the interrupted merge candidate and its recorded prior artifact")
        candidate = self.output_csv.with_name(
            f".{self.output_csv.name}.candidate-{source_run_id[:8]}-{uuid.uuid4().hex}.csv")
        batch._write_rows_atomic(candidate, rows)
        errors = self._validate_merged_rows(candidate, canonical_ids, row_sources, store)
        if errors:
            batch._atomic_write_json(merge_state / "validation_errors.json",
                                     {"candidate": str(candidate), "errors": errors})
            raise batch.OutputValidationError(errors, candidate)
        expected_sha = batch._sha256_file(candidate)
        previous_exists = self.output_csv.is_file()
        backup = merge_state / f"previous-output-{uuid.uuid4().hex}.bak"
        previous_sha = batch._sha256_file(self.output_csv) if previous_exists else None
        backup_sha = None
        if previous_exists:
            batch._atomic_write_bytes(backup, self.output_csv.read_bytes())
            backup_sha = batch._sha256_file(backup)
            if backup_sha != previous_sha:
                batch._atomic_write_json(merge_state / "publication_error.json",
                                         {"error": "previous output backup checksum mismatch"})
                raise batch.OutputValidationError(["previous output backup verification failed"], candidate)
        intent = {"source_run_id": source_run_id, "recovery_run_id": recovery_run_id,
                  "expected_sha256": expected_sha, "row_count": len(rows),
                  "candidate_location": str(candidate), "candidate_validated": True,
                  "previous_output_existed": previous_exists, "previous_output_sha256": previous_sha,
                  "previous_output_backup_sha256": backup_sha,
                  "previous_output_backup": str(backup) if previous_exists else None,
                  "state": "prepared", "created_at": datetime.now(timezone.utc).isoformat()}
        batch._atomic_write_json(intent_path, intent)
        try:
            os.replace(candidate, self.output_csv)
        except OSError as exc:
            batch._atomic_write_json(merge_state / "publication_error.json", {"error": str(exc)})
            raise batch.OutputValidationError([f"atomic merged output publication failed: {exc}"], candidate) from exc
        if batch._sha256_file(self.output_csv) != expected_sha:
            self._restore_interrupted_merge_output(intent, batch._sha256_file(self.output_csv))
            raise batch.OutputValidationError(["published merged output checksum differs from validated candidate"], candidate)
        errors = self._validate_merged_rows(self.output_csv, canonical_ids, row_sources, store)
        if errors:
            self._restore_interrupted_merge_output(intent, expected_sha)
            raise batch.OutputValidationError(errors, candidate)
        intent["state"] = "published_verified"
        intent["published_at"] = datetime.now(timezone.utc).isoformat()
        batch._atomic_write_json(intent_path, intent)
        return {"status": "complete", "output_csv": str(self.output_csv),
                "output_sha256": expected_sha, "rows": len(rows), "recovered_publication": False}

    def _restore_interrupted_merge_output(self, intent: dict[str, Any], current_sha: str | None) -> None:
        """Restore a checksum-verified prior artifact after a failed interrupted publish."""
        if intent.get("previous_output_existed"):
            backup = Path(intent.get("previous_output_backup") or "")
            expected_previous = intent.get("previous_output_sha256")
            expected_backup = intent.get("previous_output_backup_sha256")
            if (not backup.is_file() or not expected_previous or expected_backup != expected_previous
                    or batch._sha256_file(backup) != expected_previous):
                raise RecoveryError("Cannot restore prior output: verified merge backup is missing or corrupt")
            if current_sha != expected_previous:
                batch._atomic_write_bytes(self.output_csv, backup.read_bytes())
                if batch._sha256_file(self.output_csv) != expected_previous:
                    raise RecoveryError("Restored prior output checksum does not match its recorded checksum")
        elif current_sha is not None:
            # The durable intent proves this path was created by this merge.
            if current_sha == intent.get("expected_sha256") and self.output_csv.is_file():
                self.output_csv.unlink()

    def merge(self) -> dict[str, Any]:
        if not self.manifest_path.is_file():
            raise RecoveryError("Recovery manifest is missing; prepare targeted recovery first")
        self.recovery_state_dir.mkdir(parents=True, exist_ok=True)
        lock_paths = {self.recovery_state_dir / ".batch-run.lock",
                      self.output_csv.with_name(f".{self.output_csv.name}.batch-run.lock")}
        with ExitStack() as stack:
            for lock_path in sorted(lock_paths, key=lambda path: str(path.resolve()).casefold()):
                stack.enter_context(batch._InterProcessLock(lock_path))
            return self._merge_locked()

    def _merge_locked(self) -> dict[str, Any]:
        manifest = batch._read_json(self.manifest_path)
        source_metadata, source_checkpoint, source_rows, requests, missing_ids = self._verify_manifest(manifest)
        if manifest.get("subset_only"):
            raise RecoveryError("A subset-only probe cannot be merged into the final CSV")
        recovery_batch = self._make_batch_runner()
        recovery_result = recovery_batch.validate_output()
        recovery_metadata = batch._read_json(recovery_batch.metadata_path)
        recovery_checkpoint = batch._read_json(recovery_batch.checkpoint_path)
        if recovery_metadata.get("status") != "complete":
            raise RecoveryError("Targeted recovery run is not complete")
        recovery_rows_raw = batch._read_rows(recovery_batch.spool_path)[1]
        recovery_rows: dict[str, dict[str, str]] = {}
        for row in recovery_rows_raw:
            case_id = row.get("case_id", "")
            if case_id in recovery_rows:
                raise RecoveryError(f"Recovery spool contains duplicate case_id {case_id!r}")
            recovery_rows[case_id] = row
        if set(recovery_rows) != set(missing_ids) or set(recovery_checkpoint.get("cases", {})) != set(missing_ids):
            raise RecoveryError("Recovery rows/checkpoint do not exactly cover the source run's missing cases")
        if recovery_result.get("row_count") != len(missing_ids):
            raise RecoveryError("Recovery output row count does not match the targeted case set")
        source_checksums = manifest.get("source_row_checksums", {})
        for case_id, original_checksum in source_checksums.items():
            if (case_id not in source_rows or batch._row_checksum(source_rows[case_id]) != original_checksum
                    or source_checkpoint["cases"][case_id].get("output_row_checksum") != original_checksum):
                raise RecoveryError(f"An original publishable row checksum changed for {case_id}")
        rows_by_id = {**source_rows, **recovery_rows}
        canonical_ids = [row["case_id"].strip() for row in requests]
        if set(rows_by_id) != set(canonical_ids) or len(rows_by_id) != self.expected_count:
            raise RecoveryError("Merged row set is not exactly the canonical request set")
        records = self._record_sources(source_metadata, source_checkpoint,
                                       recovery_metadata, recovery_checkpoint)
        if set(records) != set(canonical_ids):
            raise RecoveryError("Merged checkpoint records do not cover exactly the canonical cases")
        ordered_rows = [rows_by_id[case_id] for case_id in canonical_ids]
        full_store = self.store_factory(self.dataset_dir)
        try:
            result = self._publish_merge(ordered_rows, canonical_ids, records, full_store,
                                         source_metadata["run_id"], recovery_metadata["run_id"])
        finally:
            close = getattr(full_store, "close", None)
            if callable(close):
                close()
        return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Recover only unpublishable cases and merge verified rows")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true", help="validate source artifacts and create the targeted request subset")
    modes.add_argument("--run", action="store_true", help="run the prepared targeted recovery set once")
    modes.add_argument("--resume", action="store_true", help="resume the separate targeted recovery run")
    modes.add_argument("--merge", action="store_true", help="validate and atomically merge source and recovered rows")
    parser.add_argument("--dataset-dir", type=Path, default=batch.DEFAULT_DATASET)
    parser.add_argument("--source-state-dir", type=Path, default=DEFAULT_SOURCE_STATE)
    parser.add_argument("--source-trace-dir", type=Path, default=DEFAULT_SOURCE_TRACES)
    parser.add_argument("--recovery-dir", type=Path, default=DEFAULT_RECOVERY_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="merge destination; untouched until the complete candidate validates")
    parser.add_argument("--source-run-id", default=DEFAULT_SOURCE_RUN_ID)
    parser.add_argument("--case-id", action="append", dest="case_ids",
                        help="prepare a one-case/selected-case probe from source failures; repeat to select multiple IDs")
    parser.add_argument("--num-predict", type=int,
                        help="override only OLLAMA_NUM_PREDICT; recorded in the new recovery fingerprint")
    parser.add_argument("--retry-failed", action="store_true", help="retry unpublishable targeted cases; requires --resume")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.retry_failed and not args.resume:
            raise RecoveryError("--retry-failed requires --resume")
        recovery = RecoveryRunner(
            dataset_dir=args.dataset_dir, source_state_dir=args.source_state_dir,
            source_trace_dir=args.source_trace_dir, recovery_dir=args.recovery_dir,
            output_csv=args.output, source_run_id=args.source_run_id,
            num_predict=args.num_predict, case_ids=args.case_ids)
        if args.prepare:
            result = recovery.prepare()
        elif args.run:
            result = recovery.execute()
        elif args.resume:
            result = recovery.execute(resume=True, retry_failed=args.retry_failed)
        else:
            result = recovery.merge()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("status") == "complete" or args.prepare else 2
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"},
                         ensure_ascii=False, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
