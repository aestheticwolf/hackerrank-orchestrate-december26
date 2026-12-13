"""Sequential, resumable execution for the 500 canonical scored requests.

Use ``python -m code.agent.batch_runner --help`` for the CLI.  The module never
uses sample requests, runs cases sequentially, records each attempt separately,
and publishes output.csv only after an independent read-back validation.
"""
from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from decimal import Decimal
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit
import uuid

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from agent.campaign_agent import CampaignAgent
from agent.decision_validator import validate_decision
from agent.evidence_context import build_evidence_context
from agent.hard_constraints import UnsupportedHardConstraint, parse_hard_constraints
from agent.schemas import CampaignDecision, OUTPUT_COLUMNS, decision_to_output_row
from agent.trace import TraceRecorder
from evidence import EvidenceStore
from provider.ollama_provider import OllamaConfig, OllamaProvider


JSON_COLUMNS = tuple(column for column in OUTPUT_COLUMNS if column.endswith("_json"))
DEFAULT_DATASET = REPO_ROOT / "dataset"
DEFAULT_OUTPUT = REPO_ROOT / "output.csv"
DEFAULT_TRACE_DIR = REPO_ROOT / "agent_traces" / "phase6"
DEFAULT_STATE_DIR = REPO_ROOT / "agent_traces" / "phase6-state"


class BatchRunError(RuntimeError):
    """Base class for preflight, checkpoint, and publication failures."""


class FingerprintMismatchError(BatchRunError):
    pass


class OutputValidationError(BatchRunError):
    def __init__(self, errors: list[str], candidate_path: Path | None = None):
        self.errors = errors
        self.candidate_path = candidate_path
        suffix = f"; candidate retained at {candidate_path}" if candidate_path else ""
        super().__init__("Output validation failed: " + "; ".join(errors) + suffix)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _atomic_write_json(path: Path, value: Any) -> None:
    _atomic_write_bytes(path, _canonical_json(value) + b"\n")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BatchRunError(f"Cannot read checkpoint file {path}: {exc}") from exc


def load_canonical_requests(requests_csv: Path | str, *, expected_count: int = 500) -> list[dict[str, str]]:
    """Read and validate only the canonical scored-request CSV."""
    path = Path(requests_csv)
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "case_id" not in reader.fieldnames:
                raise BatchRunError(f"{path} must contain a case_id column")
            rows = list(reader)
    except OSError as exc:
        raise BatchRunError(f"Cannot read canonical requests {path}: {exc}") from exc
    ids = [(row.get("case_id") or "").strip() for row in rows]
    if any(not case_id for case_id in ids):
        raise BatchRunError("Canonical request CSV contains an empty case_id")
    invalid = [case_id for case_id in ids if not re.fullmatch(r"case_[A-Za-z0-9_-]+", case_id)]
    if invalid:
        raise BatchRunError(f"Canonical request CSV contains malformed case IDs: {invalid[:5]}")
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if duplicates:
        raise BatchRunError(f"Canonical request CSV contains duplicate case IDs: {duplicates[:10]}")
    if len(rows) != expected_count:
        raise BatchRunError(f"Expected exactly {expected_count} scored requests; found {len(rows)}")
    return rows


def verify_output_contract_header(contract_csv: Path | str) -> tuple[str, ...]:
    path = Path(contract_csv)
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            header = tuple(next(csv.reader(handle), ()))
    except OSError as exc:
        raise BatchRunError(f"Cannot read output contract header {path}: {exc}") from exc
    if header != OUTPUT_COLUMNS:
        raise BatchRunError(f"Output contract header mismatch: expected {OUTPUT_COLUMNS}; found {header}")
    return header


def _safe_base_url(value: str) -> str:
    parsed = urlsplit(value)
    hostname = parsed.hostname or ""
    if parsed.port:
        hostname += f":{parsed.port}"
    # Credentials, query parameters, and fragments never enter run metadata.
    return urlunsplit((parsed.scheme, hostname, parsed.path, "", ""))


def public_configuration(config: Any) -> dict[str, Any]:
    """Return reproducibility settings without credentials or secret values."""
    names = ("model", "timeout_seconds", "max_retries", "retry_delay_seconds", "temperature",
             "num_ctx", "num_predict", "think", "max_tool_rounds")
    result = {name: getattr(config, name) for name in names if hasattr(config, name)}
    base_url = getattr(config, "base_url", None)
    if base_url:
        result["base_url"] = _safe_base_url(base_url)
    return result


def _hash_tree(root: Path, *, include: Callable[[Path], bool] | None = None) -> str:
    digest = hashlib.sha256()
    root = root.resolve(strict=True)
    files = sorted(path for path in root.rglob("*") if path.is_file()
                   and (include is None or include(path)))
    for path in files:
        resolved = path.resolve(strict=True)
        if root not in resolved.parents:
            raise BatchRunError(f"Input path escapes its root: {path}")
        rel = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(rel).to_bytes(4, "big"))
        digest.update(rel)
        digest.update(bytes.fromhex(_sha256_file(resolved)))
    return digest.hexdigest()


def git_revision(repo_root: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                              check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise BatchRunError(f"Cannot determine Git revision: {exc}") from exc


def create_run_fingerprint(*, repo_root: Path, dataset_dir: Path, requests_csv: Path,
                           config: Any, revision: str | None = None) -> dict[str, Any]:
    """Fingerprint source inputs, runtime code, Git revision, and safe config."""
    source_dirs = (repo_root / "code" / "agent", repo_root / "code" / "evidence",
                   repo_root / "code" / "provider")
    runtime_digest = hashlib.sha256()
    for source_dir in source_dirs:
        if not source_dir.is_dir():
            continue
        for path in sorted(source_dir.rglob("*.py")):
            runtime_digest.update(path.relative_to(repo_root).as_posix().encode("utf-8"))
            runtime_digest.update(bytes.fromhex(_sha256_file(path)))
    inputs = {
        "git_revision": revision or git_revision(repo_root),
        "request_csv_sha256": _sha256_file(requests_csv),
        # Worked examples are intentionally outside scored execution and are
        # excluded from both case enumeration and the scored-input fingerprint.
        "dataset_sha256": _hash_tree(
            dataset_dir, include=lambda path: path.name not in {
                "sample_marketing_requests.csv", "sample_output.csv"}),
        "runtime_code_sha256": runtime_digest.hexdigest(),
        "configuration": public_configuration(config),
    }
    inputs["input_fingerprint"] = _sha256_bytes(_canonical_json(inputs))
    return inputs


def _row_checksum(row: dict[str, str]) -> str:
    return _sha256_bytes(_canonical_json({column: row[column] for column in OUTPUT_COLUMNS}))


def _decision_from_row(row: dict[str, str]) -> CampaignDecision:
    parsed: dict[str, Any] = dict(row)
    for column in JSON_COLUMNS:
        try:
            parsed[column] = json.loads(row[column])
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"{column} is not valid JSON: {exc}") from exc
        if not isinstance(parsed[column], list):
            raise ValueError(f"{column} must contain a JSON array")
    return CampaignDecision.model_validate(parsed)


def _write_rows_atomic(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS, extrasaction="raise", lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row[key] for key in OUTPUT_COLUMNS})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _read_rows(path: Path) -> tuple[tuple[str, ...], list[dict[str, str]]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            header = tuple(reader.fieldnames or ())
            if header != OUTPUT_COLUMNS:
                raise ValueError(f"CSV header must be exactly {OUTPUT_COLUMNS}; found {header}")
            rows = list(reader)
    except (OSError, csv.Error, ValueError) as exc:
        raise BatchRunError(f"Cannot read output CSV {path}: {exc}") from exc
    return header, rows


def _agent_trace_is_valid(path: str | Path | None, case_id: str,
                          expected_status: str | None = None) -> bool:
    if not path:
        return False
    try:
        trace = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (isinstance(trace, dict) and trace.get("case_id") == case_id
            and trace.get("status") != "running"
            and (expected_status is None or trace.get("status") == expected_status))


def _without_thinking(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_thinking(item) for key, item in value.items() if key != "thinking"}
    if isinstance(value, list):
        return [_without_thinking(item) for item in value]
    return value


def _finalize_trace(path: Path, *, run_id: str, case_id: str, attempt_id: str,
                    execution_status: str, agent_status: str | None = None) -> str:
    trace = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(trace, dict) or trace.get("case_id") != case_id:
        raise BatchRunError("Agent trace does not match the executed case")
    trace = _without_thinking(trace)
    trace["status"] = execution_status
    trace["batch_binding"] = {"run_id": run_id, "case_id": case_id,
                              "attempt_id": attempt_id, "execution_status": execution_status,
                              "agent_status": agent_status}
    _atomic_write_json(path, trace)
    return _sha256_file(path)


def _trace_is_valid(path: str | Path | None, *, case_id: str, expected_status: str,
                    expected_dir: Path, run_id: str, attempt_id: str,
                    expected_checksum: str | None) -> bool:
    if not path or not expected_checksum:
        return False
    candidate = Path(path)
    try:
        root = expected_dir.resolve(strict=True)
        resolved = candidate.resolve(strict=True)
        if resolved.parent != root or _sha256_file(resolved) != expected_checksum:
            return False
        trace = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, RuntimeError):
        return False
    binding = trace.get("batch_binding") if isinstance(trace, dict) else None
    return (isinstance(trace, dict) and trace.get("case_id") == case_id
            and trace.get("status") == expected_status
            and isinstance(binding, dict)
            and binding.get("run_id") == run_id
            and binding.get("case_id") == case_id
            and binding.get("attempt_id") == attempt_id
            and binding.get("execution_status") == expected_status)


def _trace_is_in_directory(path: str | Path | None, expected_dir: Path) -> bool:
    if not path:
        return False
    try:
        return Path(path).resolve(strict=True).parent == expected_dir.resolve(strict=True)
    except (OSError, RuntimeError):
        return False


class _InterProcessLock:
    """Non-blocking OS lock; the kernel releases it if the process exits."""
    def __init__(self, path: Path):
        self.path = path
        self.handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        try:
            self.handle.seek(0, os.SEEK_END)
            if self.handle.tell() == 0:
                self.handle.write(b"\0")
                self.handle.flush()
            self.handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.handle.close()
            self.handle = None
            if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK, 13, 36}:
                raise BatchRunError(f"Another batch process owns required lock: {self.path}") from exc
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.handle is None:
            return
        try:
            self.handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        finally:
            self.handle.close()
            self.handle = None


class BatchRunner:
    """Owns a single sequential run and its atomic resume state."""
    def __init__(self, *, repo_root: Path | str = REPO_ROOT,
                 dataset_dir: Path | str = DEFAULT_DATASET,
                 requests_csv: Path | str | None = None,
                 contract_csv: Path | str | None = None,
                 output_csv: Path | str = DEFAULT_OUTPUT,
                 trace_dir: Path | str = DEFAULT_TRACE_DIR,
                 state_dir: Path | str = DEFAULT_STATE_DIR,
                 expected_count: int = 500,
                 config: Any | None = None,
                 store_factory: Callable[..., Any] = EvidenceStore,
                 provider_factory: Callable[[Any], Any] = OllamaProvider,
                 agent_factory: Callable[..., Any] = CampaignAgent,
                 context_builder: Callable[..., Any] = build_evidence_context,
                 validator: Callable[..., list[str]] = validate_decision,
                 revision_getter: Callable[[Path], str] = git_revision):
        self.repo_root = Path(repo_root).resolve()
        self.dataset_dir = Path(dataset_dir).resolve()
        self.requests_csv = Path(requests_csv or (self.dataset_dir / "marketing_requests.csv")).resolve()
        self.contract_csv = Path(contract_csv or (self.dataset_dir / "output.csv")).resolve()
        self.output_csv = Path(output_csv).resolve()
        self.trace_dir = Path(trace_dir).resolve()
        self.state_dir = Path(state_dir).resolve()
        self.expected_count = expected_count
        # Keep data-only preflight independent from provider configuration.
        self._config = config
        self.store_factory = store_factory
        self.provider_factory = provider_factory
        self.agent_factory = agent_factory
        self.context_builder = context_builder
        self.validator = validator
        self.revision_getter = revision_getter
        self.metadata_path = self.state_dir / "run_metadata.json"
        self.checkpoint_path = self.state_dir / "checkpoint.json"
        self.spool_path = self.state_dir / "rows.csv"

    @property
    def config(self) -> Any:
        if self._config is None:
            self._config = OllamaConfig.from_env()
        return self._config

    def preflight(self) -> dict[str, Any]:
        rows = load_canonical_requests(self.requests_csv, expected_count=self.expected_count)
        verify_output_contract_header(self.contract_csv)
        return {"request_count": len(rows), "case_ids": [row["case_id"].strip() for row in rows],
                "header": list(OUTPUT_COLUMNS), "sample_requests_excluded": True}

    def _fingerprint(self) -> dict[str, Any]:
        self.preflight()
        return create_run_fingerprint(repo_root=self.repo_root, dataset_dir=self.dataset_dir,
                                      requests_csv=self.requests_csv, config=self.config,
                                      revision=self.revision_getter(self.repo_root))

    def _run_trace_dir(self, run_id: str) -> Path:
        return self.trace_dir / run_id

    @contextmanager
    def _execution_locks(self):
        # A state lock protects checkpoint/spool mutation; an output lock
        # prevents distinct runs from racing to publish one destination.
        paths = {self.state_dir / ".batch-run.lock",
                 self.output_csv.with_name(f".{self.output_csv.name}.batch-run.lock")}
        with ExitStack() as stack:
            for path in sorted(paths, key=lambda item: str(item.resolve()).casefold()):
                stack.enter_context(_InterProcessLock(path))
            yield

    def _new_state(self, fingerprint: dict[str, Any], requests: list[dict[str, str]]) -> tuple[dict, dict]:
        run_id = uuid.uuid4().hex
        now = datetime.now(timezone.utc).isoformat()
        model = public_configuration(self.config).get("model", "unavailable")
        metadata = {"run_id": run_id, "created_at": now, "status": "running",
                    "fingerprint": fingerprint, "model_name": model,
                    "configuration": public_configuration(self.config),
                    "canonical_case_count": len(requests), "canonical_case_order": [r["case_id"].strip() for r in requests]}
        cases = {}
        for row in requests:
            case_id = row["case_id"].strip()
            cases[case_id] = self._blank_case_record(run_id, case_id, fingerprint, model)
        checkpoint = {"run_id": run_id, "fingerprint": fingerprint["input_fingerprint"], "cases": cases}
        self.state_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(self.metadata_path, metadata)
        _atomic_write_json(self.checkpoint_path, checkpoint)
        _write_rows_atomic(self.spool_path, [])
        return metadata, checkpoint

    @staticmethod
    def _blank_case_record(run_id: str, case_id: str, fingerprint: dict[str, Any], model: str) -> dict[str, Any]:
        return {"run_id": run_id, "case_id": case_id, "execution_status": "pending",
                "validation_status": "not_run", "trace_location": None, "model_name": model,
                "git_commit": fingerprint["git_revision"],
                "input_fingerprint": fingerprint["input_fingerprint"],
                "configuration": fingerprint["configuration"], "usage_metrics": None,
                "output_row_checksum": None, "trace_sha256": None, "attempt_id": None,
                "error_information": None,
                "publishable": False, "attempts": []}

    def _load_resume_state(self, fingerprint: dict[str, Any], requests: list[dict[str, str]]) -> tuple[dict, dict]:
        if not self.metadata_path.is_file() or not self.checkpoint_path.is_file():
            raise BatchRunError("Cannot resume: run metadata or checkpoint is missing")
        metadata = _read_json(self.metadata_path)
        checkpoint = _read_json(self.checkpoint_path)
        if metadata.get("fingerprint") != fingerprint or checkpoint.get("fingerprint") != fingerprint["input_fingerprint"]:
            raise FingerprintMismatchError("Cannot resume: dataset, runtime code, Git revision, or model configuration changed")
        expected_ids = [row["case_id"].strip() for row in requests]
        if metadata.get("canonical_case_order") != expected_ids or set(checkpoint.get("cases", {})) != set(expected_ids):
            raise FingerprintMismatchError("Cannot resume: canonical case IDs or order changed")
        if metadata.get("run_id") != checkpoint.get("run_id"):
            raise BatchRunError("Run metadata and checkpoint run IDs do not match")
        active_run_id = metadata.get("run_id")
        for case_id in expected_ids:
            record = checkpoint["cases"].get(case_id)
            if not self._case_record_identity_valid(record, case_id, active_run_id):
                raise BatchRunError(
                    f"Cannot resume: case record identity or latest attempt mismatch for {case_id!r}"
                )
        return metadata, checkpoint

    @staticmethod
    def _case_record_identity_valid(record: Any, case_id: str, active_run_id: str) -> bool:
        """Bind a checkpoint record and its latest attempt to the active run/case."""
        if (not isinstance(record, dict) or record.get("case_id") != case_id
                or record.get("run_id") != active_run_id):
            return False
        attempts = record.get("attempts")
        if not isinstance(attempts, list):
            return False
        if not attempts:
            return record.get("attempt_id") is None
        latest = attempts[-1]
        if (not isinstance(latest, dict) or not latest.get("attempt_id")
                or record.get("attempt_id") != latest.get("attempt_id")
                or latest.get("case_id") != case_id or latest.get("run_id") != active_run_id):
            return False
        return True

    def _spool_rows(self, case_records: dict[str, dict[str, Any]],
                    fingerprint: dict[str, Any], *, active_run_id: str,
                    canonical_case_ids: list[str]) -> dict[str, dict[str, str]]:
        if set(case_records) != set(canonical_case_ids):
            raise BatchRunError("Checkpoint case keys differ from canonical case IDs")
        for case_id in canonical_case_ids:
            if not self._case_record_identity_valid(case_records.get(case_id), case_id, active_run_id):
                raise BatchRunError(f"Checkpoint case identity does not match active run for {case_id!r}")
        if not self.spool_path.is_file():
            rows = []
        else:
            _header, rows = _read_rows(self.spool_path)
        by_id: dict[str, dict[str, str]] = {}
        for row in rows:
            case_id = row.get("case_id", "")
            if case_id in by_id:
                raise BatchRunError(f"Checkpoint row spool contains duplicate case_id {case_id!r}")
            by_id[case_id] = row
        unexpected = sorted(set(by_id) - set(case_records))
        if unexpected:
            raise BatchRunError(f"Checkpoint row spool contains unexpected case IDs: {unexpected[:10]}")
        for case_id, record in case_records.items():
            if not record.get("publishable"):
                continue
            row = by_id.get(case_id)
            valid = (row is not None and _row_checksum(row) == record.get("output_row_checksum")
                     and _trace_is_valid(
                         record.get("trace_location"), case_id=case_id,
                         expected_status=record.get("execution_status"),
                         expected_dir=self._run_trace_dir(active_run_id),
                         run_id=active_run_id,
                         attempt_id=record.get("attempt_id", ""),
                         expected_checksum=record.get("trace_sha256"))
                     and record.get("input_fingerprint") == fingerprint["input_fingerprint"])
            if not valid:
                record["publishable"] = False
                record["execution_status"] = "failed"
                record["error_information"] = "Completed checkpoint row, trace, or fingerprint verification failed; explicit retry required"
                record["output_row_checksum"] = None
        # Rows without a matching completed checkpoint are crash leftovers; discard
        # them when the spool is next atomically rewritten.
        return {case_id: row for case_id, row in by_id.items()
                if case_id in case_records and case_records[case_id].get("publishable")
                and _row_checksum(row) == case_records[case_id].get("output_row_checksum")}

    def _attempt_trace(self, case_id: str, model: str, error: str, usage: dict | None,
                       run_id: str, attempt_id: str) -> tuple[Path, str]:
        recorder = TraceRecorder(case_id, model)
        recorder.finish(status="failed", validation_status="not_run", error=error, usage=usage)
        trace_dir = self._run_trace_dir(run_id)
        path = recorder.save(trace_dir)
        checksum = _finalize_trace(path, run_id=run_id, case_id=case_id,
                                   attempt_id=attempt_id, execution_status="failed",
                                   agent_status="failed")
        return path, checksum

    def _decision_errors(self, decision: CampaignDecision, result: Any, context: Any, case_id: str) -> tuple[list[str], bool]:
        errors = list(self.validator(decision, context))
        if decision.case_id != case_id:
            errors.append(f"decision case_id {decision.case_id!r} does not match {case_id!r}")
        status = getattr(result, "status", "failed")
        if status in {"validated", "abstained"}:
            errors.extend(getattr(result, "validation_errors", ()))
            if getattr(result, "validation_status", None) != "passed":
                errors.append(f"agent validation status is not passed: {getattr(result, 'validation_status', None)!r}")
            if status == "abstained" and decision.allocations:
                errors.append("abstained result contains positive or otherwise explicit allocations")
            return list(dict.fromkeys(errors)), not errors

        if status != "blocked":
            return list(dict.fromkeys(errors)), False
        # A blocked no-allocation response may be exported only as a complete,
        # contract-valid blocked row. The sole permitted validator errors are
        # explicit unsupported hard constraints already detected pre-generation.
        no_allocation = (not decision.allocations and not decision.decision_metrics
                         and not decision.creative_recommendations and not decision.comparisons)
        unsupported = [item for item in parse_hard_constraints(context.request)
                       if isinstance(item, UnsupportedHardConstraint)]
        expected = [error for error in errors
                    if error.startswith(f"{case_id} cannot validate explicit question constraint safely:")]
        unexpected = [error for error in errors if error not in expected]
        expected_result_errors = list(getattr(result, "validation_errors", ()))
        blocked_safe = (no_allocation and getattr(result, "validation_status", None) == "blocked" and
                        ((not unsupported and not errors and not expected_result_errors)
                         or (bool(unsupported) and bool(expected) and not unexpected
                             and set(expected_result_errors).issubset(set(expected)))))
        return list(dict.fromkeys(errors + expected_result_errors)), blocked_safe

    def _execute_case(self, store: Any, case_id: str, run_id: str, attempt_id: str,
                      fingerprint: dict[str, Any]) -> dict[str, Any]:
        model = public_configuration(self.config).get("model", "unavailable")
        provider = None
        trace_dir = self._run_trace_dir(run_id)
        try:
            # A fresh provider gives this trace a per-case usage snapshot.
            provider = self.provider_factory(self.config)
            agent = self.agent_factory(store, provider, trace_dir=trace_dir)
            result = agent.run(case_id)
            result_status = getattr(result, "status", "failed")
            trace_path = getattr(result, "trace_path", None)
            usage = getattr(result, "usage", None)
            if (not _agent_trace_is_valid(trace_path, case_id, result_status)
                    or not _trace_is_in_directory(trace_path, trace_dir)):
                error = f"Agent returned no valid trace for {case_id}"
                trace_path, trace_checksum = self._attempt_trace(case_id, model, error, usage,
                                                                 run_id, attempt_id)
                return {"execution_status": "failed", "validation_status": "not_run",
                        "trace_location": str(trace_path), "usage_metrics": usage,
                        "trace_sha256": trace_checksum, "attempt_id": attempt_id,
                        "error_information": error, "decision": None, "publishable": False}
            decision = getattr(result, "decision", None)
            if result_status == "failed" or decision is None:
                error = getattr(result, "error", None) or "Agent produced no decision"
                trace_checksum = _finalize_trace(Path(trace_path), run_id=run_id, case_id=case_id,
                                                 attempt_id=attempt_id, execution_status="failed",
                                                 agent_status=result_status)
                return {"execution_status": "failed", "validation_status": getattr(result, "validation_status", "not_run"),
                        "trace_location": str(trace_path), "usage_metrics": usage,
                        "trace_sha256": trace_checksum, "attempt_id": attempt_id,
                        "error_information": error,
                        "decision": None, "publishable": False}
            context = self.context_builder(store, case_id)
            errors, safe = self._decision_errors(decision, result, context, case_id)
            try:
                row = decision_to_output_row(decision)
                # Apply the published Pydantic and array contract before spooling.
                roundtrip = _decision_from_row(row)
                if roundtrip.case_id != case_id:
                    raise ValueError("serialized decision case_id mismatch")
            except Exception as exc:
                errors.append(f"output serialization failed: {type(exc).__name__}: {exc}")
                row = None
                safe = False
            if row is not None and safe:
                request = store.request(case_id)
                allocated = sum((item.allocation_usd for item in decision.allocations), start=Decimal(0))
                if decision.unallocated_budget_usd + allocated != request.budget_usd:
                    errors.append("budget conservation differs from the canonical request budget")
                    safe = False
            status = result_status if safe else ("blocked" if result_status == "blocked" else "failed")
            validation_status = getattr(result, "validation_status", "not_run")
            trace_checksum = _finalize_trace(
                Path(trace_path), run_id=run_id, case_id=case_id, attempt_id=attempt_id,
                execution_status=status, agent_status=result_status)
            return {"execution_status": status,
                    "validation_status": validation_status if safe else ("blocked" if status == "blocked" else "failed"),
                    "trace_location": str(trace_path), "usage_metrics": usage,
                    "trace_sha256": trace_checksum, "attempt_id": attempt_id,
                    "error_information": "; ".join(errors) or getattr(result, "error", None),
                    "decision": decision if safe else None, "row": row if safe else None,
                    "publishable": bool(safe and row is not None)}
        except Exception as exc:
            usage_obj = getattr(provider, "usage", None)
            usage = usage_obj.as_dict() if usage_obj is not None and hasattr(usage_obj, "as_dict") else None
            error = f"{type(exc).__name__}: {exc}"
            trace_path, trace_checksum = self._attempt_trace(case_id, model, error, usage,
                                                             run_id, attempt_id)
            return {"execution_status": "failed", "validation_status": "not_run",
                    "trace_location": str(trace_path), "usage_metrics": usage,
                    "trace_sha256": trace_checksum, "attempt_id": attempt_id,
                    "error_information": error, "decision": None, "publishable": False}

    def _completed(self, record: dict, row: dict[str, str] | None, fingerprint: dict[str, Any],
                   *, case_id: str, active_run_id: str) -> bool:
        return (record.get("publishable") is True
                and self._case_record_identity_valid(record, case_id, active_run_id)
                and record.get("input_fingerprint") == fingerprint["input_fingerprint"]
                and record.get("execution_status") in {"validated", "abstained", "blocked"}
                and row is not None
                and _row_checksum(row) == record.get("output_row_checksum")
                and _trace_is_valid(
                    record.get("trace_location"), case_id=case_id,
                    expected_status=record.get("execution_status"),
                    expected_dir=self._run_trace_dir(active_run_id),
                    run_id=active_run_id, attempt_id=record.get("attempt_id", ""),
                    expected_checksum=record.get("trace_sha256")))

    def _validate_final_csv(self, path: Path, case_ids: list[str], records: dict[str, dict[str, Any]],
                            store: Any, input_fingerprint: str, active_run_id: str) -> list[str]:
        errors: list[str] = []
        try:
            _header, rows = _read_rows(path)
        except BatchRunError as exc:
            return [str(exc)]
        actual_ids = [row.get("case_id", "") for row in rows]
        duplicates = sorted({case_id for case_id in actual_ids if actual_ids.count(case_id) > 1})
        if duplicates:
            errors.append(f"duplicate output case IDs: {duplicates[:10]}")
        if actual_ids != case_ids:
            errors.append("output case IDs are missing, unexpected, or out of canonical order")
        if len(rows) != self.expected_count:
            errors.append(f"expected {self.expected_count} output rows; found {len(rows)}")
        for index, row in enumerate(rows, start=2):
            case_id = row.get("case_id", "")
            try:
                decision = _decision_from_row(row)
            except Exception as exc:
                errors.append(f"CSV line {index}: invalid decision/JSON: {type(exc).__name__}: {exc}")
                continue
            record = records.get(case_id)
            if record is None or not record.get("publishable"):
                errors.append(f"CSV line {index}: no publishable execution record for {case_id}")
                continue
            if not self._case_record_identity_valid(record, case_id, active_run_id):
                errors.append(f"CSV line {index}: checkpoint identity or latest attempt mismatch for {case_id}")
            if record.get("input_fingerprint") != input_fingerprint:
                errors.append(f"CSV line {index}: run fingerprint mismatch for {case_id}")
            if _row_checksum(row) != record.get("output_row_checksum"):
                errors.append(f"CSV line {index}: row checksum mismatch for {case_id}")
            if not _trace_is_valid(
                    record.get("trace_location"), case_id=case_id,
                    expected_status=record.get("execution_status"),
                    expected_dir=self._run_trace_dir(active_run_id),
                    run_id=active_run_id, attempt_id=record.get("attempt_id", ""),
                    expected_checksum=record.get("trace_sha256")):
                errors.append(f"CSV line {index}: missing or invalid trace for {case_id}")
            try:
                context = self.context_builder(store, case_id)
                validation_errors = list(self.validator(decision, context))
                status = record.get("execution_status")
                if status == "blocked":
                    unsupported = [item for item in parse_hard_constraints(context.request)
                                   if isinstance(item, UnsupportedHardConstraint)]
                    expected = [error for error in validation_errors
                                if error.startswith(f"{case_id} cannot validate explicit question constraint safely:")]
                    if (decision.allocations or decision.decision_metrics or decision.creative_recommendations
                            or decision.comparisons or decision.unallocated_budget_usd != store.request(case_id).budget_usd
                            or (unsupported and (not expected or len(expected) != len(validation_errors)))
                            or (not unsupported and validation_errors)):
                        errors.append(f"CSV line {index}: blocked case {case_id} is not a safe complete no-allocation row")
                    if record.get("validation_status") != "blocked":
                        errors.append(f"CSV line {index}: blocked case {case_id} lost its blocked validation status")
                elif validation_errors:
                    errors.append(f"CSV line {index}: independent validator rejected {case_id}: {validation_errors}")
                request = store.request(case_id)
                allocation_total = sum((item.allocation_usd for item in decision.allocations), start=Decimal(0))
                if allocation_total + decision.unallocated_budget_usd != request.budget_usd:
                    errors.append(f"CSV line {index}: budget conservation failed for {case_id}")
            except Exception as exc:
                errors.append(f"CSV line {index}: validation failed for {case_id}: {type(exc).__name__}: {exc}")
        return errors

    def _publish(self, requests: list[dict[str, str]], checkpoint: dict, row_map: dict[str, dict[str, str]],
                 store: Any) -> Path:
        case_ids = [row["case_id"].strip() for row in requests]
        missing = [case_id for case_id in case_ids if case_id not in row_map]
        if missing:
            raise BatchRunError(f"Cannot publish incomplete run; {len(missing)} cases lack publishable rows: {missing[:10]}")
        ordered_rows = [row_map[case_id] for case_id in case_ids]
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        candidate = self.output_csv.with_name(f"{self.output_csv.name}.candidate-{checkpoint['run_id']}.csv")
        _write_rows_atomic(candidate, ordered_rows)
        validation_errors = self._validate_final_csv(candidate, case_ids, checkpoint["cases"], store,
                                                     checkpoint["fingerprint"], checkpoint["run_id"])
        if validation_errors:
            _atomic_write_json(self.state_dir / "publication_validation_errors.json",
                               {"run_id": checkpoint["run_id"], "candidate": str(candidate),
                                "errors": validation_errors})
            raise OutputValidationError(validation_errors, candidate)
        expected_sha256 = _sha256_file(candidate)
        backup_path = self.state_dir / f"previous-output-{checkpoint['run_id']}.bak"
        previous_exists = self.output_csv.is_file()
        previous_sha256 = _sha256_file(self.output_csv) if previous_exists else None
        backup_sha256 = None
        if previous_exists:
            try:
                if not backup_path.exists():
                    _atomic_write_bytes(backup_path, self.output_csv.read_bytes())
                backup_sha256 = _sha256_file(backup_path)
                if backup_sha256 != previous_sha256:
                    raise BatchRunError(
                        "Previous-output backup checksum does not match the original output"
                    )
            except Exception as exc:
                message = f"previous-output backup verification failed: {type(exc).__name__}: {exc}"
                _atomic_write_json(self.state_dir / "publication_error.json",
                                   {"run_id": checkpoint["run_id"], "candidate": str(candidate),
                                    "error": message})
                raise OutputValidationError([message], candidate) from exc
        intent = {"run_id": checkpoint["run_id"], "expected_final_csv_sha256": expected_sha256,
                  "row_count": len(ordered_rows), "candidate_location": str(candidate),
                  "candidate_validated": True, "state": "prepared",
                  "previous_output_existed": previous_exists,
                  "previous_output_sha256": previous_sha256,
                  "previous_output_backup_sha256": backup_sha256,
                  "previous_output_backup": str(backup_path) if previous_exists else None,
                  "created_at": datetime.now(timezone.utc).isoformat()}
        # The intent is durable before the atomic replacement starts.
        _atomic_write_json(self.state_dir / "publication_intent.json", intent)
        try:
            os.replace(candidate, self.output_csv)
        except OSError as exc:
            _atomic_write_json(self.state_dir / "publication_error.json",
                               {"run_id": checkpoint["run_id"], "candidate": str(candidate),
                                "error": f"{type(exc).__name__}: {exc}"})
            raise OutputValidationError([f"atomic publication failed: {exc}"], candidate) from exc
        actual_sha256 = _sha256_file(self.output_csv)
        if actual_sha256 != expected_sha256:
            try:
                self._restore_previous_output(intent)
            except Exception as restore_exc:
                raise OutputValidationError(
                    [f"published output checksum mismatch and prior output restore failed: {restore_exc}"],
                    candidate) from restore_exc
            raise OutputValidationError(["published output checksum differs from validated candidate"], candidate)
        intent["state"] = "published_verified"
        intent["published_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_write_json(self.state_dir / "publication_intent.json", intent)
        return self.output_csv

    def _restore_previous_output(self, intent: dict[str, Any]) -> None:
        if intent.get("previous_output_existed"):
            backup = Path(intent.get("previous_output_backup") or "")
            expected = intent.get("previous_output_sha256")
            expected_backup = intent.get("previous_output_backup_sha256") or expected
            if (not backup.is_file() or not expected or not expected_backup
                    or _sha256_file(backup) != expected or _sha256_file(backup) != expected_backup):
                raise BatchRunError("Prior output backup is missing or has an invalid checksum")
            _atomic_write_bytes(self.output_csv, backup.read_bytes())
        elif self.output_csv.exists():
            self.output_csv.unlink()

    def _recover_publication(self, metadata: dict[str, Any], checkpoint: dict[str, Any],
                             requests: list[dict[str, str]], store: Any,
                             input_fingerprint: str) -> bool:
        intent_path = self.state_dir / "publication_intent.json"
        if not intent_path.is_file():
            return False
        intent = _read_json(intent_path)
        run_id = checkpoint.get("run_id")
        expected_sha256 = intent.get("expected_final_csv_sha256")
        candidate = Path(intent.get("candidate_location", ""))
        if (intent.get("run_id") != run_id or intent.get("candidate_validated") is not True
                or intent.get("row_count") != len(requests) or not expected_sha256):
            raise BatchRunError("Publication intent does not match the active validated run")
        expected_ids = [row["case_id"].strip() for row in requests]
        if self.output_csv.is_file() and _sha256_file(self.output_csv) == expected_sha256:
            errors = self._validate_final_csv(self.output_csv, expected_ids, checkpoint["cases"],
                                              store, input_fingerprint, run_id)
            if errors:
                # A matching file hash is insufficient if the trace/checkpoint
                # validation now fails. Let normal resume/retry policy handle
                # the damaged rows; never mark this run complete.
                return False
            intent["state"] = "published_verified"
            intent.setdefault("published_at", datetime.now(timezone.utc).isoformat())
            _atomic_write_json(intent_path, intent)
            metadata["status"] = "complete"
            metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
            metadata["output_csv"] = str(self.output_csv)
            metadata["output_sha256"] = expected_sha256
            _atomic_write_json(self.metadata_path, metadata)
            return True

        # The intent was persisted but replacement had not completed if the
        # validated candidate is still present. Normal completion can retry it.
        candidate_is_ready = candidate.is_file() and _sha256_file(candidate) == expected_sha256
        if candidate_is_ready:
            return False

        # Candidate disappeared without a matching published output. Restore
        # the prior artifact before attempting a fresh, validated publication.
        if intent.get("previous_output_existed"):
            self._restore_previous_output(intent)
        elif self.output_csv.exists():
            raise BatchRunError("Interrupted publication checksum mismatch; refusing to claim completion")
        return False

    def execute(self, *, resume: bool = False, retry_failed: bool = False) -> dict[str, Any]:
        if retry_failed and not resume:
            raise BatchRunError("--retry-failed requires --resume")
        with self._execution_locks():
            return self._execute_locked(resume=resume, retry_failed=retry_failed)

    def _execute_locked(self, *, resume: bool, retry_failed: bool) -> dict[str, Any]:
        requests = load_canonical_requests(self.requests_csv, expected_count=self.expected_count)
        verify_output_contract_header(self.contract_csv)
        fingerprint = self._fingerprint()
        if resume:
            metadata, checkpoint = self._load_resume_state(fingerprint, requests)
            active_run_id = metadata["run_id"]
            canonical_ids = [row["case_id"].strip() for row in requests]
            row_map = self._spool_rows(checkpoint["cases"], fingerprint,
                                       active_run_id=active_run_id, canonical_case_ids=canonical_ids)
            _atomic_write_json(self.checkpoint_path, checkpoint)
        else:
            if self.metadata_path.exists() or self.checkpoint_path.exists():
                raise BatchRunError("State directory already has a run; use --resume or select a fresh --state-dir")
            metadata, checkpoint = self._new_state(fingerprint, requests)
            row_map = {}

        store = self.store_factory(self.dataset_dir)
        try:
            expected_ids = [row["case_id"].strip() for row in requests]
            if tuple(store.case_ids) != tuple(expected_ids):
                raise BatchRunError("EvidenceStore case IDs/order differ from canonical marketing_requests.csv")
            if self._recover_publication(metadata, checkpoint, requests, store,
                                         fingerprint["input_fingerprint"]):
                return {"run_id": checkpoint["run_id"], "status": "complete",
                        "processed_case_count": sum(bool(r.get("attempts")) for r in checkpoint["cases"].values()),
                        "publishable_row_count": len(row_map), "output_csv": str(self.output_csv),
                        "output_sha256": metadata["output_sha256"], "recovered_publication": True}
            if (resume and metadata.get("status") == "complete" and self.output_csv.is_file()
                    and metadata.get("output_sha256") == _sha256_file(self.output_csv)):
                validation_errors = self._validate_final_csv(
                    self.output_csv, expected_ids, checkpoint["cases"], store,
                    fingerprint["input_fingerprint"], checkpoint["run_id"])
                if not validation_errors:
                    return {"run_id": checkpoint["run_id"], "status": "complete",
                            "processed_case_count": sum(bool(r.get("attempts")) for r in checkpoint["cases"].values()),
                            "publishable_row_count": len(row_map), "output_csv": str(self.output_csv),
                            "output_sha256": metadata["output_sha256"], "resumed_without_reprocessing": True}
            # Remove uncheckpointed spool rows left by a crash between row and checkpoint writes.
            if resume or self.spool_path.exists():
                _write_rows_atomic(self.spool_path,
                                   [row_map[case_id] for case_id in expected_ids if case_id in row_map])
            for request_row in requests:
                case_id = request_row["case_id"].strip()
                record = checkpoint["cases"][case_id]
                stored_row = row_map.get(case_id)
                if self._completed(record, stored_row, fingerprint,
                                   case_id=case_id, active_run_id=checkpoint["run_id"]):
                    continue
                previous_status = record.get("execution_status")
                if previous_status not in {"pending", "running"} and not retry_failed:
                    continue
                if previous_status == "running" and not retry_failed:
                    continue
                attempt_number = len(record.get("attempts", [])) + 1
                attempt_id = uuid.uuid4().hex
                attempt = {"attempt": attempt_number, "attempt_id": attempt_id,
                           "started_at": datetime.now(timezone.utc).isoformat(),
                           "execution_status": "running", "validation_status": "not_run",
                           "trace_location": None, "trace_sha256": None, "usage_metrics": None,
                           "output_row_checksum": None, "error_information": None,
                           "run_id": checkpoint["run_id"], "case_id": case_id,
                           "model_name": metadata["model_name"], "git_commit": fingerprint["git_revision"],
                           "input_fingerprint": fingerprint["input_fingerprint"],
                           "configuration": fingerprint["configuration"]}
                record.setdefault("attempts", []).append(attempt)
                record.update({key: value for key, value in attempt.items() if key != "attempt"})
                _atomic_write_json(self.checkpoint_path, checkpoint)
                outcome = self._execute_case(store, case_id, checkpoint["run_id"], attempt_id, fingerprint)
                row = outcome.pop("row", None)
                decision = outcome.pop("decision", None)
                record.update(outcome)
                record["git_commit"] = fingerprint["git_revision"]
                record["input_fingerprint"] = fingerprint["input_fingerprint"]
                record["configuration"] = fingerprint["configuration"]
                record["model_name"] = metadata["model_name"]
                record["run_id"] = checkpoint["run_id"]
                if row is not None and record.get("publishable"):
                    row_map[case_id] = row
                    record["output_row_checksum"] = _row_checksum(row)
                    _write_rows_atomic(self.spool_path,
                                       [row_map[key] for key in expected_ids if key in row_map])
                else:
                    row_map.pop(case_id, None)
                    record["output_row_checksum"] = None
                attempt.update({key: record.get(key) for key in (
                    "execution_status", "validation_status", "trace_location", "trace_sha256", "usage_metrics",
                    "output_row_checksum", "error_information")})
                attempt["finished_at"] = datetime.now(timezone.utc).isoformat()
                _atomic_write_json(self.checkpoint_path, checkpoint)

            missing = [case_id for case_id in expected_ids if case_id not in row_map]
            if missing:
                metadata["status"] = "incomplete"
                metadata["incomplete_case_ids"] = missing
                _atomic_write_json(self.metadata_path, metadata)
                return {"run_id": checkpoint["run_id"], "status": "incomplete",
                        "processed_case_count": sum(bool(r.get("attempts")) for r in checkpoint["cases"].values()),
                        "publishable_row_count": len(row_map), "incomplete_case_ids": missing}
            output_path = self._publish(requests, checkpoint, row_map, store)
            metadata["status"] = "complete"
            metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
            metadata["output_csv"] = str(output_path)
            metadata["output_sha256"] = _sha256_file(output_path)
            _atomic_write_json(self.metadata_path, metadata)
            return {"run_id": checkpoint["run_id"], "status": "complete",
                    "processed_case_count": sum(bool(r.get("attempts")) for r in checkpoint["cases"].values()),
                    "publishable_row_count": len(row_map), "output_csv": str(output_path),
                    "output_sha256": metadata["output_sha256"]}
        finally:
            close = getattr(store, "close", None)
            if callable(close):
                close()

    def validate_output(self) -> dict[str, Any]:
        requests = load_canonical_requests(self.requests_csv, expected_count=self.expected_count)
        verify_output_contract_header(self.contract_csv)
        fingerprint = self._fingerprint()
        metadata = _read_json(self.metadata_path)
        checkpoint = _read_json(self.checkpoint_path)
        if metadata.get("fingerprint") != fingerprint:
            raise FingerprintMismatchError("Cannot validate against run: fingerprint differs from current inputs/configuration")
        if metadata.get("run_id") != checkpoint.get("run_id"):
            raise BatchRunError("Cannot validate output: run metadata and checkpoint IDs do not match")
        if metadata.get("status") != "complete":
            raise BatchRunError("Cannot validate output: run metadata is not complete")
        store = self.store_factory(self.dataset_dir)
        try:
            errors = self._validate_final_csv(self.output_csv,
                                               [row["case_id"].strip() for row in requests],
                                               checkpoint.get("cases", {}), store,
                                               fingerprint["input_fingerprint"], metadata["run_id"])
        finally:
            close = getattr(store, "close", None)
            if callable(close):
                close()
        if errors:
            raise OutputValidationError(errors)
        return {"status": "valid", "row_count": self.expected_count,
                "output_sha256": _sha256_file(self.output_csv)}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sequential resumable runner for canonical scored requests")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="validate canonical inputs and contract header only")
    mode.add_argument("--run", action="store_true", help="start a new run; state directory must be unused")
    mode.add_argument("--resume", action="store_true", help="resume the existing compatible run")
    mode.add_argument("--validate-output", action="store_true", help="independently validate published output.csv")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET, help="canonical dataset directory")
    parser.add_argument("--requests-csv", type=Path, help="defaults to dataset-dir/marketing_requests.csv")
    parser.add_argument("--contract-csv", type=Path, help="defaults to dataset-dir/output.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="final output CSV path")
    parser.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACE_DIR, help="per-attempt trace directory")
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR, help="run metadata, checkpoint, and row spool")
    parser.add_argument("--retry-failed", action="store_true", help="on resume, retry failed or unpublishable cases explicitly")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.retry_failed and not args.resume:
            raise BatchRunError("--retry-failed requires --resume")
        runner = BatchRunner(dataset_dir=args.dataset_dir, requests_csv=args.requests_csv,
                             contract_csv=args.contract_csv, output_csv=args.output,
                             trace_dir=args.trace_dir, state_dir=args.state_dir)
        if args.preflight:
            preflight = runner.preflight()
            ids = preflight.pop("case_ids")
            preflight["first_case_ids"] = ids[:5]
            preflight["last_case_ids"] = ids[-5:]
            preflight["canonical_order_sha256"] = _sha256_bytes(_canonical_json(ids))
            result = preflight
        elif args.run:
            result = runner.execute()
        elif args.resume:
            result = runner.execute(resume=True, retry_failed=args.retry_failed)
        else:
            result = runner.validate_output()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("status", "preflight") in {"complete", "valid", "preflight"} else 2
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"},
                         ensure_ascii=False, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
