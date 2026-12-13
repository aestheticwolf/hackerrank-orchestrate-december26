"""JSON trace capture for one campaign-agent execution."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import re
import time
from typing import Any

from pydantic import BaseModel


def json_safe(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", by_alias=True)
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "model_dump"):
        return json_safe(value.model_dump(mode="json"))
    if hasattr(value, "__dict__"):
        return json_safe(vars(value))
    return repr(value)


def result_reference_ids(value: Any) -> list[str]:
    refs: set[str] = set()
    def visit(item: Any) -> None:
        if isinstance(item, BaseModel):
            item = item.model_dump(mode="python", by_alias=True)
        elif is_dataclass(item):
            item = asdict(item)
        if isinstance(item, dict):
            for key, nested in item.items():
                if key in {"record_id", "report_id", "limit_id", "segment_report_id", "comparison_id", "arm_id"} and nested:
                    refs.add(str(nested))
                visit(nested)
        elif isinstance(item, (list, tuple)):
            for nested in item:
                visit(nested)
    visit(value)
    return sorted(refs)


class TraceRecorder:
    def __init__(self, case_id: str, model: str):
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.started_ns = time.perf_counter_ns()
        self.case_id = case_id
        self.model = model
        self.tool_activity: list[dict[str, Any]] = []
        self.model_requests: list[dict[str, Any]] = []
        self.validation_status = "not_run"
        self.validation_errors: list[str] = []
        self.error: str | None = None
        self.status = "running"
        self.usage: dict[str, Any] | None = None
        self.evidence_refs: list[str] = []
        self.proposal_recovery: dict[str, Any] | None = None

    def record_proposal_recovery(self, *, errors, strategy: str, outcome: str) -> None:
        """Record rejected model-proposal issues separately from final validation."""
        self.proposal_recovery = {
            "strategy": strategy,
            "outcome": outcome,
            "proposal_validation_errors": list(errors),
        }

    def record_tool(self, name: str, arguments: dict[str, Any], result: Any) -> None:
        self.tool_activity.append({
            "tool": name, "arguments": json_safe(arguments), "status": "success",
            "result": json_safe(result), "evidence_refs": result_reference_ids(result),
        })

    def record_tool_error(self, name: str, arguments: dict[str, Any], error: Exception) -> None:
        self.tool_activity.append({"tool": name, "arguments": json_safe(arguments),
                                   "status": "failed", "error": f"{type(error).__name__}: {error}"})

    def begin_model_request(self, messages: list[dict[str, Any]], schema: dict[str, Any]) -> dict[str, Any]:
        request = {"messages": json_safe(messages), "response_schema": json_safe(schema),
                   "provider_attempts": [], "structured_result": None, "error": None}
        self.model_requests.append(request)
        return request

    def finish(self, *, status: str, validation_status: str, errors=(), error: str | None = None,
               usage: dict[str, Any] | None = None, evidence_refs=()) -> None:
        self.status = status
        self.validation_status = validation_status
        self.validation_errors = list(errors)
        self.error = error
        self.usage = json_safe(usage) if usage is not None else None
        self.evidence_refs = sorted(set(evidence_refs))

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_version": 1, "case_id": self.case_id, "model": self.model,
            "started_at": self.started_at, "finished_at": datetime.now(timezone.utc).isoformat(),
            "duration_ns": time.perf_counter_ns() - self.started_ns,
            "status": self.status, "tool_activity": self.tool_activity,
            "model_requests": self.model_requests, "usage": self.usage,
            "evidence_refs": self.evidence_refs, "validation_status": self.validation_status,
            "validation_errors": self.validation_errors,
            "proposal_recovery": json_safe(self.proposal_recovery), "error": self.error,
        }

    def save(self, directory: Path | str) -> Path:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        safe_case = re.sub(r"[^A-Za-z0-9_-]", "_", self.case_id)
        target = root / f"{safe_case}_{stamp}.json"
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return target


class RecordingClient:
    """Transparent Ollama client wrapper that records every real chat attempt."""
    def __init__(self, client: Any):
        self.client = client
        self.recorder: TraceRecorder | None = None
        self.current_request: dict[str, Any] | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.client, name)

    def chat(self, **kwargs: Any) -> Any:
        started = time.perf_counter_ns()
        operation = self.current_request
        attempt_number = len(operation["provider_attempts"]) + 1 if operation is not None else 1
        attempt: dict[str, Any] = {"attempt": attempt_number, "retry": attempt_number > 1,
                                   "request": json_safe(kwargs), "response": None, "error": None}
        if operation is not None:
            operation["provider_attempts"].append(attempt)
        try:
            response = self.client.chat(**kwargs)
        except Exception as exc:
            attempt["error"] = f"{type(exc).__name__}: {exc}"
            raise
        else:
            traced_response = json_safe(response)
            if isinstance(traced_response, dict) and isinstance(traced_response.get("message"), dict):
                # Thinking is neither structured output nor useful trace evidence;
                # omit it to avoid storing potentially very large private reasoning text.
                traced_response["message"].pop("thinking", None)
            attempt["response"] = traced_response
            return response
        finally:
            attempt["request_duration_ns"] = time.perf_counter_ns() - started
