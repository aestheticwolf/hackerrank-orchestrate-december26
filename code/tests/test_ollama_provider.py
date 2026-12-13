from __future__ import annotations

import json
import sys
from datetime import date, datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from pathlib import Path

import ollama
import httpx
import pytest
from pydantic import BaseModel, ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from provider.ollama_provider import (
    BriefLookupArgs, InvalidResponseError, ModelUnavailableError, OllamaConfig,
    OllamaProvider, ProviderError, RegisteredTool, ServerUnavailableError,
    ToolExecutionError, ToolRegistry, UnknownToolError, make_mock_brief_tool,
    RegisteredTool, ToolResultSerializationError,
)


class Answer(BaseModel):
    answer: str
    confidence: float


class FakeClient:
    def __init__(self, responses=None, models=None, errors=None):
        self.responses = list(responses or [])
        self.models = models if models is not None else ["qwen3.5:4b"]
        self.errors = list(errors or [])
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if self.errors:
            error = self.errors.pop(0)
            raise error
        if not self.responses:
            raise AssertionError("No fake response queued")
        return self.responses.pop(0)

    def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model=name) for name in self.models])


def response(content="done", *, tool_calls=None, prompt=8, completion=3, model="qwen3.5:4b"):
    return SimpleNamespace(model=model, prompt_eval_count=prompt, eval_count=completion,
                           total_duration=100, eval_duration=60, load_duration=10,
                           done_reason="stop",
                           message=SimpleNamespace(role="assistant", content=content,
                                                   thinking="thinking is not JSON",
                                                   tool_calls=tool_calls or []))


def tool_call(name="get_campaign_brief", arguments=None):
    return {"function": {"name": name, "arguments": arguments or {"campaign_id": "campaign_demo"}}}


def test_configuration_defaults_and_environment(monkeypatch):
    for key in ["OLLAMA_BASE_URL", "OLLAMA_MODEL", "OLLAMA_TIMEOUT_SECONDS", "OLLAMA_MAX_RETRIES",
                "OLLAMA_RETRY_DELAY_SECONDS", "OLLAMA_TEMPERATURE", "OLLAMA_NUM_CTX", "OLLAMA_NUM_PREDICT",
                "OLLAMA_THINK", "OLLAMA_MAX_TOOL_ROUNDS"]:
        monkeypatch.delenv(key, raising=False)
    cfg = OllamaConfig.from_env(env_file=None)
    assert cfg.model == "qwen3.5:4b"
    assert cfg.base_url == "http://localhost:11434"
    assert cfg.think is False and cfg.num_predict == 2048
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:8b")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
    monkeypatch.setenv("OLLAMA_THINK", " YES ")
    monkeypatch.setenv("OLLAMA_NUM_PREDICT", "3072")
    assert OllamaConfig.from_env(env_file=None).model == "qwen3:8b"
    assert OllamaConfig.from_env(env_file=None).num_ctx == 4096
    assert OllamaConfig.from_env(env_file=None).think is True
    assert OllamaConfig.from_env(env_file=None).num_predict == 3072


@pytest.mark.parametrize("value", ["true", "1", "yes", "on"])
def test_think_boolean_environment_values_are_parsed_safely(monkeypatch, value):
    monkeypatch.setenv("OLLAMA_THINK", value)
    assert OllamaConfig.from_env(env_file=None).think is True


@pytest.mark.parametrize("value", ["false", "0", "no", "off"])
def test_false_think_boolean_environment_values_are_parsed_safely(monkeypatch, value):
    monkeypatch.setenv("OLLAMA_THINK", value)
    assert OllamaConfig.from_env(env_file=None).think is False


def test_invalid_think_environment_value_is_rejected(monkeypatch):
    monkeypatch.setenv("OLLAMA_THINK", "sometimes")
    with pytest.raises(ValueError, match="OLLAMA_THINK"):
        OllamaConfig.from_env(env_file=None)


@pytest.mark.parametrize("key,value", [("OLLAMA_BASE_URL", "ftp://bad"), ("OLLAMA_MODEL", " "),
                                        ("OLLAMA_TIMEOUT_SECONDS", "0"), ("OLLAMA_MAX_RETRIES", "-1"),
                                        ("OLLAMA_TEMPERATURE", "3")])
def test_invalid_configuration_is_rejected(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        OllamaConfig.from_env(env_file=None)


@pytest.mark.parametrize("kwargs", [
    {"base_url": "ftp://localhost"}, {"base_url": "http://"}, {"base_url": "http://localhost:99999"}, {"model": " "},
    {"timeout_seconds": 0}, {"timeout_seconds": float("nan")}, {"max_retries": -1},
    {"retry_delay_seconds": -0.1}, {"retry_delay_seconds": float("inf")},
    {"temperature": 2.1}, {"temperature": float("nan")}, {"num_ctx": 0},
    {"num_predict": -1}, {"max_tool_rounds": 0},
    {"think": "false"},
])
def test_invalid_direct_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        OllamaConfig(**kwargs)


def test_normal_chat_and_usage_tracking():
    client = FakeClient([response("hello")])
    provider = OllamaProvider(OllamaConfig(max_retries=0), client)
    result = provider.chat([{"role": "user", "content": "hi"}])
    assert result.message.content == "hello"
    usage = provider.usage.as_dict()
    assert usage["request_count"] == 1
    assert usage["prompt_tokens"] == 8 and usage["completion_tokens"] == 3
    assert usage["total_tokens"] == 11 and usage["cost_usd"] is None
    assert usage["total_duration_ns"] == 100 and usage["generation_duration_ns"] == 60
    assert usage["load_duration_ns"] == 10 and usage["request_duration_ns"] is not None
    assert client.calls[0]["think"] is False
    assert client.calls[0]["options"]["num_predict"] == 2048


def test_explicit_thinking_configuration_is_passed_to_ollama():
    client = FakeClient([response("hello")])
    OllamaProvider(OllamaConfig(max_retries=0, think=True, num_predict=512), client).chat(
        [{"role": "user", "content": "hi"}])
    assert client.calls[0]["think"] is True
    assert client.calls[0]["options"]["num_predict"] == 512


def test_structured_output_validates_pydantic_model():
    client = FakeClient([response(json.dumps({"answer": "yes", "confidence": 0.9}))])
    value = OllamaProvider(OllamaConfig(max_retries=0), client).structured(
        [{"role": "user", "content": "answer"}], Answer)
    assert value == Answer(answer="yes", confidence=0.9)
    assert "properties" in client.calls[0]["format"]


@pytest.mark.parametrize("content", ["not json", '{"answer":"missing confidence"}'])
def test_invalid_structured_output_is_rejected(content):
    provider = OllamaProvider(OllamaConfig(max_retries=0), FakeClient([response(content)]))
    with pytest.raises(InvalidResponseError):
        provider.structured([{"role": "user", "content": "x"}], Answer)


@pytest.mark.parametrize("content,done_reason", [("", "stop"), ("  \n", "stop"),
                                                   ('{"answer":"yes","confidence":0.9}', "length")])
def test_empty_or_truncated_structured_content_is_rejected_with_diagnostics(content, done_reason):
    item = response(content, completion=256)
    item.done_reason = done_reason
    item.message.thinking = '{"answer":"yes","confidence":0.99}'
    provider = OllamaProvider(OllamaConfig(max_retries=0), FakeClient([item]))
    with pytest.raises(InvalidResponseError) as error:
        provider.structured([{"role": "user", "content": "x"}], Answer)
    assert error.value.diagnostics == {
        "done_reason": done_reason,
        "generated_token_count": 256,
        "content_length": len(content),
    }
    assert "done_reason=" in str(error.value) and "content_length=" in str(error.value)


def test_valid_structured_json_uses_content_not_thinking():
    item = response('{"answer":"from content","confidence":0.8}')
    item.message.thinking = '{"answer":"from thinking","confidence":1.0}'
    provider = OllamaProvider(OllamaConfig(max_retries=0), FakeClient([item]))
    parsed = provider.structured([{"role": "user", "content": "x"}], Answer)
    assert parsed == Answer(answer="from content", confidence=0.8)


def test_health_check_success_and_missing_model():
    provider = OllamaProvider(OllamaConfig(max_retries=0), FakeClient([response("ollama-ready")]))
    result = provider.health_check()
    assert result["server"] == result["chat"] == "ok"
    with pytest.raises(ModelUnavailableError, match="ollama pull"):
        OllamaProvider(OllamaConfig(model="missing"), FakeClient(models=[])).health_check()


def test_health_check_server_error_is_actionable():
    client = FakeClient()
    client.list = lambda: (_ for _ in ()).throw(ConnectionError("offline"))
    with pytest.raises(ServerUnavailableError, match="localhost:11434"):
        OllamaProvider(OllamaConfig(), client).health_check()


def test_request_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr("provider.ollama_provider.time.sleep", lambda _: None)
    ticks = iter(range(0, 1000, 10))
    monkeypatch.setattr("provider.ollama_provider.time.perf_counter_ns", lambda: next(ticks))
    client = FakeClient([response("ok")], errors=[ollama.RequestError("temporary")])
    provider = OllamaProvider(OllamaConfig(max_retries=1), client)
    assert provider.chat([{"role": "user", "content": "x"}]).message.content == "ok"
    assert len(client.calls) == 2
    usage = provider.usage.as_dict()
    assert usage["request_count"] == 2
    assert usage["successful_request_count"] == 1
    assert usage["failed_request_count"] == 1
    assert usage["retry_count"] == 1
    assert usage["request_duration_ns"] == 20
    assert usage["retry_sleep_duration_ns"] == 10
    assert usage["prompt_tokens"] == 8 and usage["completion_tokens"] == 3


def test_all_attempts_fail_are_counted_without_fabricated_tokens(monkeypatch):
    monkeypatch.setattr("provider.ollama_provider.time.sleep", lambda _: None)
    ticks = iter(range(0, 1000, 10))
    monkeypatch.setattr("provider.ollama_provider.time.perf_counter_ns", lambda: next(ticks))
    client = FakeClient(errors=[ollama.RequestError("one"), ollama.RequestError("two"), ollama.RequestError("three")])
    provider = OllamaProvider(OllamaConfig(max_retries=2), client)
    with pytest.raises(ServerUnavailableError):
        provider.chat([{"role": "user", "content": "x"}])
    usage = provider.usage.as_dict()
    assert usage["request_count"] == 3
    assert usage["successful_request_count"] == 0
    assert usage["failed_request_count"] == 3
    assert usage["retry_count"] == 2
    assert usage["request_duration_ns"] == 30
    assert usage["retry_sleep_duration_ns"] == 20
    assert usage["prompt_tokens"] is None and usage["completion_tokens"] is None
    assert usage["total_tokens"] is None


def test_request_exhaustion_and_missing_model_are_distinct():
    with pytest.raises(ServerUnavailableError, match="start Ollama"):
        OllamaProvider(OllamaConfig(max_retries=0), FakeClient(errors=[ollama.RequestError("offline")])).chat(
            [{"role": "user", "content": "x"}])


def test_timeout_is_retried_and_reported_clearly(monkeypatch):
    monkeypatch.setattr("provider.ollama_provider.time.sleep", lambda _: None)
    client = FakeClient(errors=[httpx.ReadTimeout("slow"), httpx.ReadTimeout("still slow")])
    provider = OllamaProvider(OllamaConfig(max_retries=1), client)
    with pytest.raises(ServerUnavailableError, match="Could not reach Ollama"):
        provider.chat([{"role": "user", "content": "x"}])
    assert len(client.calls) == 2
    assert provider.usage.failed_request_count == 2
    assert provider.usage.request_count == 2


@pytest.mark.parametrize("status", [408, 429, 500, 503])
def test_transient_http_statuses_retry(monkeypatch, status):
    monkeypatch.setattr("provider.ollama_provider.time.sleep", lambda _: None)
    client = FakeClient([response("recovered")], errors=[ollama.ResponseError("temporary", status)])
    provider = OllamaProvider(OllamaConfig(max_retries=1), client)
    assert provider.chat([{"role": "user", "content": "x"}]).message.content == "recovered"
    assert len(client.calls) == 2
    assert provider.usage.retry_count == 1
    assert provider.usage.failed_request_count == 1


@pytest.mark.parametrize("status", [400, 401, 403])
def test_permanent_http_statuses_do_not_retry(status):
    client = FakeClient(errors=[ollama.ResponseError("permanent", status)])
    provider = OllamaProvider(OllamaConfig(max_retries=3), client)
    with pytest.raises(ProviderError, match=f"HTTP {status}"):
        provider.chat([{"role": "user", "content": "x"}])
    assert len(client.calls) == 1
    assert provider.usage.failed_request_count == 1
    assert provider.usage.retry_count == 0


def test_http_404_is_permanent_model_unavailable():
    client = FakeClient(errors=[ollama.ResponseError("not found", 404)])
    provider = OllamaProvider(OllamaConfig(max_retries=3), client)
    with pytest.raises(ModelUnavailableError):
        provider.chat([{"role": "user", "content": "x"}])
    assert len(client.calls) == 1
    assert provider.usage.failed_request_count == 1


def test_tool_registry_rejects_unknown_names_and_bad_arguments():
    registry = ToolRegistry()
    registry.register(make_mock_brief_tool({"campaign_demo": "fixture brief"}))
    with pytest.raises(UnknownToolError):
        registry.execute("shell", {})
    with pytest.raises(InvalidResponseError, match="Invalid arguments"):
        registry.execute("get_campaign_brief", {"campaign_id": "../../secret"})


def test_tool_execution_errors_are_wrapped():
    registry = ToolRegistry()
    registry.register(make_mock_brief_tool({}))
    with pytest.raises(ToolExecutionError, match="No mock brief"):
        registry.execute("get_campaign_brief", {"campaign_id": "campaign_missing"})


class ToolPayload(BaseModel):
    amount: Decimal
    captured_at: datetime
    due_date: date


def custom_result_registry(result):
    registry = ToolRegistry()
    registry.register(RegisteredTool("get_campaign_brief", "return fixture", BriefLookupArgs,
                                     lambda _: result))
    return registry


def test_tool_result_serializer_handles_dicts_pydantic_decimal_and_dates():
    pydantic_result = ToolPayload(amount=Decimal("1234567890.123456789"),
                                  captured_at=datetime(2026, 12, 12, 9, 30, tzinfo=timezone.utc),
                                  due_date=date(2026, 12, 20))
    nested = {"items": [pydantic_result, {"amount": Decimal("0.000000000000000001"),
                                         "date": date(2026, 1, 2)}]}
    encoded = OllamaProvider._serialize_tool_result(nested, tool_name="get_campaign_brief")
    decoded = json.loads(encoded)
    assert decoded["items"][0]["amount"] == "1234567890.123456789"
    assert decoded["items"][0]["captured_at"] == "2026-12-12T09:30:00Z"
    assert decoded["items"][0]["due_date"] == "2026-12-20"
    assert decoded["items"][1] == {"amount": "1E-18", "date": "2026-01-02"}


def test_unsupported_tool_result_reports_tool_and_type():
    with pytest.raises(ToolResultSerializationError, match="get_campaign_brief.*object"):
        OllamaProvider._serialize_tool_result(object(), tool_name="get_campaign_brief")


@pytest.mark.parametrize("nested_result", [
    {"campaign": {"metadata": {"unexpected": object()}}},
    {"campaign": {"items": ["valid", {"unexpected": object()}]}},
])
def test_unsupported_nested_tool_result_reports_tool_and_type(nested_result):
    with pytest.raises(ToolResultSerializationError, match="get_campaign_brief.*object"):
        OllamaProvider._serialize_tool_result(nested_result, tool_name="get_campaign_brief")


def test_serialized_complex_tool_result_is_delivered_to_next_model_request():
    result_value = {"total": Decimal("10.00000000000000001"),
                    "captured_at": datetime(2026, 12, 12, 9, 30, tzinfo=timezone.utc)}
    client = FakeClient([response(tool_calls=[tool_call()]), response("received")])
    provider = OllamaProvider(OllamaConfig(max_retries=0), client)
    result = provider.run_tools([{"role": "user", "content": "fetch"}],
                                custom_result_registry(result_value))
    delivered = client.calls[1]["messages"][-1]
    assert delivered["role"] == "tool"
    assert delivered["tool_name"] == "get_campaign_brief"
    assert json.loads(delivered["content"]) == {
        "total": "10.00000000000000001", "captured_at": "2026-12-12T09:30:00+00:00"}
    assert result["response"].message.content == "received"


def test_complete_tool_execution_response_round_trip():
    tool_message = SimpleNamespace(role="assistant", content="", tool_calls=[tool_call()])
    client = FakeClient([response(tool_calls=[tool_call()]), response("Retrieved: fixture brief")])
    provider = OllamaProvider(OllamaConfig(max_retries=0), client)
    registry = ToolRegistry()
    registry.register(make_mock_brief_tool({"campaign_demo": "fixture brief"}))
    result = provider.run_tools([{"role": "user", "content": "Get campaign_demo"}], registry)
    assert result["rounds"] == 1
    assert result["response"].message.content == "Retrieved: fixture brief"
    assert len(client.calls) == 2
    second_messages = client.calls[1]["messages"]
    assert second_messages[-1]["role"] == "tool"
    assert second_messages[-1]["tool_name"] == "get_campaign_brief"
    assert json.loads(second_messages[-1]["content"]) == {"campaign_id": "campaign_demo", "brief": "fixture brief"}
    assert provider.usage.tool_call_rounds == 1


def test_unknown_tool_and_round_limit_never_execute_arbitrary_code():
    registry = ToolRegistry()
    registry.register(make_mock_brief_tool({"campaign_demo": "safe"}))
    bad_call = tool_call(name="run_shell", arguments={})
    with pytest.raises(UnknownToolError):
        OllamaProvider(OllamaConfig(max_retries=0), FakeClient([response(tool_calls=[bad_call])])).run_tools(
            [{"role": "user", "content": "x"}], registry)
    client = FakeClient([response(tool_calls=[tool_call()]), response(tool_calls=[tool_call()])])
    with pytest.raises(ProviderError, match="maximum tool-call rounds"):
        OllamaProvider(OllamaConfig(max_retries=0, max_tool_rounds=1), client).run_tools(
            [{"role": "user", "content": "x"}], registry)
