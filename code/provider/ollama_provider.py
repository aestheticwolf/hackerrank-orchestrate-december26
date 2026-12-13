"""Ollama chat provider with structured output, safe tools, retries, and usage."""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Callable, Generic, TypeVar
from urllib.parse import urlsplit

import ollama
import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError

T = TypeVar("T", bound=BaseModel)


class ProviderError(RuntimeError):
    """Base class for provider errors with actionable context."""


class ServerUnavailableError(ProviderError):
    pass


class ModelUnavailableError(ProviderError):
    pass


class InvalidResponseError(ProviderError):
    def __init__(self, message: str, *, diagnostics: dict[str, Any] | None = None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


class ToolExecutionError(ProviderError):
    pass


class UnknownToolError(ProviderError):
    pass


class ToolResultSerializationError(ProviderError):
    pass


@dataclass(frozen=True)
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    model: str = "qwen3.5:4b"
    timeout_seconds: float = 120.0
    max_retries: int = 2
    retry_delay_seconds: float = 0.5
    temperature: float = 0.2
    num_ctx: int | None = None
    num_predict: int = 2048
    think: bool = False
    max_tool_rounds: int = 4

    def __post_init__(self) -> None:
        base_url = self.base_url.strip().rstrip("/") if isinstance(self.base_url, str) else self.base_url
        model = self.model.strip() if isinstance(self.model, str) else self.model
        object.__setattr__(self, "base_url", base_url)
        object.__setattr__(self, "model", model)
        parsed = urlsplit(base_url) if isinstance(base_url, str) else None
        if parsed is None or parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("OLLAMA_BASE_URL must be a valid http:// or https:// URL")
        try:
            parsed.port
        except ValueError as exc:
            raise ValueError("OLLAMA_BASE_URL contains an invalid port") from exc
        if any(ch.isspace() for ch in base_url):
            raise ValueError("OLLAMA_BASE_URL cannot contain whitespace")
        if not model:
            raise ValueError("OLLAMA_MODEL cannot be empty")
        self._validate_number("OLLAMA_TIMEOUT_SECONDS", self.timeout_seconds, minimum=0.1)
        self._validate_integer("OLLAMA_MAX_RETRIES", self.max_retries, minimum=0)
        self._validate_number("OLLAMA_RETRY_DELAY_SECONDS", self.retry_delay_seconds, minimum=0)
        self._validate_number("OLLAMA_TEMPERATURE", self.temperature, minimum=0, maximum=2)
        self._validate_optional_integer("OLLAMA_NUM_CTX", self.num_ctx)
        self._validate_integer("OLLAMA_NUM_PREDICT", self.num_predict, minimum=1)
        if not isinstance(self.think, bool):
            raise ValueError("OLLAMA_THINK must be a boolean")
        self._validate_integer("OLLAMA_MAX_TOOL_ROUNDS", self.max_tool_rounds, minimum=1)

    @staticmethod
    def _validate_number(name: str, value: Any, *, minimum: float, maximum: float | None = None) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
            raise ValueError(f"{name} must be a finite number >= {minimum}")
        if maximum is not None and value > maximum:
            raise ValueError(f"{name} must be <= {maximum}")

    @staticmethod
    def _validate_integer(name: str, value: Any, *, minimum: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    @classmethod
    def _validate_optional_integer(cls, name: str, value: Any) -> None:
        if value is not None:
            cls._validate_integer(name, value, minimum=1)

    @classmethod
    def from_env(cls, env_file: str | None = ".env") -> "OllamaConfig":
        if env_file:
            load_dotenv(env_file, override=False)
        def integer(name: str, default: int, minimum: int = 0) -> int:
            raw = os.getenv(name)
            try:
                value = default if raw is None else int(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer") from exc
            if value < minimum:
                raise ValueError(f"{name} must be >= {minimum}")
            return value
        def number(name: str, default: float, minimum: float = 0.0) -> float:
            raw = os.getenv(name)
            try:
                value = default if raw is None else float(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be a number") from exc
            if value < minimum:
                raise ValueError(f"{name} must be >= {minimum}")
            return value
        def optional_integer(name: str) -> int | None:
            raw = os.getenv(name)
            if raw is None or not raw.strip():
                return None
            try:
                value = int(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer") from exc
            if value < 1:
                raise ValueError(f"{name} must be >= 1 when set")
            return value
        def boolean(name: str, default: bool) -> bool:
            raw = os.getenv(name)
            if raw is None:
                return default
            value = raw.strip().casefold()
            if value in {"true", "1", "yes", "on"}:
                return True
            if value in {"false", "0", "no", "off"}:
                return False
            raise ValueError(f"{name} must be one of true/false, 1/0, yes/no, or on/off")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
        model = os.getenv("OLLAMA_MODEL", "qwen3.5:4b").strip()
        temperature = number("OLLAMA_TEMPERATURE", 0.2)
        return cls(base_url=base_url, model=model,
                   timeout_seconds=number("OLLAMA_TIMEOUT_SECONDS", 120.0, 0.1),
                   max_retries=integer("OLLAMA_MAX_RETRIES", 2),
                   retry_delay_seconds=number("OLLAMA_RETRY_DELAY_SECONDS", 0.5),
                   temperature=temperature,
                   num_ctx=optional_integer("OLLAMA_NUM_CTX"),
                   num_predict=integer("OLLAMA_NUM_PREDICT", 2048, 1),
                   think=boolean("OLLAMA_THINK", False),
                   max_tool_rounds=integer("OLLAMA_MAX_TOOL_ROUNDS", 4, 1))


@dataclass
class UsageSnapshot:
    model: str
    request_count: int = 0
    successful_request_count: int = 0
    failed_request_count: int = 0
    retry_count: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    request_duration_ns: int | None = 0
    retry_sleep_duration_ns: int = 0
    total_duration_ns: int | None = 0
    generation_duration_ns: int | None = 0
    load_duration_ns: int | None = 0
    tool_call_rounds: int = 0

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["cost_usd"] = None  # Local Ollama inference is not a paid API estimate.
        return result


class BriefLookupArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    campaign_id: str = Field(min_length=1, max_length=80, pattern=r"^campaign_[A-Za-z0-9_-]+$")


class BriefLookupResult(BaseModel):
    campaign_id: str
    brief: str


@dataclass
class RegisteredTool:
    name: str
    description: str
    arguments_model: type[BaseModel]
    handler: Callable[[BaseModel], Any]

    def schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": self.arguments_model.model_json_schema()}}


class ToolRegistry:
    """Explicit allowlist; model output can only select registered handlers."""
    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, tool: RegisteredTool) -> None:
        if not tool.name or tool.name in self._tools:
            raise ValueError(f"Tool name is empty or already registered: {tool.name!r}")
        self._tools[tool.name] = tool

    def definitions(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def execute(self, name: str, arguments: Any) -> Any:
        if name not in self._tools:
            raise UnknownToolError(f"Model requested unregistered tool {name!r}; only explicitly registered tools can run")
        tool = self._tools[name]
        try:
            parsed = tool.arguments_model.model_validate(arguments)
        except ValidationError as exc:
            raise InvalidResponseError(f"Invalid arguments for tool {name!r}: {exc}") from exc
        try:
            return tool.handler(parsed)
        except Exception as exc:
            raise ToolExecutionError(f"Tool {name!r} failed: {exc}") from exc


def make_mock_brief_tool(briefs: dict[str, str]) -> RegisteredTool:
    """Build an isolated in-memory fixture tool; no campaign databases are read."""
    def lookup(args: BaseModel) -> dict[str, str]:
        typed = BriefLookupArgs.model_validate(args.model_dump())
        if typed.campaign_id not in briefs:
            raise KeyError(f"No mock brief registered for {typed.campaign_id}")
        return {"campaign_id": typed.campaign_id, "brief": briefs[typed.campaign_id]}
    return RegisteredTool("get_campaign_brief", "Fetch a mock campaign brief by campaign ID.", BriefLookupArgs, lookup)


class OllamaProvider:
    def __init__(self, config: OllamaConfig | None = None, client: Any | None = None):
        self.config = config or OllamaConfig.from_env()
        self.client = client or ollama.Client(host=self.config.base_url, timeout=self.config.timeout_seconds)
        self.usage = UsageSnapshot(model=self.config.model)
        self._usage_fields_complete = {
            "prompt_tokens": True, "completion_tokens": True,
            "total_duration_ns": True, "generation_duration_ns": True, "load_duration_ns": True,
        }

    def _options(self) -> dict[str, Any]:
        options: dict[str, Any] = {"temperature": self.config.temperature,
                                   "num_predict": self.config.num_predict}
        if self.config.num_ctx is not None:
            options["num_ctx"] = self.config.num_ctx
        return options

    def _chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        for attempt in range(self.config.max_retries + 1):
            started = time.perf_counter_ns()
            try:
                response = self.client.chat(model=self.config.model, messages=messages,
                                            options=self._options(), think=self.config.think, **kwargs)
            except ollama.ResponseError as exc:
                self._record_attempt(time.perf_counter_ns() - started, succeeded=False)
                if exc.status_code == 404:
                    raise ModelUnavailableError(f"Model {self.config.model!r} is unavailable; run `ollama pull {self.config.model}`") from exc
                if self._is_retryable_status(exc.status_code) and attempt < self.config.max_retries:
                    self._retry_sleep(attempt)
                    continue
                raise ProviderError(f"Ollama returned HTTP {exc.status_code}: {exc.error}") from exc
            except (ollama.RequestError, httpx.TimeoutException, TimeoutError, OSError) as exc:
                self._record_attempt(time.perf_counter_ns() - started, succeeded=False)
                if attempt < self.config.max_retries:
                    self._retry_sleep(attempt)
                    continue
                raise ServerUnavailableError(
                    f"Could not reach Ollama at {self.config.base_url}; start Ollama and verify the URL. Details: {exc}") from exc
            except Exception:
                self._record_attempt(time.perf_counter_ns() - started, succeeded=False)
                raise
            else:
                self._record_attempt(time.perf_counter_ns() - started, succeeded=True)
                self._record(response)
                return response
        raise ServerUnavailableError("Ollama request exhausted retries")

    @staticmethod
    def _is_retryable_status(status_code: int | None) -> bool:
        return status_code in (408, 429) or (status_code is not None and 500 <= status_code <= 599)

    def _retry_sleep(self, attempt: int) -> None:
        self.usage.retry_count += 1
        delay = self.config.retry_delay_seconds * (attempt + 1)
        started = time.perf_counter_ns()
        time.sleep(delay)
        self.usage.retry_sleep_duration_ns += time.perf_counter_ns() - started

    def _record_attempt(self, elapsed_ns: int, *, succeeded: bool) -> None:
        self.usage.request_count += 1
        self.usage.request_duration_ns = self._add_known(self.usage.request_duration_ns, elapsed_ns)
        if succeeded:
            self.usage.successful_request_count += 1
        else:
            self.usage.failed_request_count += 1

    def _record(self, response: Any) -> None:
        for attr, target in (("prompt_eval_count", "prompt_tokens"), ("eval_count", "completion_tokens"),
                             ("total_duration", "total_duration_ns"), ("eval_duration", "generation_duration_ns"),
                             ("load_duration", "load_duration_ns")):
            value = getattr(response, attr, None)
            if value is None:
                self._usage_fields_complete[target] = False
                setattr(self.usage, target, None)
            elif self._usage_fields_complete[target]:
                current = getattr(self.usage, target)
                setattr(self.usage, target, value if current is None else self._add_known(current, value))
        if self.usage.prompt_tokens is None or self.usage.completion_tokens is None:
            self.usage.total_tokens = None
        else:
            self.usage.total_tokens = self.usage.prompt_tokens + self.usage.completion_tokens
        self.usage.model = getattr(response, "model", self.config.model) or self.config.model

    @staticmethod
    def _add_known(current: int | None, new: int) -> int | None:
        return None if current is None else current + new

    def chat(self, messages: list[dict[str, Any]]) -> Any:
        if not messages:
            raise ValueError("messages cannot be empty")
        return self._chat(messages)

    def structured(self, messages: list[dict[str, Any]], response_model: type[T]) -> T:
        schema = response_model.model_json_schema()
        response = self._chat(messages, format=schema)
        message = self._message(response)
        raw_content = self._get(message, "content")
        content = raw_content if isinstance(raw_content, str) else ""
        diagnostics = self._response_diagnostics(response, content)
        if diagnostics["done_reason"] == "length":
            raise InvalidResponseError(
                f"Ollama structured response was truncated: {self._format_diagnostics(diagnostics)}",
                diagnostics=diagnostics)
        if not content.strip():
            raise InvalidResponseError(
                f"Ollama structured response content was empty: {self._format_diagnostics(diagnostics)}",
                diagnostics=diagnostics)
        try:
            parsed = json.loads(content)
            return response_model.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise InvalidResponseError(
                f"Model response did not match {response_model.__name__}: {exc}; "
                f"{self._format_diagnostics(diagnostics)}", diagnostics=diagnostics) from exc

    @classmethod
    def _response_diagnostics(cls, response: Any, content: str) -> dict[str, Any]:
        token_count = cls._get(response, "eval_count")
        return {
            "done_reason": cls._get(response, "done_reason"),
            "generated_token_count": token_count if isinstance(token_count, int) else None,
            "content_length": len(content),
        }

    @staticmethod
    def _format_diagnostics(diagnostics: dict[str, Any]) -> str:
        return (f"done_reason={diagnostics['done_reason']!r}, "
                f"generated_token_count={diagnostics['generated_token_count']!r}, "
                f"content_length={diagnostics['content_length']}")

    def health_check(self) -> dict[str, Any]:
        try:
            result = self.client.list()
            models = [getattr(m, "model", None) or getattr(m, "name", "") for m in getattr(result, "models", [])]
        except Exception as exc:
            raise ServerUnavailableError(f"Ollama server is unavailable at {self.config.base_url}: {exc}") from exc
        if self.config.model not in models:
            raise ModelUnavailableError(f"Model {self.config.model!r} is not installed. Install it with `ollama pull {self.config.model}`")
        response = self.chat([{"role": "user", "content": "Reply with exactly: ollama-ready"}])
        content = self._message_content(response).strip()
        return {"server": "ok", "model": self.config.model, "chat": "ok", "response": content,
                "usage": self.usage.as_dict()}

    def run_tools(self, messages: list[dict[str, Any]], registry: ToolRegistry) -> dict[str, Any]:
        if not registry.definitions():
            raise ValueError("At least one allowlisted tool must be registered")
        history = [dict(message) for message in messages]
        rounds = 0
        while True:
            response = self._chat(history, tools=registry.definitions())
            message = self._message(response)
            tool_calls = getattr(message, "tool_calls", None) or self._get(message, "tool_calls", [])
            if not tool_calls:
                self.usage.tool_call_rounds += rounds
                return {"response": response, "messages": history + [self._message_dict(message)], "rounds": rounds}
            rounds += 1
            if rounds > self.config.max_tool_rounds:
                raise ProviderError(f"Model exceeded maximum tool-call rounds ({self.config.max_tool_rounds})")
            history.append(self._message_dict(message))
            for call in tool_calls:
                function = self._get(call, "function", {})
                name = self._get(function, "name", "")
                arguments = self._get(function, "arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError as exc:
                        raise InvalidResponseError(f"Tool {name!r} arguments were not valid JSON: {exc}") from exc
                result = registry.execute(name, arguments)
                history.append({"role": "tool", "tool_name": name,
                                "content": self._serialize_tool_result(result, tool_name=name)})

    @classmethod
    def _serialize_tool_result(cls, value: Any, *, tool_name: str) -> str:
        def normalize(item: Any) -> Any:
            if isinstance(item, BaseModel):
                try:
                    item = item.model_dump(mode="json")
                except Exception as exc:
                    raise ToolResultSerializationError(
                        f"Tool {tool_name!r} returned an unserializable {type(item).__name__}: {exc}") from exc
            if item is None or isinstance(item, (str, bool, int)):
                return item
            if isinstance(item, float):
                if not math.isfinite(item):
                    raise ToolResultSerializationError(
                        f"Tool {tool_name!r} returned unsupported non-finite float")
                return item
            if isinstance(item, Decimal):
                return str(item)
            if isinstance(item, (datetime, date)):
                return item.isoformat()
            if isinstance(item, dict):
                normalized = {}
                for key, nested in item.items():
                    if not isinstance(key, str):
                        raise ToolResultSerializationError(
                            f"Tool {tool_name!r} returned unsupported dictionary key type {type(key).__name__}")
                    normalized[key] = normalize(nested)
                return normalized
            if isinstance(item, list):
                return [normalize(nested) for nested in item]
            raise ToolResultSerializationError(
                f"Tool {tool_name!r} returned unsupported value type {type(item).__name__}")
        try:
            return json.dumps(normalize(value), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except ToolResultSerializationError:
            raise
        except (TypeError, ValueError) as exc:
            raise ToolResultSerializationError(
                f"Tool {tool_name!r} returned unsupported value type {type(value).__name__}: {exc}") from exc

    @staticmethod
    def _get(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    @classmethod
    def _message(cls, response: Any) -> Any:
        message = cls._get(response, "message")
        if message is None:
            raise InvalidResponseError("Ollama response did not contain a message")
        return message

    @classmethod
    def _message_content(cls, response: Any) -> str:
        content = cls._get(cls._message(response), "content")
        if not isinstance(content, str):
            raise InvalidResponseError("Ollama response message content was missing or not text")
        return content

    @classmethod
    def _message_dict(cls, message: Any) -> dict[str, Any]:
        if hasattr(message, "model_dump"):
            return message.model_dump(exclude_none=True)
        if isinstance(message, dict):
            return message
        if hasattr(message, "__dict__"):
            return {key: value for key, value in vars(message).items() if value is not None}
        raise InvalidResponseError("Unsupported Ollama message object")
