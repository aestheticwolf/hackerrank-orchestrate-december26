"""Live integration smoke test. Requires a running Ollama and configured model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from provider.ollama_provider import (
    OllamaConfig, OllamaProvider, ToolRegistry, make_mock_brief_tool,
)


class SmokeSummary(BaseModel):
    campaign_id: str
    objective: str
    used_mock_data: bool = Field(description="Whether the summary relies only on the mock fixture")


def main() -> None:
    config = OllamaConfig.from_env()
    provider = OllamaProvider(config)
    health = provider.health_check()
    registry = ToolRegistry()
    registry.register(make_mock_brief_tool({
        "campaign_demo": "Mock brief: objective is to increase qualified trial starts.",
    }))
    result = provider.run_tools([
        {"role": "system", "content": "Use get_campaign_brief for campaign facts. After receiving its result, summarize the brief in one sentence."},
        {"role": "user", "content": "Look up the brief for campaign_demo and summarize it."},
    ], registry)
    tool_messages = [m for m in result["messages"] if m.get("role") == "tool"]
    if not tool_messages or result["rounds"] < 1:
        raise RuntimeError("Live run did not execute the registered tool")
    retrieved = json.loads(tool_messages[0]["content"])
    structured = provider.structured([
        {"role": "system", "content": "Summarize only the following mock data."},
        {"role": "user", "content": "Campaign campaign_demo objective: increase qualified trial starts. Set used_mock_data true."},
    ], SmokeSummary)
    print(json.dumps({
        "health": {"server": health["server"], "model": health["model"], "chat": health["chat"]},
        "tool_rounds": result["rounds"], "tool_result": retrieved,
        "final_response": provider._message_content(result["response"]),
        "structured_response": structured.model_dump(),
        "usage": provider.usage.as_dict(),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
