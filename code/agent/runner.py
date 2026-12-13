"""Windows-friendly one-case CLI; it never writes the submission output.csv."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from agent.campaign_agent import CampaignAgent
from evidence import EvidenceStore
from provider.ollama_provider import OllamaConfig, OllamaProvider
from agent.trace import TraceRecorder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the AI campaign agent for exactly one canonical case")
    parser.add_argument("--case-id", required=True, help="Canonical case ID, for example case_59")
    parser.add_argument("--trace-dir", default=str(REPO_ROOT / "agent_traces"),
                        help="Directory for this case's JSON trace (default: agent_traces/)")
    args = parser.parse_args(argv)
    try:
        config = OllamaConfig.from_env()
        with EvidenceStore(REPO_ROOT / "dataset") as store:
            agent = CampaignAgent(store, OllamaProvider(config), trace_dir=args.trace_dir)
            result = agent.run(args.case_id)
    except Exception as exc:
        # Setup and unknown-case failures have no provider attempts or usage;
        # record only the real failure and leave metrics unavailable.
        recorder = TraceRecorder(args.case_id, "unavailable")
        recorder.finish(status="failed", validation_status="not_run",
                        error=f"{type(exc).__name__}: {exc}", usage=None)
        trace_path = recorder.save(args.trace_dir)
        print(json.dumps({"status": "failed", "case_id": args.case_id,
                          "error": f"{type(exc).__name__}: {exc}",
                          "trace_path": str(trace_path), "usage": None}, indent=2))
        return 1
    payload = {
        "status": result.status,
        "case_id": result.case_id,
        "decision": result.decision.model_dump(mode="json", by_alias=True) if result.decision else None,
        "validation_errors": list(result.validation_errors),
        "error": result.error,
        "usage": result.usage,
        "trace_path": str(result.trace_path) if result.trace_path else None,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if result.status in ("validated", "abstained"):
        return 0
    return 2 if result.status == "blocked" else 1


if __name__ == "__main__":
    raise SystemExit(main())
