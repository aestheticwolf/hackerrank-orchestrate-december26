"""Read-only campaign evidence retrieval and Ollama tool registration."""

from .store import EvidenceStore
from .tools import build_evidence_tool_registry

__all__ = ["EvidenceStore", "build_evidence_tool_registry"]
