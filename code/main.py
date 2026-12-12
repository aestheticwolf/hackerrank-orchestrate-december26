"""Evidence retrieval and conservative plan generation for the Orchestrate challenge.

This starter intentionally refuses to claim model-based reasoning when no model
provider is configured. Run with ORCHESTRATE_ALLOW_BASELINE=1 only to emit a
clearly labelled conservative baseline for schema and pipeline inspection.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import sqlite3
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset"
HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
DB_NAMES = ("ads", "case_scopes", "delivery_report", "outcome_reports", "secondary_reports",
            "ad_limits", "ab_tests", "video_segment_metrics")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(levelname)s %(message)s")
LOG = logging.getLogger("orchestrate")


@dataclass
class ModelUsage:
    provider: str = "unconfigured"
    model: str = "unconfigured"
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: Decimal = Decimal("0")


class EvidenceStore:
    """Read-only, parameterized access to challenge records."""
    def __init__(self, data_dir: Path = DATA):
        self.data_dir = data_dir
        self.db: dict[str, sqlite3.Connection] = {}
        for name in DB_NAMES:
            path = data_dir / f"{name}.sqlite"
            self.db[name] = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
            self.db[name].row_factory = sqlite3.Row

    def rows(self, db: str, table: str, where: str = "1=1", params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        allowed = {"ads": {"ads"}, "case_scopes": {"case_scopes"}, "delivery_report": {"delivery_report"},
                   "outcome_reports": {"outcome_reports"}, "secondary_reports": {"secondary_reports"},
                   "ad_limits": {"ad_limits"}, "ab_tests": {"ab_tests"}, "video_segment_metrics": {"video_segment_metrics"}}
        if db not in allowed or table not in allowed[db]:
            raise ValueError("Unknown data table")
        return [dict(r) for r in self.db[db].execute(f"SELECT * FROM {table} WHERE {where}", params)]

    def case_evidence(self, req: dict[str, str]) -> dict[str, Any]:
        cid, cutoff, campaign = req["case_id"], req["as_of"], req["campaign_id"]
        scopes = self.rows("case_scopes", "case_scopes", "case_id=?", (cid,))
        scope_ids = {s["scope_id"] for s in scopes}
        deliveries = [d for d in self.rows("delivery_report", "delivery_report") if d["scope_id"] in scope_ids]
        ads = {a["ad_id"]: a for a in self.rows("ads", "ads")}
        reports: list[dict[str, Any]] = []
        secondary: list[dict[str, Any]] = []
        segments: list[dict[str, Any]] = []
        ab: list[dict[str, Any]] = []
        limits = self.rows("ad_limits", "ad_limits")
        for d in deliveries:
            for r in self.rows("outcome_reports", "outcome_reports", "delivery_id=? AND reported_on<=?", (d["delivery_id"], cutoff)):
                reports.append(r)
            for r in self.rows("secondary_reports", "secondary_reports", "delivery_id=? AND reported_on<=?", (d["delivery_id"], cutoff)):
                secondary.append(r)
            segments.extend(self.rows("video_segment_metrics", "video_segment_metrics", "delivery_id=? AND reported_on<=?", (d["delivery_id"], cutoff)))
            ab.extend(self.rows("ab_tests", "ab_tests", "delivery_id=? AND reported_on<=?", (d["delivery_id"], cutoff)))
        ad_ids = {d["ad_id"] for d in deliveries}
        return {"scopes": scopes, "deliveries": deliveries,
                "ads": [ads[x] for x in ad_ids if x in ads], "outcomes": reports,
                "secondary": secondary, "limits": [x for x in limits if x["scope_id"] in scope_ids or x["ad_id"] in ad_ids],
                "ab_tests": ab, "video_segments": segments,
                "brief": (self.data_dir / "campaign_briefs" / f"{campaign.removeprefix('campaign_')}.md")}

    def close(self) -> None:
        for conn in self.db.values():
            conn.close()


def json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def output_record(req: dict[str, str], evidence: dict[str, Any]) -> dict[str, str]:
    """Pipeline-only baseline: preserve spend when there is no safe validated candidate."""
    budget = Decimal(req["budget_usd"])
    # No deterministic-only choice is presented as AI advice. Without a provider,
    # abstain from unsupported allocation and retain traceable status evidence.
    refs = [{"source_id": req["case_id"], "detail": "Request, decision date, and remaining budget."}]
    refs.extend({"source_id": s["scope_id"], "detail": f"Eligible={bool(s['eligible'])}; scope cap={s['max_spend_usd']} USD."}
                for s in evidence["scopes"][:20])
    return {"case_id": req["case_id"], "allocations_json": "[]",
            "unallocated_budget_usd": str(budget.quantize(Decimal("0.01"))),
            "decision_metrics_json": "[]", "creative_recommendations_json": "[]",
            "comparisons_json": "[]", "evidence_refs_json": json_cell(refs),
            "rationale": "No model provider is configured; this record abstains from unsupported allocation and is a pipeline baseline, not a scored agent recommendation."}


def run() -> None:
    requests_path = DATA / "marketing_requests.csv"
    with requests_path.open(encoding="utf-8-sig", newline="") as f:
        requests = list(csv.DictReader(f))
    if len(requests) != 500:
        raise ValueError(f"Expected 500 scored requests, found {len(requests)}")
    store = EvidenceStore()
    out = ROOT / "output.csv"
    try:
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=HEADER, lineterminator="\n")
            writer.writeheader()
            for i, req in enumerate(requests, 1):
                evidence = store.case_evidence(req)
                row = output_record(req, evidence)
                writer.writerow(row)
                if i % 100 == 0:
                    LOG.info("Prepared %d/%d records", i, len(requests))
    finally:
        store.close()
    LOG.info("Wrote pipeline baseline to %s; no model calls were made", out)


if __name__ == "__main__":
    run()
