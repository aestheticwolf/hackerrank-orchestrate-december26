"""Structural evaluator for generated records; does not award semantic passes."""
import csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json", "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]

def evaluate() -> None:
    with (ROOT / "dataset" / "marketing_requests.csv").open(encoding="utf-8-sig", newline="") as f:
        requests = {r["case_id"]: r for r in csv.DictReader(f)}
    with (ROOT / "output.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    seen = set(); verdicts = []
    for row in rows:
        cid = row["case_id"]
        errors = []
        if cid not in requests: errors.append("case_id is not in the scored request file")
        if cid in seen: errors.append("duplicate case_id")
        seen.add(cid)
        for key in ["allocations_json", "decision_metrics_json", "creative_recommendations_json", "comparisons_json", "evidence_refs_json"]:
            try:
                val = json.loads(row[key])
                if not isinstance(val, list): errors.append(f"{key} is not a JSON array")
            except Exception: errors.append(f"{key} is invalid JSON")
        try:
            amount = float(row["unallocated_budget_usd"])
            if amount < 0: errors.append("negative unallocated budget")
        except Exception: errors.append("invalid unallocated budget")
        verdicts.append((cid, errors))
    missing = sorted(set(requests) - seen)
    with (ROOT / "code" / "evaluation" / "evaluation.md").open("w", encoding="utf-8", newline="\n") as f:
        f.write("# Full run structural evaluation\n\n")
        f.write("This evaluator checks output structure only. It cannot establish evidence quality, metric correctness, or decision quality; no semantic passes are claimed.\n\n")
        f.write(f"Rows: {len(rows)}; unique IDs: {len(seen)}; missing IDs: {len(missing)}.\n\n")
        for cid, errors in verdicts:
            f.write(f"- **{cid}: {'WARNING' if errors or not row_is_decision(rows, cid) else 'PASS'}** — ")
            if errors: f.write("; ".join(errors))
            else: f.write("structural schema checks passed; decision abstained because model inference is unavailable.")
            f.write("\n")
        if missing: f.write("\nMissing case IDs: " + ", ".join(missing) + "\n")

def row_is_decision(rows, cid):
    return False

if __name__ == "__main__": evaluate()
