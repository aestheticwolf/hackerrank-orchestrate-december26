"""Read-only, case-scoped access to challenge CSV, SQLite, briefs, and media."""
from __future__ import annotations

import csv
import re
import sqlite3
import unicodedata
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .models import (
    ABTestRecord, AdRecord, BriefResult, CampaignAdsResult, CaseScopeResult,
    DeliveryRecord, LimitRecord, MarketingRequest, MediaAsset, OutcomeRecord,
    Provenance, ScopeRecord, SecondaryRecord, VideoSegmentRecord,
)


DB_TABLES = {
    "ads": ("ads.sqlite", "ads"),
    "case_scopes": ("case_scopes.sqlite", "case_scopes"),
    "delivery_report": ("delivery_report.sqlite", "delivery_report"),
    "outcome_reports": ("outcome_reports.sqlite", "outcome_reports"),
    "secondary_reports": ("secondary_reports.sqlite", "secondary_reports"),
    "ad_limits": ("ad_limits.sqlite", "ad_limits"),
    "ab_tests": ("ab_tests.sqlite", "ab_tests"),
    "video_segment_metrics": ("video_segment_metrics.sqlite", "video_segment_metrics"),
}


class EvidenceDataError(ValueError):
    """Base class for invalid or ambiguous source data and lookups."""


class UnknownCaseError(EvidenceDataError):
    pass


class AmbiguousCaseError(EvidenceDataError):
    pass


class BriefResolutionError(EvidenceDataError):
    pass


class UnsafeMediaPathError(EvidenceDataError):
    pass


def _normalise_brand(value: str) -> str:
    text = unicodedata.normalize("NFKD", value.replace("&", " and ").casefold())
    # The catalog's AT&T is conventionally named att.md; preserve a narrow alias.
    key = "".join(ch for ch in text if ch.isalnum())
    return {"atandt": "att"}.get(key, key)


class EvidenceStore:
    """Owns read-only database connections and canonical request records."""

    def __init__(self, data_dir: Path | str | None = None, *, request_source: Path | str | None = None):
        self.data_dir = Path(data_dir or Path(__file__).resolve().parents[2] / "dataset").resolve()
        self._requests = self._load_requests(request_source)
        self._connections: dict[str, sqlite3.Connection] = {}
        try:
            for key, (filename, _table) in DB_TABLES.items():
                path = (self.data_dir / filename).resolve(strict=True)
                uri = f"file:{quote(path.as_posix(), safe='/:')}?mode=ro"
                conn = sqlite3.connect(uri, uri=True)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA query_only=ON")
                self._connections[key] = conn
        except Exception:
            self.close()
            raise

    def _load_requests(self, request_source: Path | str | None = None) -> dict[str, MarketingRequest]:
        path = Path(request_source) if request_source is not None else self.data_dir / "marketing_requests.csv"
        if not path.is_file():
            raise EvidenceDataError(f"Marketing request file not found: {path}")
        requests: dict[str, MarketingRequest] = {}
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "case_id" not in reader.fieldnames:
                raise EvidenceDataError("marketing_requests.csv is missing its case_id header")
            for line, row in enumerate(reader, start=2):
                case_id = (row.get("case_id") or "").strip()
                if not case_id:
                    raise EvidenceDataError(f"Empty case_id at CSV line {line}")
                if case_id in requests:
                    raise AmbiguousCaseError(f"Duplicate case_id {case_id!r} in marketing_requests.csv")
                try:
                    requests[case_id] = MarketingRequest.model_validate(row)
                except Exception as exc:
                    raise EvidenceDataError(f"Invalid marketing request at CSV line {line}: {exc}") from exc
        if not requests:
            raise EvidenceDataError("marketing_requests.csv contains no requests")
        return requests

    @property
    def case_ids(self) -> tuple[str, ...]:
        return tuple(self._requests)

    def request(self, case_id: str) -> MarketingRequest:
        try:
            return self._requests[case_id]
        except KeyError as exc:
            raise UnknownCaseError(f"Unknown case_id {case_id!r}") from exc

    def _all(self, key: str, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        if key not in DB_TABLES:
            raise ValueError("Unknown evidence database")
        return [dict(row) for row in self._connections[key].execute(sql, params)]

    def _provenance(self, db: str, table: str, record_id: str, *, campaign_id: str,
                    case_id: str | None, scope_id: str | None = None, ad_id: str | None = None,
                    delivery_id: str | None = None, reported_on: date | None = None,
                    settles_on: date | None = None, effective_on: date | None = None,
                    relative_path: str | None = None) -> Provenance:
        return Provenance(source_db=db, source_table=table, record_id=str(record_id),
                          campaign_id=campaign_id, case_id=case_id, scope_id=scope_id,
                          ad_id=ad_id, delivery_id=delivery_id, reported_on=reported_on,
                          settles_on=settles_on, effective_on=effective_on,
                          relative_path=relative_path)

    def _scope_records(self, rows: list[dict[str, Any]], req: MarketingRequest) -> list[ScopeRecord]:
        result = []
        for row in rows:
            kind = "unassigned" if row["case_id"] is None else ("eligible" if row["eligible"] == 1 else "ineligible")
            result.append(ScopeRecord(
                scope_id=row["scope_id"], case_id=row["case_id"], country=row["country"],
                region=row["region"], audience=row["audience"], platform=row["platform"],
                channel=row["channel"], device=row["device"], os=row["os"],
                language=row["language"], age_band=row["age_band"],
                eligible=None if row["eligible"] is None else bool(row["eligible"]),
                max_spend_usd=None if row["max_spend_usd"] is None else Decimal(str(row["max_spend_usd"])),
                scope_kind=kind,
                provenance=self._provenance("case_scopes.sqlite", "case_scopes", row["scope_id"],
                                            campaign_id=req.campaign_id if row["case_id"] is not None else None,
                                            case_id=row["case_id"],
                                            scope_id=row["scope_id"])))
        return result

    def get_case_scope(self, case_id: str) -> CaseScopeResult:
        req = self.request(case_id)
        associated = self._all("case_scopes", "SELECT * FROM case_scopes WHERE case_id=? ORDER BY scope_id", (case_id,))
        if not associated:
            raise EvidenceDataError(f"No case_scopes records for canonical case {case_id!r}")
        return CaseScopeResult(request=req, scopes=self._scope_records(associated, req),
                               unassigned_scopes=[])

    def _campaign_identity(self, req: MarketingRequest) -> tuple[str, Path]:
        rows = self._all("ads", "SELECT DISTINCT brand FROM ads WHERE campaign_id=? AND ad_source='campaign' ORDER BY brand",
                         (req.campaign_id,))
        brands = {row["brand"] for row in rows}
        normalized = {_normalise_brand(brand) for brand in brands}
        if not brands:
            raise BriefResolutionError(f"No campaign-owned ads found for {req.campaign_id}")
        if len(normalized) != 1:
            raise BriefResolutionError(f"Ambiguous campaign-owned brands for {req.campaign_id}: {sorted(brands)}")
        brand = sorted(brands)[0]
        wanted = next(iter(normalized))
        brief_root = self.data_dir / "campaign_briefs"
        try:
            resolved_root = brief_root.resolve(strict=True)
            resolved_root.relative_to(self.data_dir)
        except OSError as exc:
            raise BriefResolutionError(f"Campaign brief directory is unavailable: {brief_root}") from exc
        except ValueError as exc:
            raise BriefResolutionError(f"Campaign brief directory escapes dataset: {brief_root}") from exc
        matches = [p for p in brief_root.glob("*.md")
                   if _normalise_brand(p.stem) == wanted]
        if len(matches) != 1:
            raise BriefResolutionError(f"Expected one brief for {brand!r}; found {len(matches)}")
        try:
            resolved = matches[0].resolve(strict=True)
            resolved.relative_to(resolved_root)
        except (OSError, ValueError) as exc:
            raise BriefResolutionError(f"Campaign brief path is missing or escapes campaign_briefs: {matches[0]}") from exc
        if not resolved.is_file():
            raise BriefResolutionError(f"Campaign brief is not a regular file: {matches[0]}")
        return brand, resolved

    def get_campaign_brief(self, case_id: str) -> BriefResult:
        req = self.request(case_id)
        brand, path = self._campaign_identity(req)
        markdown = path.read_text(encoding="utf-8")
        campaign_pattern = rf"(?<![A-Za-z0-9_-]){re.escape(req.campaign_id)}(?![A-Za-z0-9_-])"
        if re.search(campaign_pattern, markdown) is None:
            raise BriefResolutionError(f"Brief {path.name} does not reference expected campaign {req.campaign_id}")
        rel = path.relative_to(self.data_dir).as_posix()
        return BriefResult(campaign_id=req.campaign_id, brand=brand, relative_path=rel, markdown=markdown,
                           provenance=Provenance(source_db="campaign_briefs", source_table="markdown",
                                                record_id=rel, campaign_id=req.campaign_id,
                                                case_id=case_id, relative_path=rel))

    def _media_assets(self, media_path: str) -> list[MediaAsset]:
        assets: list[MediaAsset] = []
        media_root = (self.data_dir / "media").resolve()
        for raw in media_path.splitlines():
            item = raw.strip().replace("\\", "/")
            if not item:
                continue
            candidate = (self.data_dir / item).resolve()
            try:
                candidate.relative_to(self.data_dir)
            except ValueError as exc:
                raise UnsafeMediaPathError(f"Media path escapes dataset root: {raw!r}") from exc
            # Media references may point only inside dataset/media, never another input.
            try:
                candidate.relative_to(media_root)
            except ValueError as exc:
                raise UnsafeMediaPathError(f"Media path is outside dataset/media: {raw!r}") from exc
            rel = candidate.relative_to(self.data_dir).as_posix()
            exists = candidate.is_file()
            assets.append(MediaAsset(relative_path=rel, exists=exists,
                                     status="available" if exists else "missing"))
        return assets

    def get_campaign_ads(self, case_id: str) -> CampaignAdsResult:
        req = self.request(case_id)
        rows = self._all("ads", "SELECT * FROM ads WHERE campaign_id=? ORDER BY ad_source, ad_id", (req.campaign_id,))
        campaign_ads, peer_ads = [], []
        for row in rows:
            rec = AdRecord(ad_id=row["ad_id"], campaign_id=row["campaign_id"], ad_source=row["ad_source"],
                           brand=row["brand"], ad_copy=row["ad_copy"], cta=row["cta"],
                           media_assets=self._media_assets(row["media_path"]),
                           allocation_candidate=row["ad_source"] == "campaign",
                           provenance=self._provenance("ads.sqlite", "ads", row["ad_id"],
                                                       campaign_id=req.campaign_id, case_id=case_id, ad_id=row["ad_id"]))
            (campaign_ads if row["ad_source"] == "campaign" else peer_ads).append(rec)
        return CampaignAdsResult(campaign_id=req.campaign_id, campaign_ads=campaign_ads, peer_ads=peer_ads)

    def _case_scope_ids(self, req: MarketingRequest) -> list[str]:
        return [r["scope_id"] for r in self._all("case_scopes", "SELECT scope_id FROM case_scopes WHERE case_id=? ORDER BY scope_id", (req.case_id,))]

    def _delivery_rows(self, req: MarketingRequest) -> list[dict[str, Any]]:
        scope_ids = self._case_scope_ids(req)
        if not scope_ids:
            return []
        result: list[dict[str, Any]] = []
        for start in range(0, len(scope_ids), 400):
            chunk = scope_ids[start:start + 400]
            marks = ",".join("?" for _ in chunk)
            result.extend(self._all("delivery_report",
                f"SELECT * FROM delivery_report WHERE scope_id IN ({marks}) AND delivery_date<=? ORDER BY delivery_date,delivery_id",
                (*chunk, req.as_of.isoformat())))
        return result

    def get_delivery_evidence(self, case_id: str) -> list[DeliveryRecord]:
        req = self.request(case_id)
        scopes = {r["scope_id"]: r for r in self._all("case_scopes", "SELECT scope_id,eligible FROM case_scopes WHERE case_id=?", (case_id,))}
        ads = {r["ad_id"]: r for r in self._all("ads", "SELECT ad_id,campaign_id,ad_source FROM ads")}
        result = []
        for row in self._delivery_rows(req):
            ad = ads.get(row["ad_id"])
            if ad is None or row["scope_id"] not in scopes:
                # Broken links are surfaced rather than silently attributed.
                raise EvidenceDataError(f"Delivery {row['delivery_id']} has an unresolved scope or ad")
            result.append(DeliveryRecord(
                delivery_id=row["delivery_id"], scope_id=row["scope_id"],
                delivery_date=date.fromisoformat(row["delivery_date"]), impressions=row["impressions"],
                clicks=row["clicks"], interactions=row["interactions"], video_starts=row["video_starts"],
                spend_usd=Decimal(str(row["spend_usd"])), ad_id=row["ad_id"], campaign_id=ad["campaign_id"],
                ad_source=ad["ad_source"], scope_eligible=None if scopes[row["scope_id"]]["eligible"] is None
                else bool(scopes[row["scope_id"]]["eligible"]), request_campaign_match=ad["campaign_id"] == req.campaign_id,
                provenance=self._provenance("delivery_report.sqlite", "delivery_report", row["delivery_id"],
                    campaign_id=ad["campaign_id"], case_id=case_id, scope_id=row["scope_id"], ad_id=row["ad_id"],
                    delivery_id=row["delivery_id"])))
        return result

    def get_ad_constraints(self, case_id: str) -> list[LimitRecord]:
        req = self.request(case_id)
        scope_ids = self._case_scope_ids(req)
        ads = self._all("ads", "SELECT ad_id,campaign_id FROM ads WHERE campaign_id=?", (req.campaign_id,))
        ad_ids = [a["ad_id"] for a in ads]
        if not scope_ids or not ad_ids:
            return []
        rows: list[dict[str, Any]] = []
        for s_start in range(0, len(scope_ids), 300):
            ss = scope_ids[s_start:s_start + 300]
            for a_start in range(0, len(ad_ids), 300):
                aa = ad_ids[a_start:a_start + 300]
                rows.extend(self._all("ad_limits",
                    "SELECT * FROM ad_limits WHERE scope_id IN (" + ",".join("?" for _ in ss) + ") AND ad_id IN (" +
                    ",".join("?" for _ in aa) + ") AND effective_on<=? AND reported_on<=? ORDER BY scope_id,ad_id,effective_on,reported_on,limit_id",
                    (*ss, *aa, req.as_of.isoformat(), req.as_of.isoformat())))
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in rows:
            grouped.setdefault((row["scope_id"], row["ad_id"]), []).append(row)
        results = []
        for (scope_id, ad_id), group in grouped.items():
            signatures = {(r["max_spend_usd"], r["remaining_capacity"]) for r in group}
            state = "conflicting" if len(signatures) > 1 else ("multiple_identical" if len(group) > 1 else "single")
            for row in group:
                results.append(LimitRecord(
                    limit_id=row["limit_id"], scope_id=scope_id, ad_id=ad_id,
                    max_spend_usd=None if row["max_spend_usd"] is None else Decimal(str(row["max_spend_usd"])),
                    remaining_capacity=row["remaining_capacity"], effective_on=date.fromisoformat(row["effective_on"]),
                    reported_on=date.fromisoformat(row["reported_on"]), reason=row["reason"], target_status=state,
                    provenance=self._provenance("ad_limits.sqlite", "ad_limits", row["limit_id"],
                        campaign_id=req.campaign_id, case_id=case_id, scope_id=scope_id, ad_id=ad_id,
                        effective_on=date.fromisoformat(row["effective_on"]), reported_on=date.fromisoformat(row["reported_on"]))))
        return results

    def _report_rows(self, key: str, table: str, req: MarketingRequest) -> list[dict[str, Any]]:
        deliveries = [r["delivery_id"] for r in self._delivery_rows(req)]
        records: list[dict[str, Any]] = []
        for start in range(0, len(deliveries), 400):
            chunk = deliveries[start:start + 400]
            marks = ",".join("?" for _ in chunk)
            records.extend(self._all(key, f"SELECT * FROM {table} WHERE delivery_id IN ({marks}) AND reported_on<=? ORDER BY reported_on,report_id",
                                     (*chunk, req.as_of.isoformat())))
        return records

    def get_outcome_evidence(self, case_id: str) -> list[OutcomeRecord]:
        req = self.request(case_id)
        result = []
        for row in self._report_rows("outcome_reports", "outcome_reports", req):
            reported = date.fromisoformat(row["reported_on"])
            settles = date.fromisoformat(row["settles_on"]) if row["settles_on"] else None
            count = row["count"]
            if count is not None and row["measurement_definition"] and re.search(
                    r"final day is incomplete|incomplete (?:measurement )?window|partial window",
                    row["measurement_definition"], re.IGNORECASE):
                status, reason = "partial_window", "The measurement definition explicitly says the observation window is incomplete; settlement is not inferred."
            elif count is not None:
                status, reason = "unknown", "A count is measured, but this row does not establish whether settlement is confirmed. The row is preserved independently; repeated rows are not merged."
            elif settles is not None and settles > req.as_of:
                status, reason = "pending", "The row has no count and declares settlement after this request's as_of date."
            elif settles is not None:
                status, reason = "unavailable", "The expected settlement date has passed, but this row has no count; no replacement is inferred."
            else:
                status, reason = "unavailable", "The source row has no measured count or settlement date."
            result.append(OutcomeRecord(report_id=row["report_id"], delivery_id=row["delivery_id"], event=row["event"],
                stage=row["stage"], count=count, measurement_definition=row["measurement_definition"],
                reported_on=reported, settles_on=settles,
                measurement_availability="measured" if count is not None else "unavailable",
                status=status, status_reason=reason,
                provenance=self._provenance("outcome_reports.sqlite", "outcome_reports", row["report_id"],
                    campaign_id=req.campaign_id, case_id=case_id, delivery_id=row["delivery_id"],
                    reported_on=reported, settles_on=settles)))
        return result

    def get_secondary_metric_evidence(self, case_id: str) -> list[SecondaryRecord]:
        req = self.request(case_id)
        result = []
        for row in self._report_rows("secondary_reports", "secondary_reports", req):
            reported = date.fromisoformat(row["reported_on"])
            settles = date.fromisoformat(row["settles_on"]) if row["settles_on"] else None
            numerator, denominator = row["numerator"], row["denominator"]
            if denominator == 0:
                status, reason = "unavailable", "The denominator is zero, so a rate cannot be computed."
            elif numerator is not None and denominator is not None:
                status, reason = "unknown", "A numerator and denominator are measured, but this row does not establish whether settlement is confirmed. The row is preserved independently; repeated rows are not merged."
            elif settles is not None and settles > req.as_of:
                status, reason = "pending", "The metric is null and settlement is dated after this request's as_of date."
            elif settles is not None:
                status, reason = "unavailable", "The expected settlement date has passed, but no measured numerator is present."
            else:
                status, reason = "unavailable", "The source row lacks a complete measured numerator/denominator."
            result.append(SecondaryRecord(report_id=row["report_id"], delivery_id=row["delivery_id"], metric=row["metric"],
                numerator=numerator, denominator=denominator, window_days=row["window_days"], reported_on=reported,
                settles_on=settles,
                measurement_availability="measured" if numerator is not None and denominator not in (None, 0) else "unavailable",
                status=status, status_reason=reason,
                provenance=self._provenance("secondary_reports.sqlite", "secondary_reports", row["report_id"],
                    campaign_id=req.campaign_id, case_id=case_id, delivery_id=row["delivery_id"],
                    reported_on=reported, settles_on=settles)))
        return result

    def get_ab_test_evidence(self, case_id: str) -> list[ABTestRecord]:
        req = self.request(case_id)
        deliveries = [r["delivery_id"] for r in self._delivery_rows(req)]
        result = []
        for start in range(0, len(deliveries), 400):
            chunk = deliveries[start:start + 400]
            if not chunk:
                continue
            rows = self._all("ab_tests", "SELECT * FROM ab_tests WHERE delivery_id IN (" + ",".join("?" for _ in chunk) + ") AND reported_on<=? ORDER BY comparison_id,arm_id,delivery_id",
                             (*chunk, req.as_of.isoformat()))
            result.extend(ABTestRecord(comparison_id=r["comparison_id"], arm_id=r["arm_id"], delivery_id=r["delivery_id"],
                assignment_method=r["assignment_method"], changed_element=r["changed_element"], held_fixed=r["held_fixed"],
                reported_on=date.fromisoformat(r["reported_on"]),
                provenance=self._provenance("ab_tests.sqlite", "ab_tests", f"{r['comparison_id']}:{r['arm_id']}:{r['delivery_id']}",
                    campaign_id=req.campaign_id, case_id=case_id, delivery_id=r["delivery_id"],
                    reported_on=date.fromisoformat(r["reported_on"]))) for r in rows)
        return result

    def get_video_segment_evidence(self, case_id: str) -> list[VideoSegmentRecord]:
        req = self.request(case_id)
        deliveries = [r["delivery_id"] for r in self._delivery_rows(req)]
        result = []
        for start in range(0, len(deliveries), 400):
            chunk = deliveries[start:start + 400]
            if not chunk:
                continue
            rows = self._all("video_segment_metrics", "SELECT * FROM video_segment_metrics WHERE delivery_id IN (" + ",".join("?" for _ in chunk) + ") AND reported_on<=? ORDER BY delivery_id,segment_start_ms,segment_report_id",
                             (*chunk, req.as_of.isoformat()))
            result.extend(VideoSegmentRecord(segment_report_id=r["segment_report_id"], delivery_id=r["delivery_id"],
                segment_start_ms=r["segment_start_ms"], segment_end_ms=r["segment_end_ms"],
                playbacks_at_start=r["playbacks_at_start"], playbacks_at_end=r["playbacks_at_end"],
                cta_clicks=r["cta_clicks"], reported_on=date.fromisoformat(r["reported_on"]),
                provenance=self._provenance("video_segment_metrics.sqlite", "video_segment_metrics", r["segment_report_id"],
                    campaign_id=req.campaign_id, case_id=case_id, delivery_id=r["delivery_id"],
                    reported_on=date.fromisoformat(r["reported_on"]))) for r in rows)
        return result

    def close(self) -> None:
        for conn in self._connections.values():
            conn.close()
        self._connections.clear()

    def __enter__(self) -> "EvidenceStore":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
