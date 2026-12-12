from __future__ import annotations

import csv
import json
import os
import shutil
import sqlite3
import sys
from datetime import timedelta
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
DATA = ROOT / "dataset"
sys.path.insert(0, str(CODE))

from evidence import EvidenceStore, build_evidence_tool_registry
from evidence.models import CaseArgs
from evidence.store import (AmbiguousCaseError, BriefResolutionError, EvidenceDataError,
                            UnsafeMediaPathError, UnknownCaseError)
from provider.ollama_provider import InvalidResponseError, OllamaConfig, OllamaProvider, UnknownToolError


@pytest.fixture()
def store():
    instance = EvidenceStore(DATA)
    try:
        yield instance
    finally:
        instance.close()


def case_for_campaign(store: EvidenceStore, campaign_id: str) -> str:
    return next(case_id for case_id in store.case_ids if store.request(case_id).campaign_id == campaign_id)


def test_csv_validation_unknown_and_duplicate_case_ids(store, tmp_path):
    assert len(store.case_ids) == 500
    with pytest.raises(UnknownCaseError, match="Unknown case_id"):
        store.request("case_does_not_exist")

    src = DATA / "marketing_requests.csv"
    with src.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    duplicate_file = tmp_path / "marketing_requests.csv"
    with duplicate_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(rows[0])
        writer.writerow(rows[1])
        writer.writerow(rows[1])
    with pytest.raises(AmbiguousCaseError, match="Duplicate case_id"):
        EvidenceStore(duplicate_file.parent)


def test_all_databases_are_opened_read_only(store):
    assert len(store._connections) == 8
    for conn in store._connections.values():
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError, match="readonly|read-only"):
            conn.execute("CREATE TABLE must_not_be_created(x)")


def test_all_thirty_campaign_briefs_resolve_and_barnes_noble_is_normalized(store):
    campaigns = {store.request(case).campaign_id for case in store.case_ids}
    assert len(campaigns) == 30
    resolved = {}
    for campaign_id in campaigns:
        result = store.get_campaign_brief(case_for_campaign(store, campaign_id))
        assert result.campaign_id == campaign_id
        assert campaign_id in result.markdown
        assert result.provenance.relative_path == result.relative_path
        resolved[campaign_id] = result.relative_path
    case_id = case_for_campaign(store, "campaign_11")
    assert store.get_campaign_brief(case_id).relative_path == "campaign_briefs/barnes-and-noble.md"


def test_campaign_brief_symlink_escape_is_rejected(tmp_path, store):
    clone = tmp_path / "dataset"
    shutil.copytree(DATA, clone)
    case_id = case_for_campaign(store, "campaign_11")
    brief = clone / "campaign_briefs" / "barnes-and-noble.md"
    brief.unlink()
    outside = tmp_path / "outside.md"
    outside.write_text("campaign_11", encoding="utf-8")
    try:
        os.symlink(outside, brief)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlink creation is unavailable in this environment: {exc}")
    with EvidenceStore(clone) as cloned_store:
        with pytest.raises(BriefResolutionError, match="escapes campaign_briefs"):
            cloned_store.get_campaign_brief(case_id)


def test_case_scope_preserves_eligibility_and_unassigned_records(store):
    result = store.get_case_scope("case_36")
    assert result.request.case_id == "case_36"
    assert result.request.campaign_id == "campaign_02"
    assert {record.scope_kind for record in result.scopes} == {"eligible"}
    assert all((r.scope_kind == "eligible") == r.eligible for r in result.scopes)
    ineligible_case = next(case for case in store.case_ids
                           if any(r.scope_kind == "ineligible" for r in store.get_case_scope(case).scopes))
    assert any(r.scope_kind == "ineligible" and r.eligible is False
               for r in store.get_case_scope(ineligible_case).scopes)
    assert result.unassigned_scopes == []
    assert all(r.case_id == "case_36" and r.provenance.case_id == "case_36" for r in result.scopes)
    raw_unassigned = store._connections["case_scopes"].execute(
        "SELECT * FROM case_scopes WHERE case_id IS NULL LIMIT 1").fetchone()
    diagnostic = store._scope_records([dict(raw_unassigned)], result.request)[0]
    assert diagnostic.scope_kind == "unassigned" and diagnostic.case_id is None
    assert diagnostic.provenance.case_id is None and diagnostic.provenance.campaign_id is None


def test_case_scopes_and_deliveries_do_not_leak_across_cases(store):
    first, second = "case_36", "case_43"
    first_scopes = {r.scope_id for r in store.get_case_scope(first).scopes}
    second_scopes = {r.scope_id for r in store.get_case_scope(second).scopes}
    assert first_scopes.isdisjoint(second_scopes)
    first_deliveries = store.get_delivery_evidence(first)
    second_deliveries = store.get_delivery_evidence(second)
    assert all(r.scope_id in first_scopes and r.provenance.case_id == first for r in first_deliveries)
    assert all(r.scope_id in second_scopes and r.provenance.case_id == second for r in second_deliveries)
    assert {r.delivery_id for r in first_deliveries}.isdisjoint({r.delivery_id for r in second_deliveries})


def test_campaign_ads_separate_peer_ads_and_candidates(store):
    result = store.get_campaign_ads(case_for_campaign(store, "campaign_02"))
    assert result.campaign_ads and result.peer_ads
    assert all(ad.ad_source == "campaign" and ad.allocation_candidate for ad in result.campaign_ads)
    assert all(ad.ad_source == "peer" and not ad.allocation_candidate for ad in result.peer_ads)
    assert {ad.brand for ad in result.peer_ads} == {"Best Buy"}


def test_media_gallery_missing_file_and_path_escape_handling(store):
    dailyobjects = store.get_campaign_ads(case_for_campaign(store, "campaign_07"))
    gallery = [ad for ad in dailyobjects.campaign_ads if len(ad.media_assets) == 8]
    assert gallery and all(asset.exists for asset in gallery[0].media_assets)
    missing = store._media_assets("media/not-present/no-file.jpg")
    assert len(missing) == 1 and not missing[0].exists and missing[0].status == "missing"
    with pytest.raises(UnsafeMediaPathError):
        store._media_assets("media/../../outside.jpg")
    with pytest.raises(UnsafeMediaPathError):
        store._media_assets("../marketing_requests.csv")


def test_constraints_match_exact_case_scope_and_ad_and_flag_conflicts(store):
    case_id = "case_50"
    request = store.request(case_id)
    scope_ids = {r.scope_id for r in store.get_case_scope(case_id).scopes}
    campaign_ad_ids = {r.ad_id for r in store.get_campaign_ads(case_id).campaign_ads}
    records = store.get_ad_constraints(case_id)
    assert records
    assert all(r.scope_id in scope_ids and r.ad_id in campaign_ad_ids for r in records)
    assert all(r.effective_on <= request.as_of and r.reported_on <= request.as_of for r in records)
    assert any(r.target_status == "conflicting" for r in records)
    conflicting = [r for r in records if r.target_status == "conflicting"]
    assert len({(r.scope_id, r.ad_id) for r in conflicting}) < len(conflicting)
    exact_scope_ids = tuple(sorted(scope_ids))
    exact_ad_ids = tuple(sorted(campaign_ad_ids))
    raw_rows = []
    for s_offset in range(0, len(exact_scope_ids), 300):
        ss = exact_scope_ids[s_offset:s_offset + 300]
        for a_offset in range(0, len(exact_ad_ids), 300):
            aa = exact_ad_ids[a_offset:a_offset + 300]
            raw_rows.extend(store._connections["ad_limits"].execute(
                "SELECT limit_id FROM ad_limits WHERE scope_id IN (" + ",".join("?" for _ in ss) +
                ") AND ad_id IN (" + ",".join("?" for _ in aa) +
                ") AND effective_on<=? AND reported_on<=?",
                (*ss, *aa, request.as_of.isoformat(), request.as_of.isoformat())).fetchall())
    assert {r.limit_id for r in records} == {r[0] for r in raw_rows}


def test_delivery_evidence_is_case_scoped_and_cutoff_filtered(store):
    request = store.request("case_36")
    scope_ids = {r.scope_id for r in store.get_case_scope("case_36").scopes}
    records = store.get_delivery_evidence("case_36")
    assert records
    assert all(r.scope_id in scope_ids and r.delivery_date <= request.as_of for r in records)
    assert all(r.provenance.delivery_id == r.delivery_id and r.provenance.ad_id == r.ad_id for r in records)
    assert all(r.request_campaign_match for r in records)


def test_delivery_date_cutoff_excludes_future_delivery_in_temporary_copy(store, tmp_path):
    case_id = "case_36"
    request = store.request(case_id)
    delivery_id = store.get_delivery_evidence(case_id)[0].delivery_id
    clone = tmp_path / "dataset"
    shutil.copytree(DATA, clone)
    conn = sqlite3.connect(clone / "delivery_report.sqlite")
    conn.execute("UPDATE delivery_report SET delivery_date=? WHERE delivery_id=?",
                 ((request.as_of + timedelta(days=1)).isoformat(), delivery_id))
    conn.commit()
    conn.close()
    with EvidenceStore(clone) as cloned_store:
        assert all(row.delivery_id != delivery_id for row in cloned_store.get_delivery_evidence(case_id))


def test_outcome_cutoff_pending_and_repeats_are_preserved(store):
    pending = store.get_outcome_evidence("case_58")
    assert any(r.status == "pending" and r.count is None and r.settles_on > store.request("case_58").as_of
               for r in pending)
    repeated = store.get_outcome_evidence("case_43")
    assert any(r.status == "unknown" and r.measurement_availability == "measured" for r in repeated)
    assert len({r.report_id for r in repeated}) == len(repeated)
    assert len({(r.delivery_id, r.event, r.stage) for r in repeated}) < len(repeated)
    assert all(r.reported_on <= store.request("case_43").as_of for r in repeated)
    assert all(r.provenance.source_db == "outcome_reports.sqlite" for r in repeated)
    eligible_delivery_ids = {r.delivery_id for r in store.get_delivery_evidence("case_58")}
    later_rows = store._connections["outcome_reports"].execute(
        "SELECT report_id FROM outcome_reports WHERE delivery_id IN (" +
        ",".join("?" for _ in eligible_delivery_ids) + ") AND reported_on>?",
        (*eligible_delivery_ids, store.request("case_58").as_of.isoformat())).fetchall()
    assert later_rows
    assert not ({row[0] for row in later_rows} & {r.report_id for r in pending})


def _case_for_delivery(store, delivery_id):
    scope = store._connections["delivery_report"].execute(
        "SELECT scope_id FROM delivery_report WHERE delivery_id=?", (delivery_id,)).fetchone()[0]
    row = store._connections["case_scopes"].execute(
        "SELECT case_id FROM case_scopes WHERE scope_id=? AND case_id IS NOT NULL", (scope,)).fetchone()
    return row[0] if row is not None and row[0] in store.case_ids else None


def test_outcome_reports_keep_measurement_and_settlement_uncertainty_separate(store):
    for report_id, expected_status in (("outcome-report_5211", "unknown"),
                                       ("outcome-report_4211", "partial_window")):
        row = store._connections["outcome_reports"].execute(
            "SELECT delivery_id FROM outcome_reports WHERE report_id=?", (report_id,)).fetchone()
        case_id = _case_for_delivery(store, row["delivery_id"])
        record = next(r for r in store.get_outcome_evidence(case_id) if r.report_id == report_id)
        assert record.count is not None
        assert record.measurement_availability == "measured"
        assert record.status == expected_status
        assert record.status != "settled"
    rolling = store._connections["outcome_reports"].execute(
        "SELECT measurement_definition FROM outcome_reports WHERE report_id='outcome-report_5211'").fetchone()[0]
    assert "Rolling 14-day" in rolling and "pending model checks" in rolling


def test_outcome_missing_measurements_distinguish_pending_and_expired(store):
    from datetime import date
    rows = [row for row in store._connections["outcome_reports"].execute(
        "SELECT report_id,delivery_id,settles_on FROM outcome_reports WHERE count IS NULL AND settles_on IS NOT NULL")
            if _case_for_delivery(store, row["delivery_id"]) is not None]
    future = next(row for row in rows if store.request(_case_for_delivery(store, row["delivery_id"])).as_of
                  < date.fromisoformat(row["settles_on"]))
    pending = next(r for r in store.get_outcome_evidence(_case_for_delivery(store, future["delivery_id"]))
                   if r.report_id == future["report_id"])
    assert pending.status == "pending" and pending.measurement_availability == "unavailable"
    expired = next(row for row in rows if store.request(_case_for_delivery(store, row["delivery_id"])).as_of
                   >= date.fromisoformat(row["settles_on"]))
    unavailable = next(r for r in store.get_outcome_evidence(_case_for_delivery(store, expired["delivery_id"]))
                       if r.report_id == expired["report_id"])
    assert unavailable.status == "unavailable" and unavailable.measurement_availability == "unavailable"


def test_secondary_repeats_are_individual_and_never_pooled(store):
    row = next(row for row in store._connections["secondary_reports"].execute(
        "SELECT delivery_id,metric FROM secondary_reports GROUP BY delivery_id,metric HAVING COUNT(*)>1")
               if _case_for_delivery(store, row["delivery_id"]) is not None)
    case_id = _case_for_delivery(store, row["delivery_id"])
    records = [r for r in store.get_secondary_metric_evidence(case_id)
               if r.delivery_id == row["delivery_id"] and r.metric == row["metric"]]
    assert len(records) > 1
    assert len({r.report_id for r in records}) == len(records)
    assert all(r.status != "settled" for r in records)
    assert len({(r.numerator, r.denominator) for r in records}) > 1


def test_secondary_measured_pending_and_expired_settlement_states(store, tmp_path):
    from datetime import date
    measured_row = next(row for row in store._connections["secondary_reports"].execute(
        "SELECT report_id,delivery_id FROM secondary_reports WHERE numerator IS NOT NULL AND denominator>0 AND settles_on IS NULL")
                        if _case_for_delivery(store, row["delivery_id"]) is not None)
    measured = next(r for r in store.get_secondary_metric_evidence(_case_for_delivery(store, measured_row["delivery_id"]))
                    if r.report_id == measured_row["report_id"])
    assert measured.measurement_availability == "measured" and measured.status == "unknown"

    rows = [row for row in store._connections["secondary_reports"].execute(
        "SELECT report_id,delivery_id,settles_on FROM secondary_reports WHERE numerator IS NULL AND settles_on IS NOT NULL")
            if _case_for_delivery(store, row["delivery_id"]) is not None]
    future = next(row for row in rows if store.request(_case_for_delivery(store, row["delivery_id"])).as_of
                  < date.fromisoformat(row["settles_on"]))
    pending = next(r for r in store.get_secondary_metric_evidence(_case_for_delivery(store, future["delivery_id"]))
                   if r.report_id == future["report_id"])
    assert pending.status == "pending" and pending.measurement_availability == "unavailable"
    expired = future
    expired_case = _case_for_delivery(store, expired["delivery_id"])
    clone = tmp_path / "expired-settlement-dataset"
    shutil.copytree(DATA, clone)
    request_path = clone / "marketing_requests.csv"
    with request_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        request_rows = list(reader)
    for request_row in request_rows:
        if request_row["case_id"] == expired_case:
            request_row["as_of"] = expired["settles_on"]
    with request_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(request_rows)
    with EvidenceStore(clone) as cloned_store:
        unavailable = next(r for r in cloned_store.get_secondary_metric_evidence(expired_case)
                           if r.report_id == expired["report_id"])
    assert unavailable.status == "unavailable" and unavailable.measurement_availability == "unavailable"


def test_secondary_cutoff_denominator_and_pending_are_preserved(store):
    records = store.get_secondary_metric_evidence("case_85")
    assert any(r.status == "pending" and r.numerator is None and r.denominator is not None for r in records)
    assert all(r.reported_on <= store.request("case_85").as_of for r in records)
    assert all(r.window_days >= 0 and r.provenance.record_id == r.report_id for r in records)
    assert all(r.status != "settled" or (r.numerator is not None and r.denominator not in (None, 0))
               for r in records)


def test_ab_and_video_evidence_keep_ids_cutoffs_and_provenance(store):
    ab_case = "case_52"
    ab = store.get_ab_test_evidence(ab_case)
    groups = {}
    for record in ab:
        groups.setdefault(record.comparison_id, {}).setdefault(record.arm_id, set()).add(record.delivery_id)
    assert any(len(arms) > 1 and any(len(deliveries) > 1 for deliveries in arms.values())
               for arms in groups.values())
    video_case = next(case for case in store.case_ids if store.get_video_segment_evidence(case))
    request = store.request(ab_case)
    video_request = store.request(video_case)
    video = store.get_video_segment_evidence(video_case)
    assert video
    assert len({(r.comparison_id, r.arm_id, r.delivery_id) for r in ab}) == len(ab)
    assert all(r.reported_on <= request.as_of and r.provenance.record_id ==
               f"{r.comparison_id}:{r.arm_id}:{r.delivery_id}" for r in ab)
    assert all(r.reported_on <= video_request.as_of and r.is_outcome_evidence is False for r in video)
    assert all(r.provenance.record_id == r.segment_report_id for r in video)


def test_registered_tools_are_allowlisted_validate_arguments_and_serialize(store):
    registry = build_evidence_tool_registry(store)
    names = {definition["function"]["name"] for definition in registry.definitions()}
    assert names == {
        "get_case_scope", "get_campaign_brief", "get_campaign_ads", "get_ad_constraints",
        "get_delivery_evidence", "get_outcome_evidence", "get_secondary_metric_evidence",
        "get_ab_test_evidence", "get_video_segment_evidence",
    }
    result = registry.execute("get_campaign_brief", {"case_id": case_for_campaign(store, "campaign_11")})
    encoded = OllamaProvider._serialize_tool_result(result, tool_name="get_campaign_brief")
    payload = json.loads(encoded)
    assert payload["relative_path"] == "campaign_briefs/barnes-and-noble.md"
    assert payload["provenance"]["source_db"] == "campaign_briefs"
    with pytest.raises(InvalidResponseError, match="Invalid arguments"):
        registry.execute("get_case_scope", {"case_id": "../../unknown"})
    with pytest.raises(UnknownToolError, match="unregistered tool"):
        registry.execute("run_shell", {"case_id": "case_36"})

    class FakeClient:
        def __init__(self):
            self.calls = []
            tool_call = type("ToolCall", (), {"function": type("Function", (), {
                "name": "get_campaign_brief", "arguments": {"case_id": case_for_campaign(store, "campaign_11")}})()})()
            self.responses = [
                type("Response", (), {"message": type("Message", (), {
                    "role": "assistant", "content": "", "tool_calls": [tool_call]})()})(),
                type("Response", (), {"message": type("Message", (), {
                    "role": "assistant", "content": "brief received", "tool_calls": []})()})(),
            ]

        def chat(self, **kwargs):
            self.calls.append(kwargs)
            return self.responses.pop(0)

    client = FakeClient()
    provider = OllamaProvider(OllamaConfig(max_retries=0), client)
    round_trip = provider.run_tools([{"role": "user", "content": "retrieve brief"}], registry)
    assert round_trip["response"].message.content == "brief received"
    returned_tool = round_trip["messages"][-2]
    assert returned_tool["role"] == "tool"
    tool_payload = json.loads(returned_tool["content"])
    assert tool_payload["provenance"]["record_id"] == "campaign_briefs/barnes-and-noble.md"


def test_missing_brief_and_missing_report_are_explicit_without_source_mutation(tmp_path, store):
    clone = tmp_path / "dataset"
    shutil.copytree(DATA, clone)
    case_id = case_for_campaign(store, "campaign_11")
    (clone / "campaign_briefs" / "barnes-and-noble.md").unlink()
    with EvidenceStore(clone) as cloned_store:
        with pytest.raises(BriefResolutionError, match="Expected one brief"):
            cloned_store.get_campaign_brief(case_id)

    delivery_id = store.get_delivery_evidence("case_36")[0].delivery_id
    conn = sqlite3.connect(clone / "outcome_reports.sqlite")
    conn.execute("DELETE FROM outcome_reports WHERE delivery_id=?", (delivery_id,))
    conn.commit()
    conn.close()
    with EvidenceStore(clone) as cloned_store:
        assert all(r.delivery_id != delivery_id for r in cloned_store.get_outcome_evidence("case_36"))

    ad_id = store.get_delivery_evidence("case_36")[0].ad_id
    conn = sqlite3.connect(clone / "ads.sqlite")
    conn.execute("DELETE FROM ads WHERE ad_id=?", (ad_id,))
    conn.commit()
    conn.close()
    with EvidenceStore(clone) as cloned_store:
        with pytest.raises(EvidenceDataError, match="unresolved scope or ad"):
            cloned_store.get_delivery_evidence("case_36")


def test_store_uses_copied_database_for_malformed_media_path(tmp_path):
    copied = tmp_path / "dataset"
    shutil.copytree(DATA, copied)
    db_path = copied / "ads.sqlite"
    conn = sqlite3.connect(db_path)
    campaign_id = conn.execute("SELECT campaign_id FROM ads WHERE ad_source='campaign' LIMIT 1").fetchone()[0]
    conn.execute("UPDATE ads SET media_path=? WHERE ad_id=(SELECT ad_id FROM ads WHERE campaign_id=? AND ad_source='campaign' LIMIT 1)",
                 ("media/../../escape.jpg", campaign_id))
    conn.commit()
    conn.close()
    with EvidenceStore(copied) as clone:
        case_id = case_for_campaign(clone, campaign_id)
        with pytest.raises(EvidenceDataError):
            clone.get_campaign_ads(case_id)
