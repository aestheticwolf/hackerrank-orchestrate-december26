"""Read-only regression checks for the supplied dataset's documented links."""
from __future__ import annotations

import csv
import sqlite3
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset"


def connect_readonly(name: str) -> sqlite3.Connection:
    path = (DATA / f"{name}.sqlite").resolve()
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def test_scored_requests_have_unique_ids_and_scopes() -> None:
    with (DATA / "marketing_requests.csv").open(encoding="utf-8-sig", newline="") as handle:
        requests = list(csv.DictReader(handle))
    assert len(requests) == 500
    request_ids = [row["case_id"] for row in requests]
    assert len(set(request_ids)) == len(request_ids)

    with connect_readonly("case_scopes") as db:
        scoped_ids = {row[0] for row in db.execute("SELECT DISTINCT case_id FROM case_scopes")}
    assert set(request_ids) <= scoped_ids


def test_delivery_ads_and_reporting_ids_resolve() -> None:
    names = ["ads", "case_scopes", "delivery_report", "outcome_reports", "secondary_reports",
             "ad_limits", "ab_tests", "video_segment_metrics"]
    dbs = {name: connect_readonly(name) for name in names}
    try:
        scopes = {r[0] for r in dbs["case_scopes"].execute("SELECT scope_id FROM case_scopes")}
        ads = {r[0] for r in dbs["ads"].execute("SELECT ad_id FROM ads")}
        deliveries = list(dbs["delivery_report"].execute("SELECT delivery_id, scope_id, ad_id FROM delivery_report"))
        delivery_ids = {r["delivery_id"] for r in deliveries}
        assert all(r["scope_id"] in scopes and r["ad_id"] in ads for r in deliveries)

        for name, table in [("outcome_reports", "outcome_reports"), ("secondary_reports", "secondary_reports"),
                            ("ab_tests", "ab_tests"), ("video_segment_metrics", "video_segment_metrics")]:
            refs = {r[0] for r in dbs[name].execute(f"SELECT DISTINCT delivery_id FROM {table}")}
            assert refs <= delivery_ids, name

        for row in dbs["ad_limits"].execute("SELECT scope_id, ad_id FROM ad_limits"):
            assert row["scope_id"] is None or row["scope_id"] in scopes
            assert row["ad_id"] is None or row["ad_id"] in ads
    finally:
        for db in dbs.values():
            db.close()


def test_every_request_campaign_has_a_client_brand_and_brief() -> None:
    with (DATA / "marketing_requests.csv").open(encoding="utf-8-sig", newline="") as handle:
        campaigns = {row["campaign_id"] for row in csv.DictReader(handle)}
    with connect_readonly("ads") as db:
        client_brands = {
            campaign: {row[0] for row in db.execute(
                "SELECT DISTINCT brand FROM ads WHERE campaign_id=? AND ad_source='campaign'", (campaign,)
            )}
            for campaign in campaigns
        }
    def key(value: str) -> str:
        value = value.replace("&", " and ")
        decomposed = unicodedata.normalize("NFKD", value.casefold())
        return "".join(char for char in decomposed if char.isalnum())

    brief_names = {key(p.stem) for p in (DATA / "campaign_briefs").glob("*.md")}
    assert len(brief_names) == 30
    assert all(client_brands.values())
    aliases = {"barnesnoble": "barnesandnoble", "atandt": "att"}
    for campaign, brands in client_brands.items():
        resolved = {aliases.get(key(brand), key(brand)) for brand in brands}
        matching = [p for p in (DATA / "campaign_briefs").glob("*.md") if key(p.stem) in resolved]
        assert len(matching) == 1, (campaign, brands)
        assert f"`{campaign}`" in matching[0].read_text(encoding="utf-8")


def test_reported_on_cutoff_excludes_future_reports() -> None:
    """A concrete cutoff must not admit a report recorded after it."""
    cutoff = "2026-06-05"
    with connect_readonly("outcome_reports") as db:
        all_rows = list(db.execute("SELECT reported_on FROM outcome_reports"))
        eligible = list(db.execute("SELECT reported_on FROM outcome_reports WHERE reported_on<=?", (cutoff,)))
    assert eligible
    assert all(row["reported_on"] <= cutoff for row in eligible)
    assert len(eligible) < len(all_rows)


def test_report_settlement_is_separate_from_reported_cutoff() -> None:
    """Interim observations before cutoff can still settle after the cutoff."""
    with connect_readonly("outcome_reports") as db:
        count = db.execute(
            "SELECT count(*) FROM outcome_reports WHERE reported_on<=? AND settles_on>?",
            ("2026-06-15", "2026-06-15"),
        ).fetchone()[0]
    assert count > 0


def test_campaign_brief_lookup_does_not_assume_numeric_filename() -> None:
    """The source catalog client brand, not campaign_XX, names the brief."""
    with connect_readonly("ads") as db:
        brand = db.execute(
            "SELECT brand FROM ads WHERE campaign_id=? AND ad_source='campaign' LIMIT 1", ("campaign_03",)
        ).fetchone()[0]
    assert brand.casefold() == "starbucks"
    assert (DATA / "campaign_briefs" / f"{brand.casefold()}.md").is_file()
    assert not (DATA / "campaign_briefs" / "03.md").exists()

