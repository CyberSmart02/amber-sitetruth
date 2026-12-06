"""End-to-end checks on the sample project, offline (script transcripts + OCR + fake extractor)."""

from datetime import datetime, timezone

import pytest
import yaml

from sitetruth.pipeline import SiteTruth, parse_time
from sitetruth.schemas import Verdict
from sitetruth.vision import tesseract_available

from .conftest import SAMPLE
from .fakes import FakeExtractorModel

pytestmark = pytest.mark.skipif(not tesseract_available(), reason="tesseract not installed")

NOW = datetime(2026, 12, 5, 6, 0, tzinfo=timezone.utc)


def ingest_all(st: SiteTruth):
    spec = yaml.safe_load((SAMPLE / "recordings" / "scripts.yaml").read_text())
    reports = {}
    for rec in sorted(spec["recordings"], key=lambda r: parse_time(r["ingest_at"])):
        reports[rec["id"]] = st.ingest_recording(
            SAMPLE / "recordings" / rec["file"], rec["started_at"], rec["ingest_at"], rec["device_id"]
        )
    return reports


@pytest.fixture(scope="module")
def agent():
    st = SiteTruth(SAMPLE, model=FakeExtractorModel(), vision="ocr", transcriber="script", clock=lambda: NOW)
    reports = ingest_all(st)
    return st, reports


def test_ingest_reports(agent):
    _, reports = agent
    w3 = reports["walk_03_l4"]
    assert {(d.item_tag, d.value) for d in w3.decisions_stored} == {("CH-2", "L4-PR"), ("AHU-3", "L4-PR")}
    assert [f.reason for f in w3.flagged] == ["NEGATED_IN_QUOTE"]
    c5 = reports["call_05_fans"]
    assert [(d.item_tag, d.value) for d in c5.decisions_stored] == [("EF-4", "EF-45")]
    assert any(f.reason == "UNKNOWN_ITEM" and f.detail["item_tag"] == "CT-9" for f in c5.flagged)


def test_reingest_is_idempotent(agent):
    st, _ = agent
    rep = st.ingest_recording(SAMPLE / "recordings" / "walk_03_l4.mp3", "2026-11-28T14:30:00+05:30",
                              "2026-12-05T10:00:00+05:30")
    assert rep.decisions_stored == [] and rep.flagged[0].reason == "ALREADY_INGESTED"
    assert len([r for r in st.store.audit("CH-2") if r.value == "L4-PR"]) == 1


CASES = yaml.safe_load((SAMPLE / "cases.yaml").read_text())["cases"]
PHOTOS = {p["file"]: p for p in yaml.safe_load((SAMPLE / "photos" / "manifest.yaml").read_text())["photos"]}


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_planted_cases(agent, case):
    st, _ = agent
    meta = PHOTOS[case["photo"]]
    r = st.check_here(SAMPLE / "photos" / case["photo"], meta["observed_at"], meta["device_id"],
                      valid_at=case.get("valid_at"), knowledge_as_of=case.get("knowledge_as_of"))
    codes = {f.code for f in r.findings}
    assert r.verdict == Verdict(case["expect"]["verdict"]), (r.verdict, codes, [f.message for f in r.findings])
    assert set(case["expect"].get("codes", [])) <= codes, codes
    assert not (set(case["expect"].get("absent", [])) & codes), codes
    # every answer carries its sources, and the photo is always one of them
    assert r.sources and r.sources[0].kind == "photo"
    for f in r.findings:
        if f.code not in ("PERSON_IN_FRAME", "NO_PLANNED_LOCATION"):
            assert f.sources, f.code
    if r.verdict is not Verdict.OK:
        assert r.needs_human and r.actions


def test_wrong_room_cites_the_moment_in_the_recording(agent):
    st, _ = agent
    r = st.check_here(SAMPLE / "photos" / "ch2_l3.jpg", "2026-12-04T09:20:00+05:30", "CAM-01")
    wrong = next(f for f in r.findings if f.code == "WRONG_LOCATION")
    rec = [s for s in wrong.sources if s.kind == "recording"][0]
    assert rec.ref == "walk_03_l4.mp3" and rec.locator.startswith("00:16")
    assert "level four plant room" in rec.quote
    upd = [a for a in r.actions if a.type == "update_record"]
    assert any(a.target.startswith("equipment_schedule.csv") for a in upd)
    assert any("M-401" in a.target for a in upd) and any("M-301" in a.target for a in upd)
    assert all(a.payload.get("requires_approval") for a in upd)


def test_what_was_decided_now_and_then(agent):
    st, _ = agent
    now = st.what_was_decided("CH-02")
    assert now["current"]["install_location"][0]["value"] == "L4-PR"
    assert "out of date" in now["summary"]
    then = st.what_was_decided("CH-2", valid_at="2026-12-02T09:00:00+05:30",
                               knowledge_as_of="2026-12-02T18:00:00+05:30")
    assert then["current"]["install_location"][0]["value"] == "L3-PR"
    unknown = st.what_was_decided("CT-9")
    assert unknown["matched"] is False
