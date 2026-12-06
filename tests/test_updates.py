"""Record updates: drafted at ingest, queued once, approved by a person, layered over the records."""

import asyncio
import hashlib
from datetime import datetime, timedelta, timezone

import pytest

from sitetruth import mcp_server
from sitetruth.pipeline import SiteTruth, parse_time
from sitetruth.schemas import Attribute, Decision, SourceRef, Verdict
from sitetruth.updates import reconcile
from sitetruth.vision import tesseract_available

from .conftest import SAMPLE
from .fakes import FakeExtractorModel
from .test_pipeline import ingest_all

pytestmark = pytest.mark.skipif(not tesseract_available(), reason="tesseract not installed")
T = parse_time


@pytest.fixture
def agent():
    clock = {"now": T("2026-12-04T09:25:00+05:30")}
    st = SiteTruth(SAMPLE, model=FakeExtractorModel(), vision="ocr", transcriber="script",
                   clock=lambda: clock["now"])
    reports = ingest_all(st)
    return st, reports, clock


def _keys(updates):
    return {(u.item_tag, u.target, u.op, u.to_value) for u in updates}


def test_updates_are_drafted_the_day_the_decision_arrives(agent):
    st, reports, _ = agent
    assert reports["walk_01_l3"].record_updates == []  # agrees with the schedule
    ef4 = [u for u in reports["call_05_fans"].record_updates if u.item_tag == "EF-4"]
    assert [(u.target, u.from_value, u.to_value) for u in ef4] == [("PO-1044 line 1", "EF-40", "EF-45")] or \
        [(u.from_value, u.to_value) for u in ef4] == [("EF-40", "EF-45")]
    assert ef4[0].proposed_at == T("2026-12-01T10:00:00+05:30")
    ch2 = [u for u in reports["walk_03_l4"].record_updates if u.item_tag == "CH-2"]
    assert {(u.record, u.op) for u in ch2} == {("equipment_schedule", "set"), ("drawing", "remove"),
                                              ("drawing", "add")}
    assert all(u.proposed_at == T("2026-12-03T10:00:00+05:30") for u in ch2)  # before the 4 Dec photo
    assert all(u.because.ref == "walk_03_l4.mp3" and u.because.locator.startswith("00:16") for u in ch2)
    assert all(u.record_source is not None and u.status == "pending" for u in ch2)


def test_photo_check_links_to_the_queue_without_duplicates(agent):
    st, _, _ = agent
    before = st.record_updates(None)
    for _ in range(2):
        r = st.check_here(SAMPLE / "photos" / "ch2_l3.jpg", "2026-12-04T09:20:00+05:30")
    assert r.verdict is Verdict.HOLD
    ids = {a.payload["update_id"] for a in r.actions if a.type == "update_record"}
    assert ids == {u.id for u in before if u.item_tag == "CH-2"}
    assert len(st.record_updates(None)) == len(before)


def test_approved_updates_clear_the_stale_record_and_cite_the_approval(agent):
    st, _, clock = agent
    clock["now"] = T("2026-12-04T09:40:00+05:30")
    for u in st.record_updates(item="CH-2"):
        st.decide_record_update(u.id, True, "Project Engineer", "Agreed on the walk.")
    clock["now"] = T("2026-12-04T11:10:00+05:30")
    r = st.check_here(SAMPLE / "photos" / "ch2_l4.jpg", "2026-12-04T11:05:00+05:30")
    assert r.verdict is Verdict.OK and "STALE_RECORD" not in {f.code for f in r.findings}
    sched = [s for s in r.sources if s.kind == "equipment_schedule"]
    assert sched and "amended by SiteTruth update #" in sched[0].locator and "project engineer" in sched[0].locator
    # the same photo, as known before the approval, still shows the stale schedule
    then = st.check_here(SAMPLE / "photos" / "ch2_l4.jpg", "2026-12-04T11:05:00+05:30",
                         knowledge_as_of="2026-12-04T09:30:00+05:30")
    assert "STALE_RECORD" in {f.code for f in then.findings}
    # what_was_decided reads the amended records; the CSV-backed base records are untouched
    assert "out of date" not in st.what_was_decided("CH-2")["summary"]
    assert st.records.schedule["CH-2"].room_tag == "L3-PR"
    # the other pending updates (EF-4) were not touched
    assert {u.item_tag for u in st.record_updates("pending")} == {"EF-4"}


def test_approving_the_schedule_alone_keeps_the_drawing_updates_pending(agent):
    st, _, _ = agent
    sched = next(u for u in st.record_updates(item="CH-2") if u.record == "equipment_schedule")
    st.decide_record_update(sched.id, True, "project engineer")
    assert {(u.key, u.op) for u in st.record_updates("pending", "CH-2")} == {("M-301", "remove"), ("M-401", "add")}
    r = st.check_here(SAMPLE / "photos" / "ch2_l4.jpg", "2026-12-04T11:05:00+05:30")
    stale = [f for f in r.findings if f.code == "STALE_RECORD"]
    assert stale and stale[0].message.startswith("Drawing M-301, M-401 does not show CH-2 in L4-PR")


def test_csv_files_are_never_rewritten(agent):
    st, _, clock = agent
    path = SAMPLE / "equipment_schedule.csv"
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    for u in st.record_updates():
        st.decide_record_update(u.id, True, "project engineer")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == h


def test_only_pending_updates_can_be_decided_and_a_role_is_required(agent):
    st, _, _ = agent
    u = st.record_updates(item="CH-2")[0]
    with pytest.raises(ValueError, match="role"):
        st.decide_record_update(u.id, True, "  ")
    st.decide_record_update(u.id, False, "project engineer", "Wait for the structural report.")
    with pytest.raises(ValueError, match="already rejected"):
        st.decide_record_update(u.id, True, "project engineer")
    with pytest.raises(ValueError, match="No record update"):
        st.decide_record_update(9999, True, "project engineer")
    # a rejected update is not proposed again for the same decision
    reconcile(st.records_at, st.store, T("2026-12-04T10:00:00+05:30"))
    assert u.id not in {x.id for x in st.record_updates("pending")}
    assert sum(1 for x in st.record_updates(None) if x.dedupe_key() == u.dedupe_key()) == 1


def _say(st, item, value, said, known, ref="walk_09.mp3", locator="00:05.0-00:08.0"):
    d = Decision(item_tag=item, attribute=Attribute.install_location, value=value, valid_from=T(said),
                 speaker_role="site manager", confidence=0.9,
                 source=SourceRef(kind="recording", ref=ref, locator=locator, quote=f"{item} goes to {value}."))
    st.store.assert_decision(d, T(known))
    return reconcile(st.records_at, st.store, T(known))


def test_a_superseding_decision_withdraws_the_old_updates(agent):
    st, _, _ = agent
    old = {u.id for u in st.record_updates(item="CH-2")}
    pending, _ = _say(st, "CH-2", "L3-PR", "2026-12-04T08:00:00+05:30", "2026-12-04T08:30:00+05:30")
    assert not old & {u.id for u in pending}  # schedule already says L3-PR: nothing left to change
    withdrawn = st.record_updates("withdrawn", "CH-2")
    assert {u.id for u in withdrawn} == old and all(u.decided_by == "sitetruth" for u in withdrawn)
    with pytest.raises(ValueError, match="already withdrawn"):
        st.decide_record_update(next(iter(old)), True, "project engineer")


def test_approval_is_refused_once_the_decision_has_been_superseded(agent):
    st, _, clock = agent
    u = st.record_updates(item="CH-2")[0]
    _say(st, "CH-2", "L3-PR", "2026-12-04T08:00:00+05:30", "2026-12-04T09:00:00+05:30")
    with pytest.raises(ValueError, match="already withdrawn"):
        st.decide_record_update(u.id, True, "project engineer")


def test_conflicting_decisions_draft_nothing_and_are_flagged(agent):
    st, _, _ = agent
    said = "2026-12-04T08:00:00+05:30"
    _say(st, "SWB-1", "L4-PR", said, "2026-12-04T08:30:00+05:30", ref="a.mp3")
    pending, flags = _say(st, "SWB-1", "L3-PR", said, "2026-12-04T08:31:00+05:30", ref="b.mp3")
    assert any(f.reason == "DECISION_CONFLICT" and f.detail["item_tag"] == "SWB-1" for f in flags)
    assert "SWB-1" not in {u.item_tag for u in pending}


def test_a_backfilled_recording_does_not_withdraw_later_proposals(agent):
    st, _, _ = agent
    before = {u.id for u in st.record_updates()}
    reconcile(st.records_at, st.store, T("2026-11-22T09:00:00+05:30"))  # before walk_03 was known
    assert {u.id for u in st.record_updates()} == before


def test_approval_cannot_predate_the_proposal(agent):
    st, _, _ = agent
    u = st.record_updates(item="CH-2")[0]
    with pytest.raises(ValueError):
        st.decide_record_update(u.id, True, "project engineer", at="2026-12-02T09:00:00+05:30")


def test_mcp_approval_tools(agent, monkeypatch):
    st, _, _ = agent
    monkeypatch.chdir(SAMPLE.parents[1])
    mcp_server._agent = st
    try:
        def call(name, args):
            r = asyncio.run(mcp_server.server.call_tool(name, args))
            return r
        names = {t.name for t in asyncio.run(mcp_server.server.list_tools())}
        assert {"record_updates", "approve_record_update", "reject_record_update"} <= names
        q = call("record_updates", {"item": "CH-2"}).structured_content
        assert q["count"] == 3
        uid = q["updates"][0]["id"]
        ok = call("approve_record_update", {"update_id": uid, "approved_by_role": "project engineer"})
        assert not ok.is_error and ok.structured_content["status"] == "approved"
        with pytest.raises(Exception, match="already approved"):
            call("approve_record_update", {"update_id": uid, "approved_by_role": "project engineer"})
    finally:
        mcp_server._agent = None
