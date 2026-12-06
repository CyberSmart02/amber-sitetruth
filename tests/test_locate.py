"""Where is it, and what is around it: item locations and room views from sightings, decisions and records."""

import asyncio

import pytest

from sitetruth import mcp_server
from sitetruth.pipeline import SiteTruth, parse_time
from sitetruth.schemas import Sighting, SourceRef
from sitetruth.vision import tesseract_available

from .conftest import SAMPLE
from .fakes import FakeExtractorModel
from .test_pipeline import ingest_all
from .test_updates import _say

pytestmark = pytest.mark.skipif(not tesseract_available(), reason="tesseract not installed")
T = parse_time
PHOTOS = SAMPLE / "photos"


@pytest.fixture
def st():
    clock = {"now": T("2026-12-04T12:50:00+05:30")}
    agent = SiteTruth(SAMPLE, model=FakeExtractorModel(), vision="ocr", transcriber="script",
                      clock=lambda: clock["now"])
    ingest_all(agent)
    agent.check_here(PHOTOS / "ch2_l3.jpg", "2026-12-04T09:20:00+05:30", "CAM-01")
    agent.check_here(PHOTOS / "ct9_l3_unknown.jpg", "2026-12-04T12:20:00+05:30", "CAM-02")
    agent.check_here(PHOTOS / "ch1_no_room_sign.jpg", "2026-12-04T12:30:00+05:30", "CAM-02")
    return agent


def test_item_in_the_wrong_room_cites_photo_decision_and_order(st):
    loc = st.where_is("CH-2")
    assert (loc.status, loc.last_seen_room, loc.planned_room, loc.planned_from) == \
        ("wrong_place", "L3-PR", "L4-PR", "decision")
    assert loc.needs_human and loc.confidence > 0.5
    kinds = [s.kind for s in loc.sources]
    assert kinds[0] == "photo" and "recording" in kinds and "purchase_order" in kinds
    assert "taken 04 Dec 2026 09:20" in loc.sources[0].locator
    assert "walk_03_l4.mp3" in loc.summary


def test_item_moved_into_place_after_a_later_photo(st):
    st.check_here(PHOTOS / "ch2_l4.jpg", "2026-12-04T11:05:00+05:30", "CAM-01")
    assert st.where_is("CH-2").status == "in_place"
    # asked as of 10:00, the later photo did not exist yet
    assert st.where_is("CH-2", valid_at="2026-12-04T10:00:00+05:30").status == "wrong_place"


def test_never_seen_item_reports_its_order_or_that_it_has_none(st):
    ahu = st.where_is("AHU-3")
    assert ahu.status == "not_seen" and ahu.confidence == 0.0 and not ahu.needs_human
    assert ahu.delivered_to == "L1-LD" and "PO-1043 line 1 is delivered" in ahu.summary
    assert "on no purchase order" in st.where_is("P-7").summary


def test_photo_without_a_room_sign_gives_room_unknown(st):
    loc = st.where_is("CH-1")
    assert loc.status == "room_unknown" and loc.needs_human and loc.last_seen_room is None


def test_item_at_its_delivery_point_is_staged_not_misplaced(st):
    s = Sighting(photo=SourceRef(kind="photo", ref="dock.jpg", locator="sha256:abc, device CAM-03"),
                 observed_at=T("2026-12-04T08:00:00+05:30"), device_id="CAM-03", legible=True, item_tag="AHU-3",
                 room_tag="L1-LD", confidence=0.9, reader="test")
    st.store.add_sighting(s, T("2026-12-04T08:01:00+05:30"))
    loc = st.where_is("AHU-3")
    assert loc.status == "at_delivery_point" and not loc.needs_human and "goes to L4-PR" in loc.summary
    dock = st.whats_planned("loading dock")
    assert [(i.item_tag, i.status) for i in dock.items] == [("AHU-3", "at_delivery_point")]
    assert not dock.needs_human


def test_sightings_known_later_are_not_used_for_an_earlier_knowledge_time(st):
    loc = st.where_is("CH-2", knowledge_as_of="2026-12-04T08:00:00+05:30")
    assert loc.status == "not_seen"


def test_conflicting_decisions_are_reported_not_resolved(st):
    said = "2026-12-04T08:00:00+05:30"
    _say(st, "SWB-1", "L4-PR", said, "2026-12-04T08:30:00+05:30", ref="a.mp3")
    _say(st, "SWB-1", "L3-PR", said, "2026-12-04T08:31:00+05:30", ref="b.mp3")
    loc = st.where_is("SWB-1")
    assert loc.status == "decision_conflict" and loc.needs_human and loc.planned_room is None
    assert ("SWB-1", "decision_conflict") in {(i.item_tag, i.status) for i in st.whats_planned("L4-PR").items}


def test_room_view_lists_missing_misplaced_and_unknown_items(st):
    view = st.whats_planned("level 3 plant room")
    got = {(i.item_tag or i.item_tag_raw, i.status) for i in view.items}
    assert got == {("CH-2", "should_not_be_here"), ("CT-9", "not_in_records"), ("CH-1", "not_seen"),
                   ("P-7", "not_seen")}
    assert view.items[0].status in ("should_not_be_here", "decision_conflict")  # most urgent first
    assert view.planned == ["CH-1", "P-7"] and view.seen == ["CH-2"] and view.needs_human
    assert {s.kind for s in view.sources} == {"room_register", "drawing"}
    assert all(i.sources for i in view.items)


def test_room_from_a_photo_of_the_sign(st):
    assert st.whats_planned(photo_path=PHOTOS / "ch2_l4.jpg").room_tag == "L4-PR"
    with pytest.raises(ValueError, match="room tag"):
        st.whats_planned(photo_path=PHOTOS / "ch1_no_room_sign.jpg")


def test_unknown_room_and_item_are_refused_not_guessed(st):
    with pytest.raises(ValueError, match="room register"):
        st.whats_planned("fifth floor plant room")
    with pytest.raises(ValueError, match="not a known equipment tag"):
        st.where_is("CT-9")


def test_mcp_location_tools(st, monkeypatch):
    monkeypatch.chdir(SAMPLE.parents[1])
    mcp_server._agent = st
    try:
        names = {t.name for t in asyncio.run(mcp_server.server.list_tools())}
        assert {"where_is", "whats_planned"} <= names
        r = asyncio.run(mcp_server.server.call_tool("where_is", {"item": "CH-02"}))
        assert r.structured_content["status"] == "wrong_place"
        r = asyncio.run(mcp_server.server.call_tool("whats_planned", {"photo_path": "photos/ch2_l4.jpg"}))
        assert r.structured_content["room_tag"] == "L4-PR"
    finally:
        mcp_server._agent = None
