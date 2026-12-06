from datetime import datetime, timezone

import pytest

from sitetruth.schemas import Attribute, Decision, SourceRef
from sitetruth.store import DecisionStore, SystemTimeError

UTC = timezone.utc


def d(day, hour, value, ref="walk.wav", item="CH-2", attr=Attribute.install_location):
    return Decision(
        item_tag=item, attribute=attr, value=value,
        valid_from=datetime(2026, 11, day, hour, tzinfo=UTC), speaker_role="site manager",
        confidence=0.9, source=SourceRef(kind="recording", ref=ref, locator=f"{day}:{hour}"),
    )


def t(day, hour=12, month=11):
    return datetime(2026, month, day, hour, tzinfo=UTC)


@pytest.fixture
def store():
    s = DecisionStore()
    yield s
    s.close()


def values(rows):
    return [r.value for r in rows]


def test_supersession_and_bitemporal_queries(store):
    store.assert_decision(d(20, 9, "L3-PR", "schedule_walk.wav"), known_at=t(20, 10))
    store.assert_decision(d(28, 14, "L4-PR", "walk_03.wav"), known_at=t(3, 10, month=12))

    # what holds now, as known now
    assert values(store.as_of("CH-2", Attribute.install_location, t(5, month=12), t(5, month=12))) == ["L4-PR"]
    # what held on 25 Nov (valid time), as known now
    assert values(store.as_of("CH-2", Attribute.install_location, t(25), t(5, month=12))) == ["L3-PR"]
    # what we believed on 2 Dec about 2 Dec: the L4 decision was not in memory yet
    assert values(store.as_of("CH-2", Attribute.install_location, t(2, month=12), t(2, month=12))) == ["L3-PR"]
    # same moment, asked after the walk was ingested
    assert values(store.as_of("CH-2", Attribute.install_location, t(2, month=12), t(4, month=12))) == ["L4-PR"]


def test_old_state_is_preserved_in_audit(store):
    store.assert_decision(d(20, 9, "L3-PR"), known_at=t(20, 10))
    store.assert_decision(d(28, 14, "L4-PR", "walk_03.wav"), known_at=t(3, 10, month=12))
    audit = store.audit("CH-2")
    assert len(audit) == 3  # original L3, closed L3 version, L4
    closed = [r for r in audit if r.value == "L3-PR" and r.valid_to is not None]
    assert closed and closed[0].valid_to == datetime(2026, 11, 28, 14, tzinfo=UTC)


def test_idempotent_assertion(store):
    a = store.assert_decision(d(28, 14, "L4-PR"), known_at=t(29))
    b = store.assert_decision(d(28, 14, "L4-PR"), known_at=t(30))
    assert a.id == b.id
    assert len(store.audit("CH-2")) == 1


def test_late_arriving_older_decision_slots_in(store):
    store.assert_decision(d(28, 14, "L4-PR", "walk_03.wav"), known_at=t(29))
    # a recording from 22 Nov is only ingested on 30 Nov
    store.assert_decision(d(22, 9, "L3-PR", "walk_01.wav"), known_at=t(30))
    assert values(store.as_of("CH-2", Attribute.install_location, t(25), t(30))) == ["L3-PR"]
    assert values(store.as_of("CH-2", Attribute.install_location, t(29, 15), t(30))) == ["L4-PR"]
    older = store.as_of("CH-2", Attribute.install_location, t(25), t(30))[0]
    assert older.valid_to == datetime(2026, 11, 28, 14, tzinfo=UTC)


def test_conflicting_decisions_same_moment_are_both_returned(store):
    store.assert_decision(d(28, 14, "L4-PR", "walk_03.wav"), known_at=t(29))
    store.assert_decision(d(28, 14, "YARD-B3", "call_04.wav"), known_at=t(29, 13))
    assert sorted(values(store.as_of("CH-2", Attribute.install_location, t(29, 15), t(30)))) == ["L4-PR", "YARD-B3"]


def test_attributes_are_independent(store):
    store.assert_decision(d(28, 14, "L4-PR"), known_at=t(29))
    store.assert_decision(d(28, 15, "CHL-600W", attr=Attribute.model), known_at=t(29))
    assert values(store.as_of("CH-2", Attribute.install_location, t(30), t(30))) == ["L4-PR"]
    assert values(store.as_of("CH-2", Attribute.model, t(30), t(30))) == ["CHL-600W"]


def test_system_time_cannot_go_backwards(store):
    store.assert_decision(d(28, 14, "L4-PR"), known_at=t(29))
    with pytest.raises(SystemTimeError):
        store.assert_decision(d(29, 9, "L3-PR", "x.wav"), known_at=t(28))


def test_timeline_as_known_then(store):
    store.assert_decision(d(20, 9, "L3-PR"), known_at=t(20, 10))
    store.assert_decision(d(28, 14, "L4-PR", "walk_03.wav"), known_at=t(3, 10, month=12))
    then = store.timeline("CH-2", known_at=t(1, month=12))
    assert [(r.value, r.valid_to) for r in then] == [("L3-PR", None)]
    now = store.timeline("CH-2")
    assert [r.value for r in now] == ["L3-PR", "L4-PR"]


def test_ingest_log(store):
    assert store.already_ingested("abc") is None
    store.mark_ingested("abc", "recording", "walk_03.wav", t(29), {"ok": True})
    assert store.already_ingested("abc")["ref"] == "walk_03.wav"
