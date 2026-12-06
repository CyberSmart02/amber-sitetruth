import pytest

from sitetruth.text import (
    canonical_model,
    canonical_tag,
    compact,
    contains_key,
    negated_before,
    phrase_positions,
    spaced,
    words_to_digits,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("forty five", "45"),
        ("level three plant room", "level 3 plant room"),
        ("five hundred", "500"),
        ("C H two", "C H 2"),
        ("twelve thousand", "12000"),
        ("the third floor", "the 3 floor"),
        ("oh no", "oh no"),
    ],
)
def test_words_to_digits(raw, expected):
    assert words_to_digits(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [("CH-2", "CH-2"), ("ch 02", "CH-2"), ("C H two", "CH-2"), ("AHU3", "AHU-3"), ("C.H.-2", "CH-2"),
     ("hello world", None), ("", None), (None, None)],
)
def test_canonical_tag(raw, expected):
    assert canonical_tag(raw) == expected


def test_canonical_model_equivalence():
    assert canonical_model("EF-45") == canonical_model("E F forty five") == "EF45"
    assert canonical_model("CHL-500W") == canonical_model("C H L five hundred W")


def test_contains_key_respects_digit_boundary():
    assert contains_key(compact("chiller CH-2 here"), "ch2")
    assert not contains_key(compact("chiller CH-20 here"), "ch2")


def test_negation_detection():
    s = spaced("Chiller C H two will not go in the level three plant room.")
    pos = phrase_positions(s, spaced("level 3 plant room"))
    assert pos and negated_before(s, pos[0])
    s2 = spaced("Chiller C H two goes to the level four plant room instead.")
    pos2 = phrase_positions(s2, spaced("level 4 plant room"))
    assert pos2 and not negated_before(s2, pos2[0])
    s3 = spaced("It won't go to level three plant room")
    assert negated_before(s3, phrase_positions(s3, spaced("level 3 plant room"))[0])


def test_records_load(records):
    assert {"CH-1", "CH-2", "P-7", "AHU-3", "EF-4", "SWB-1"} <= records.known_tags()
    assert records.schedule["CH-2"].room_tag == "L3-PR"
    assert records.po_lines_for("P-7") == []
    assert [d.sheet for d in records.drawings_for("CH-2")] == ["M-301"]


def test_room_resolution(records):
    assert records.resolve_room("level four plant room") == "L4-PR"
    assert records.resolve_room("L3-PR") == "L3-PR"
    assert records.resolve_room("roof") is None
    assert records.rooms_in_text("ROOM: L4-PR  LEVEL 4 PLANT ROOM") == {"L4-PR"}


def test_tag_resolution(records):
    assert records.resolve_tag("CH-02") == "CH-2"
    assert records.resolve_tag("CT-9") is None
    assert records.tags_in_text("label CH-2 model CHL-500W") == {"CH-2"}


def test_expected_model_prefers_order_line(records):
    model, origin, sources = records.expected_model("EF-4")
    assert (model, origin) == ("EF-40", "purchase_order")
    assert sources[0].ref == "PO-1043 line 2"
    model, origin, _ = records.expected_model("P-7")
    assert (model, origin) == ("CWP-75", "equipment_schedule")
