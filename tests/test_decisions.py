import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sitetruth.decisions import build_prompt, extract_decisions, ground_decisions
from sitetruth.schemas import Attribute, TranscriptSegment
from sitetruth.transcribe import ScriptTranscriber

from .conftest import SAMPLE

IST = timezone(timedelta(hours=5, minutes=30))
START = datetime(2026, 11, 28, 14, 30, tzinfo=IST)


def walk03_segments():
    segs, _ = ScriptTranscriber().transcribe(SAMPLE / "recordings" / "walk_03_l4.mp3")
    return segs


def dec(item, attr, value, idx, quote, role="site manager", conf=0.9):
    return {"item_tag": item, "attribute": attr, "value": value, "segment_indices": idx,
            "quote": quote, "speaker_role": role, "confidence": conf}


def test_good_decision_is_grounded_with_timestamp(records):
    segs = walk03_segments()
    raw = {"decisions": [dec("CH-2", "install_location", "L4-PR", [3],
                             "Chiller C. H. two goes to the level four plant room instead.")]}
    ds, flags = ground_decisions(raw, records, segs, "walk_03_l4.mp3", START)
    assert not flags
    (d,) = ds
    assert (d.item_tag, d.attribute, d.value) == ("CH-2", Attribute.install_location, "L4-PR")
    assert d.valid_from == START + timedelta(seconds=segs[3].start)
    assert d.source.ref == "walk_03_l4.mp3" and d.source.locator.startswith("00:16")


def test_negation_trap_is_flagged_not_stored(records):
    segs = walk03_segments()
    raw = {"decisions": [dec("CH-2", "install_location", "L3-PR", [2],
                             "chiller C. H. two will not go in the level three plant room.")]}
    ds, flags = ground_decisions(raw, records, segs, "walk_03_l4.mp3", START)
    assert ds == []
    assert flags[0].reason == "NEGATED_IN_QUOTE"


def test_invented_quote_is_flagged(records):
    segs = walk03_segments()
    raw = {"decisions": [dec("CH-2", "install_location", "L4-PR", [3], "CH-2 moves to the fourth floor today")]}
    ds, flags = ground_decisions(raw, records, segs, "walk_03_l4.mp3", START)
    assert ds == [] and flags[0].reason == "UNGROUNDED_QUOTE"


def test_wrong_segment_index_is_reanchored(records):
    segs = walk03_segments()
    raw = {"decisions": [dec("AHU-3", "install_location", "L4-PR", [0],
                             "Air handler A. H. U. three stays in the level four plant room.")]}
    ds, flags = ground_decisions(raw, records, segs, "walk_03_l4.mp3", START)
    assert not flags and ds[0].valid_from == START + timedelta(seconds=segs[4].start)


def test_value_not_in_quote(records):
    segs = walk03_segments()
    raw = {"decisions": [dec("CH-2", "install_location", "YARD-B3", [3],
                             "Chiller C. H. two goes to the level four plant room instead.")]}
    ds, flags = ground_decisions(raw, records, segs, "walk_03_l4.mp3", START)
    assert ds == [] and flags[0].reason == "VALUE_NOT_IN_QUOTE"


def test_unknown_item_and_room_are_flagged(records):
    segs, _ = ScriptTranscriber().transcribe(SAMPLE / "recordings" / "call_05_fans.mp3")
    raw = {
        "decisions": [
            dec("CT-9", "install_location", "roof", [3], "cooling tower C. T. nine will go on the roof."),
            dec("EF-4", "model", "EF-45", [2], "We accept model E. F. forty five for exhaust fan E. F. four."),
        ],
        "unresolved": [{"mention": "roof", "reason": "not a known room", "segment_indices": [3]}],
    }
    ds, flags = ground_decisions(raw, records, segs, "call_05_fans.mp3", START)
    assert [(d.item_tag, d.value) for d in ds] == [("EF-4", "EF-45")]
    assert {f.reason for f in flags} == {"UNKNOWN_ITEM", "UNRESOLVED_MENTION"}


def test_item_must_be_in_cited_text(records):
    segs = walk03_segments()
    raw = {"decisions": [dec("CH-1", "install_location", "L4-PR", [3],
                             "Chiller C. H. two goes to the level four plant room instead.")]}
    ds, flags = ground_decisions(raw, records, segs, "walk_03_l4.mp3", START)
    assert ds == [] and flags[0].reason == "ITEM_NOT_IN_QUOTE"


def test_unknown_speaker_lowers_confidence(records):
    segs = walk03_segments()
    raw = {"decisions": [dec("CH-2", "install_location", "L4-PR", [3],
                             "Chiller C. H. two goes to the level four plant room instead.", role="", conf=1.0)]}
    ds, _ = ground_decisions(raw, records, segs, "walk_03_l4.mp3", START)
    assert ds[0].speaker_role == "unknown" and ds[0].confidence == 0.9


class FakeModel:
    def __init__(self, response):
        self.response = response
        self.prompts = []

    def complete_json(self, system, user, images=None, model=None):
        self.prompts.append(user)
        return self.response, {"model": "fake", "input_tokens": 10, "output_tokens": 5, "latency_s": 0.01}


def test_extract_decisions_end_to_end_with_fake_model(records):
    segs = walk03_segments()
    fake = FakeModel({"decisions": [dec("CH-2", "install_location", "L4-PR", [3],
                                        "Chiller C. H. two goes to the level four plant room instead.")]})
    ds, flags, usage = extract_decisions(fake, records, segs, "walk_03_l4.mp3", START)
    assert len(ds) == 1 and usage["model"] == "fake"
    prompt = fake.prompts[0]
    assert "CH-2" in prompt and "L4-PR" in prompt and "[3]" in prompt


def test_prompt_lists_rooms_and_tags(records):
    p = build_prompt(records, walk03_segments())
    assert "Level 4 Plant Room" in p and "SWB-1" in p
