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


def test_speaker_role_is_kept_only_if_introduced_at_or_before_the_quote(records):
    from datetime import datetime, timezone

    from sitetruth.decisions import ground_decisions
    from sitetruth.schemas import TranscriptSegment

    segs = [TranscriptSegment(index=0, start=0.0, end=3.0, text="Site Manager here, Level 4 walk."),
            TranscriptSegment(index=1, start=4.0, end=8.0, text="Chiller CH-2 goes to the Level 4 Plant Room."),
            TranscriptSegment(index=2, start=9.0, end=12.0, text="Mechanical Lead understood.")]

    def role(claimed):
        raw = {"decisions": [{"item_tag": "CH-2", "attribute": "install_location", "value": "L4-PR",
                              "segment_indices": [1], "quote": segs[1].text, "speaker_role": claimed,
                              "confidence": 0.9}]}
        ds, _ = ground_decisions(raw, records, segs, "w.mp3", datetime(2026, 11, 28, tzinfo=timezone.utc))
        return ds[0].speaker_role

    assert role("Site Manager") == "site manager"
    assert role("mechanical lead") == "unknown"  # introduced only after the quote
    assert role("vendor") == "unknown"           # never introduced
    assert role("") == "unknown"


def test_introduced_role_tolerates_small_speech_to_text_slips():
    from sitetruth.decisions import introduced_role

    assert introduced_role("Procurement led vendor be cannot ship") == "procurement lead"
    assert introduced_role("This is the project engineer.") == "project engineer"
    assert introduced_role("Then, Chiller CH-2 will not go") is None
