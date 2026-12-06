"""Sentence-level segments from speech-to-text word timestamps."""

from sitetruth.decisions import ground_decisions
from sitetruth.transcribe import ASRTranscriber, sentence_segments


def _words(*items):
    return [{"start": a, "end": b, "word": " " + t} for a, b, t in items]


def test_one_whisper_segment_becomes_sentences_with_their_own_times():
    raw = [{"start": 0.0, "end": 9.0, "text": "...", "words": _words(
        (0.0, 0.5, "Then"), (0.5, 0.9, "CH-2"), (0.9, 1.2, "will"), (1.2, 1.4, "not"), (1.4, 1.8, "go."),
        (2.0, 2.4, "CH-2"), (2.4, 2.8, "goes"), (2.8, 3.0, "to"), (3.0, 3.5, "L4."))}]
    segs = sentence_segments(raw)
    assert [s.text for s in segs] == ["Then CH-2 will not go.", "CH-2 goes to L4."]
    assert (segs[1].index, segs[1].start, segs[1].end) == (1, 2.0, 3.5)


def test_initials_and_abbreviations_do_not_end_a_sentence():
    raw = [{"start": 0, "end": 5, "text": "", "words": _words(
        (0.0, 0.4, "Chiller"), (0.4, 0.6, "C."), (0.6, 0.8, "H."), (0.8, 1.0, "two"), (1.0, 1.3, "per"),
        (1.3, 1.6, "Rev."), (1.6, 1.8, "two."), (1.9, 2.2, "Next."))}]
    assert [s.text for s in sentence_segments(raw)] == ["Chiller C. H. two per Rev. two.", "Next."]


def test_a_pause_between_speakers_splits_even_without_punctuation():
    raw = [{"start": 0, "end": 5, "text": "", "words": _words(
        (0.0, 0.5, "Agreed"), (1.5, 2.0, "Mechanical"), (2.0, 2.4, "lead"))}]
    assert [s.text for s in sentence_segments(raw)] == ["Agreed", "Mechanical lead"]


def test_without_word_timestamps_segments_are_kept_and_reindexed():
    raw = [{"start": 0.0, "end": 4.0, "text": "a"}, {"start": 4.0, "end": 6.0, "text": "b"}]
    segs = sentence_segments(raw)
    assert [(s.index, s.start, s.end, s.text) for s in segs] == [(0, 0.0, 4.0, "a"), (1, 4.0, 6.0, "b")]


def test_asr_transcriber_returns_sentences_and_reports_the_split():
    class FakeASR:
        def transcribe(self, path, hint=None):
            return [{"index": 0, "start": 0.0, "end": 3.0, "text": "x", "words": _words(
                (0.0, 1.0, "One."), (1.1, 2.0, "Two."))}], {"model": "fake"}

    segs, usage = ASRTranscriber(FakeASR()).transcribe("a.mp3")
    assert len(segs) == 2 and usage["segments_from_asr"] == 1 and usage["sentence_segments"] == 2


def test_grounding_on_sentences_rejects_an_item_said_only_in_another_sentence(records):
    # With one whole-clip segment, "CH-1" elsewhere in the clip would have satisfied the item check.
    raw_words = _words((0.0, 0.4, "CH-1"), (0.4, 0.8, "stays."), (1.0, 1.4, "It"), (1.4, 1.8, "goes"),
                       (1.8, 2.0, "to"), (2.0, 2.4, "L4-PR."))
    segs = sentence_segments([{"start": 0, "end": 3, "text": "", "words": raw_words}])
    raw = {"decisions": [{"item_tag": "CH-1", "attribute": "install_location", "value": "L4-PR",
                          "segment_indices": [1], "quote": "It goes to L4-PR.", "speaker_role": "site manager",
                          "confidence": 0.9}]}
    from datetime import datetime, timezone
    decisions, flags = ground_decisions(raw, records, segs, "x.mp3", datetime(2026, 11, 28, tzinfo=timezone.utc))
    assert not decisions and flags[0].reason == "ITEM_NOT_IN_QUOTE"


def test_a_quote_spanning_two_sentences_is_re_anchored_when_the_cited_index_is_wrong(records):
    from datetime import datetime, timezone

    from sitetruth.schemas import TranscriptSegment

    segs = [TranscriptSegment(index=0, start=0.0, end=3.0, text="Site manager here."),
            TranscriptSegment(index=1, start=11.3, end=15.5, text="Then, Chiller CH-2 will not go in the Level 3 Plant Room."),
            TranscriptSegment(index=2, start=16.3, end=20.3, text="Chiller CH-2 goes to the Level 4 Plant Room instead.")]
    raw = {"decisions": [{"item_tag": "CH-2", "attribute": "install_location", "value": "L4-PR",
                          "segment_indices": [14, 2], "speaker_role": "site manager", "confidence": 0.9,
                          "quote": "Then, Chiller CH-2 will not go in the Level 3 Plant Room. "
                                   "Chiller CH-2 goes to the Level 4 Plant Room instead."}]}
    decisions, flags = ground_decisions(raw, records, segs, "w.mp3", datetime(2026, 11, 28, tzinfo=timezone.utc))
    assert [(d.item_tag, d.value, d.source.locator) for d in decisions] == [("CH-2", "L4-PR", "00:11.3-00:20.3")]
    assert not flags
