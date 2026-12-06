"""Turn a recording into timestamped transcript segments.

ASRTranscriber    - speech-to-text: local faster-whisper or OpenAI's API, recorded to the cache so
                    offline mode replays exactly what the live run heard.
ScriptTranscriber - test/fallback mode: reads <id>.script.json written by make_recordings.py.
                    This is the script's ground truth, clearly labelled as such.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Protocol

from .schemas import TranscriptSegment


class Transcriber(Protocol):
    name: str

    def transcribe(self, audio_path: Path, hint: str | None = None) -> tuple[list[TranscriptSegment], dict]: ...


_SENTENCE_END = re.compile(r"[.!?][\"')\]]*$")
_INITIAL = re.compile(r"^[A-Za-z]\.$")  # "C." in "C. H. two": an initial, not the end of a sentence
_ABBREV = {"no.", "nr.", "mr.", "ms.", "dr.", "approx.", "e.g.", "i.e.", "vs.", "rev.", "fig."}


def sentence_segments(raw: list[dict], max_gap: float = 0.5) -> list[TranscriptSegment]:
    """Cut speech-to-text output into one segment per sentence (or per speaker pause), using word timestamps.

    Whisper's own segments can span a whole recording, which would make a citation point at the whole clip
    and let grounding find an item anywhere in it. Sentences keep both tight. Without word timestamps the
    segments are kept as they are.
    """
    words = [w for s in raw for w in (s.get("words") or []) if str(w.get("word", "")).strip()]
    if not words:
        return [TranscriptSegment(index=i, start=s["start"], end=s["end"], text=s["text"])
                for i, s in enumerate(raw)]
    out: list[TranscriptSegment] = []
    cur: list[dict] = []

    def flush() -> None:
        if cur:
            text = "".join(str(w["word"]) for w in cur).strip()
            out.append(TranscriptSegment(index=len(out), start=float(cur[0]["start"]), end=float(cur[-1]["end"]),
                                         text=re.sub(r"\s+", " ", text)))
            cur.clear()

    for i, w in enumerate(words):
        if cur and float(w["start"]) - float(cur[-1]["end"]) > max_gap:
            flush()
        cur.append(w)
        token = str(w["word"]).strip()
        nxt = str(words[i + 1]["word"]).strip() if i + 1 < len(words) else ""
        ends = bool(_SENTENCE_END.search(token)) and not _INITIAL.match(token) and token.lower() not in _ABBREV
        if ends and token.endswith(".") and nxt and not nxt[0].isupper():
            ends = False  # "3. two" or "approx. ten": the next word does not start a sentence
        if ends:
            flush()
    flush()
    return out


class ASRTranscriber:
    def __init__(self, model) -> None:
        self.model = model
        self.name = "asr"

    def transcribe(self, audio_path: Path, hint: str | None = None):
        segs, usage = self.model.transcribe(Path(audio_path), hint=hint)
        out = sentence_segments(segs)
        return out, {**usage, "segments_from_asr": len(segs), "sentence_segments": len(out)}


class ScriptTranscriber:
    name = "script"

    def transcribe(self, audio_path: Path, hint: str | None = None):
        audio_path = Path(audio_path)
        script = audio_path.with_name(audio_path.stem + ".script.json")
        if not script.exists():
            raise FileNotFoundError(
                f"Offline transcript {script.name} not found. Configure speech-to-text for new recordings."
            )
        data = json.loads(script.read_text(encoding="utf-8"))
        segs = [
            TranscriptSegment(index=s["index"], start=s["start"], end=s["end"], text=s["text"])
            for s in data["segments"]
        ]
        return segs, {"model": "script-ground-truth", "latency_s": 0.0}
