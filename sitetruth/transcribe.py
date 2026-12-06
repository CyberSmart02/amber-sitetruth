"""Turn a recording into timestamped transcript segments.

ASRTranscriber    - speech-to-text: local faster-whisper or OpenAI's API, recorded to the cache so
                    offline mode replays exactly what the live run heard.
ScriptTranscriber - test/fallback mode: reads <id>.script.json written by make_recordings.py.
                    This is the script's ground truth, clearly labelled as such.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from .schemas import TranscriptSegment


class Transcriber(Protocol):
    name: str

    def transcribe(self, audio_path: Path, hint: str | None = None) -> tuple[list[TranscriptSegment], dict]: ...


class ASRTranscriber:
    def __init__(self, model) -> None:
        self.model = model
        self.name = "asr"

    def transcribe(self, audio_path: Path, hint: str | None = None):
        segs, usage = self.model.transcribe(Path(audio_path), hint=hint)
        return [TranscriptSegment(**s) for s in segs], usage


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
