"""Generate the synthetic site recordings from scripts.yaml.

Each line is spoken by a synthetic voice (flite, built into many ffmpeg builds),
then the lines are joined with short pauses. Because we know each clip's length,
we also write a timestamped script file (<id>.script.json). That file is ground
truth for evaluation and the offline mode; the live agent transcribes the audio.

Usage:
  python scripts/make_recordings.py [--project data/sample_project]

Needs: ffmpeg with the flite filter (`ffmpeg -filters | grep flite`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import yaml

PAUSE_S = 0.6


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    )
    return float(out.stdout.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="data/sample_project")
    args = ap.parse_args()
    rec_dir = Path(args.project) / "recordings"
    spec = yaml.safe_load((rec_dir / "scripts.yaml").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        silence = tmp / "pause.wav"
        run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r=16000:cl=mono", "-t", str(PAUSE_S), str(silence)])
        for rec in spec["recordings"]:
            parts: list[Path] = []
            segments = []
            t = 0.0
            for i, line in enumerate(rec["lines"]):
                txt = tmp / f"{rec['id']}_{i}.txt"
                txt.write_text(line["text"], encoding="utf-8")
                wav = tmp / f"{rec['id']}_{i}.wav"
                run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"flite=textfile={txt}:voice={line['voice']}",
                     "-ar", "16000", "-ac", "1", str(wav)])
                dur = duration(wav)
                segments.append({"index": i, "start": round(t, 2), "end": round(t + dur, 2),
                                 "text": line["text"], "speaker_role": line["role"]})
                parts += [wav, silence]
                t += dur + PAUSE_S
            listing = tmp / f"{rec['id']}.txt"
            listing.write_text("".join(f"file '{p}'\n" for p in parts), encoding="utf-8")
            out = rec_dir / rec["file"]
            run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
                 "-ac", "1", "-ar", "16000", "-b:a", "48k", str(out)])
            script = {
                "recording": rec["file"],
                "started_at": rec["started_at"],
                "generated_by": "flite synthetic voices via ffmpeg (scripts/make_recordings.py)",
                "note": "Ground truth from the script, not ASR output. speaker_role is for evaluation only.",
                "segments": segments,
            }
            (rec_dir / f"{rec['id']}.script.json").write_text(json.dumps(script, indent=2), encoding="utf-8")
            print(f"wrote {out} ({t:.1f}s, {len(segments)} lines)")


if __name__ == "__main__":
    main()
