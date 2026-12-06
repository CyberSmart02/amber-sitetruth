"""SiteTruth agent: ingest recordings and photos, keep memory, run site checks."""

from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .checker import check, fmt, site_tz
from .decisions import extract_decisions
from .llm import CacheMiss, CachedModel, build_model
from .records import ProjectRecords
from .schemas import (Attribute, CheckResult, Flag, IngestReport, ItemLocation, RecordUpdate, RoomView, Sighting,
                      SourceRef)
from .store import DecisionStore, to_utc
from .transcribe import ASRTranscriber, ScriptTranscriber
from .locate import room_view, where_is
from .updates import apply_updates, reconcile
from .vision import LLMLabelReader, OCRLabelReader, build_sighting, load_photo, ocr_text, tesseract_available

log = logging.getLogger("sitetruth")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_time(value: str | datetime | None) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=site_tz())
    return dt


class SiteTruth:
    def __init__(
        self,
        project_dir: str | Path,
        db_path: str | Path = ":memory:",
        model: CachedModel | None = None,
        vision: str = "auto",
        transcriber: str = "auto",
        memory=None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.project_dir = Path(project_dir)
        self.records = ProjectRecords.load(self.project_dir)
        self.store = DecisionStore(db_path)
        self.model = model if model is not None else build_model()
        self.memory = memory
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        vision = os.getenv("SITETRUTH_VISION", vision)
        transcriber = os.getenv("SITETRUTH_TRANSCRIBER", transcriber)
        replay = getattr(self.model, "mode", "") == "replay"
        can_call = bool(getattr(self.model, "can_call", False))
        if vision == "auto":
            # no model endpoint and not replaying: read labels with local OCR only
            vision = "llm" if can_call or replay or not tesseract_available() else "ocr"
        if transcriber == "auto":
            transcriber = "asr" if hasattr(self.model, "transcribe") else "script"
        self.reader = LLMLabelReader(self.model) if vision == "llm" else OCRLabelReader()
        self.transcriber = ASRTranscriber(self.model) if transcriber == "asr" else ScriptTranscriber()

    def records_at(self, known_at: datetime | None = None) -> ProjectRecords:
        """The project records as known at `known_at`: the CSV records plus updates approved by then."""
        return apply_updates(self.records, self.store.approved_updates(known_at), fmt)

    def vocabulary_hint(self) -> str:
        """Project terms given to speech-to-text so tags like 'CH-2' are spelled the project's way."""
        tags = ", ".join(sorted(self.records.known_tags()))
        rooms = ", ".join(f"{r.name} ({r.tag})" for r in self.records.rooms.values())
        return f"Construction site conversation. Equipment tags: {tags}. Rooms: {rooms}."

    # ---------- recordings ----------
    def ingest_recording(
        self,
        audio_path: str | Path,
        started_at: str | datetime,
        known_at: str | datetime | None = None,
        device_id: str = "REC-00",
    ) -> IngestReport:
        audio_path = Path(audio_path)
        started = parse_time(started_at)
        known = parse_time(known_at) or self.clock()
        ref = SourceRef(kind="recording", ref=audio_path.name, locator=f"device {device_id}")
        content_hash = _sha(audio_path)
        prev = self.store.already_ingested(content_hash)
        if prev is not None:
            rep = IngestReport.model_validate(prev["report"])
            rep.flagged = [Flag(reason="ALREADY_INGESTED", detail={"first_ingested": prev["known_at"]})]
            rep.decisions_stored = []
            return rep

        try:
            segments, asr_usage = self.transcriber.transcribe(audio_path, hint=self.vocabulary_hint())
        except CacheMiss:
            # no speech-to-text available and nothing recorded: fall back to the script's ground truth
            segments, asr_usage = ScriptTranscriber().transcribe(audio_path)
            asr_usage = {**asr_usage, "note": "speech-to-text unavailable; used the recording's script"}
        decisions, flags, llm_usage = extract_decisions(self.model, self.records, segments, audio_path.name, started)
        for d in decisions:
            self.store.assert_decision(d, known)
        if self.memory is not None:
            try:
                self.memory.add_recording(audio_path.name, segments, started, decisions)
            except Exception as exc:  # memory mirror must never break the check
                flags.append(Flag(reason="MEMORY_MIRROR_FAILED", detail={"error": str(exc)[:300]}))
        # draft record updates now, the day the decision arrives, instead of waiting for a photo to catch it
        pending, conflicts = reconcile(self.records_at, self.store, known)
        flags += [f for f in conflicts if f.detail.get("item_tag") in {d.item_tag for d in decisions}]
        report = IngestReport(
            recording=ref, started_at=started, known_at=known, segments=len(segments),
            decisions_stored=decisions, flagged=flags, record_updates=pending,
            usage={"transcription": asr_usage, "extraction": llm_usage, "transcriber": self.transcriber.name},
        )
        self.store.mark_ingested(content_hash, "recording", audio_path.name, known, report.model_dump(mode="json"))
        return report

    # ---------- photos ----------
    def read_photo(
        self, photo_path: str | Path, observed_at: str | datetime | None = None, device_id: str = "CAM-00"
    ) -> tuple[Sighting, dict]:
        photo_path = Path(photo_path)
        img, clean, taken = load_photo(photo_path)
        observed = parse_time(observed_at) or parse_time(taken) or self.clock()
        raw = self.reader.read(img, clean)
        ocr = None
        if isinstance(self.reader, LLMLabelReader) and tesseract_available():
            ocr = ocr_text(img)[0]
        h = hashlib.sha256(clean).hexdigest()
        ref = SourceRef(kind="photo", ref=photo_path.name, locator=f"sha256:{h[:12]}, device {device_id}")
        sighting = build_sighting(raw, self.records, ref, observed, device_id, ocr)
        if "PERSON_IN_FRAME" not in sighting.issues:
            self.store.add_sighting(sighting, self.clock())
            if self.memory is not None:
                try:
                    self.memory.add_sighting(sighting)
                except Exception as exc:
                    sighting.issues.append(f"MEMORY_MIRROR_FAILED: {str(exc)[:120]}")
        return sighting, {"reader": raw.reader, **raw.usage}

    def check_here(
        self,
        photo_path: str | Path,
        observed_at: str | datetime | None = None,
        device_id: str = "CAM-00",
        valid_at: str | datetime | None = None,
        knowledge_as_of: str | datetime | None = None,
    ) -> CheckResult:
        sighting, usage = self.read_photo(photo_path, observed_at, device_id)
        now = self.clock()
        ka = parse_time(knowledge_as_of)
        result = check(
            sighting, self.records_at(ka or now), self.store,
            valid_at=parse_time(valid_at), knowledge_as_of=ka, now=now,
        )
        if ka is None:
            # link each drafted update to the approval queue (queued once, however many photos show it)
            for a in result.actions:
                if a.type == "update_record" and "update_key" in a.payload:
                    u = self._queue_drafted(a.payload, now)
                    if u is not None:
                        a.payload.update(update_id=u.id, status=u.status)
        result.usage = usage
        return result

    def _queue_drafted(self, payload: dict, now: datetime) -> RecordUpdate | None:
        for u in self.store.list_updates():
            if u.dedupe_key() == payload["update_key"]:
                return u
        # not queued yet (e.g. a database from before reconcile existed): reconcile now
        reconcile(self.records_at, self.store, now)
        return next((u for u in self.store.list_updates() if u.dedupe_key() == payload["update_key"]), None)

    # ---------- where is it, and what is around it ----------
    def where_is(self, item: str, valid_at: str | datetime | None = None,
                 knowledge_as_of: str | datetime | None = None) -> ItemLocation:
        tag = self.records.resolve_tag(item)
        if tag is None:
            raise ValueError(f"'{item}' is not a known equipment tag in this project. Not guessing a match.")
        now = self.clock()
        ka = parse_time(knowledge_as_of) or now
        return where_is(self.records_at(ka), self.store, tag, parse_time(valid_at) or now, ka)

    def whats_planned(self, room: str | None = None, photo_path: str | Path | None = None,
                      valid_at: str | datetime | None = None,
                      knowledge_as_of: str | datetime | None = None) -> RoomView:
        """What belongs in a room and what is there. The room comes from its tag or spoken name, or from a
        photo of the room sign (read without being stored as a sighting)."""
        if photo_path is not None:
            img, clean, _ = load_photo(Path(photo_path))
            raw = self.reader.read(img, clean)
            ref = SourceRef(kind="photo", ref=Path(photo_path).name)
            sighting = build_sighting(raw, self.records, ref, self.clock(), "CAM-00", None)
            if "PERSON_IN_FRAME" in sighting.issues:
                raise ValueError("A person is in frame. Retake the photo of the room sign without people.")
            tag = sighting.room_tag
            if tag is None:
                raise ValueError("No readable room tag in the photo. Retake it with the room sign in frame, "
                                 "or pass the room name.")
        else:
            tag = self.records.resolve_room(room)
            if tag is None:
                raise ValueError(f"'{room}' is not a room in this project's room register. Not guessing a match.")
        now = self.clock()
        ka = parse_time(knowledge_as_of) or now
        return room_view(self.records_at(ka), self.store, tag, parse_time(valid_at) or now, ka)

    # ---------- record updates (approval queue) ----------
    def record_updates(self, status: str | None = "pending", item: str | None = None) -> list[RecordUpdate]:
        tag = self.records.resolve_tag(item) if item else None
        if item and tag is None:
            raise ValueError(f"'{item}' is not a known equipment tag in this project.")
        return self.store.list_updates(status or None, tag)

    def decide_record_update(self, update_id: int, approve: bool, by_role: str, note: str | None = None,
                             at: str | datetime | None = None) -> RecordUpdate:
        """Approve or reject a pending update. `by_role` is a role ("project engineer"), never a person's name.

        The queue is reconciled first, so an update whose decision was superseded since it was drafted is
        withdrawn instead of approved.
        """
        if not (by_role or "").strip():
            raise ValueError("Say who decides, as a role (e.g. 'project engineer').")
        when = parse_time(at) or self.clock()
        reconcile(self.records_at, self.store, when)
        return self.store.set_update_status(int(update_id), "approved" if approve else "rejected", when,
                                            by=by_role.strip().lower(), note=note)

    # ---------- questions ----------
    def what_was_decided(
        self, item: str, valid_at: str | datetime | None = None, knowledge_as_of: str | datetime | None = None
    ) -> dict:
        tag = self.records.resolve_tag(item)
        if tag is None:
            return {"item": item, "matched": False,
                    "flag": f"'{item}' is not a known equipment tag in this project. Not guessing a match."}
        now = self.clock()
        va = parse_time(valid_at) or now
        ka = parse_time(knowledge_as_of) or now
        current = {}
        for attr in Attribute:
            rows = self.store.as_of(tag, attr, va, ka)
            current[attr.value] = [r.model_dump(mode="json") for r in rows]
        records = self.records_at(ka)
        row = records.schedule.get(tag)
        records_view = {
            "equipment_schedule": ({"room_tag": row.room_tag, "model": row.model,
                                    "source": records.schedule_source(row).model_dump()} if row else None),
            "purchase_orders": [{"po": p.po_number, "line": p.line, "model": p.model,
                                 "source": records.po_source(p).model_dump()}
                                for p in records.po_lines_for(tag)],
            "drawings": [records.drawing_source(d).model_dump() for d in records.drawings_for(tag)],
        }
        updates = [u for u in self.store.list_updates(item=tag) if u.proposed_at and u.proposed_at <= ka]
        timeline = [r.model_dump(mode="json") for r in self.store.timeline(tag, known_at=ka)]
        summary = []
        loc = current["install_location"]
        if loc:
            d = loc[0]
            who = d["speaker_role"] if d["speaker_role"] != "unknown" else "speaker not identified"
            summary.append(f"{tag} goes to {d['value']} - {who}, {fmt(parse_time(d['valid_from']))} "
                           f"({d['source']['ref']} {d['source'].get('locator') or ''}).")
            if row and row.room_tag != d["value"]:
                summary.append(f"Equipment schedule still says {row.room_tag}: out of date.")
        elif row:
            summary.append(f"No decision heard on site; schedule says {row.room_tag}.")
        if len(loc) > 1:
            summary.append("Conflicting location decisions; needs a person.")
        waiting = [u for u in updates if u.status == "pending" or (u.decided_at and u.decided_at > ka)]
        if waiting:
            summary.append("Record updates awaiting approval: " + ", ".join(f"#{u.id}" for u in waiting) + ".")
        return {
            "item": tag, "matched": True, "valid_at": va.isoformat(), "knowledge_as_of": ka.isoformat(),
            "summary": " ".join(summary), "current": current, "records": records_view, "timeline": timeline,
            "record_updates": [u.model_dump(mode="json") for u in updates],
        }
