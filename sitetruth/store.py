"""Bitemporal memory for decisions, plus an append-only log of sightings.

Two timelines per decision:
  valid time  (valid_from / valid_to): when the decision held on site
  system time (known_from / known_to): when SiteTruth's memory held this version

That lets us answer both "where should CH-2 go now?" and "what did we know on
2 December, when the crew installed it?". Rows are never updated in place except
to close their system time, so every past state of memory can be replayed.

Sightings (what photos show) live in a separate table on purpose: a photo of
CH-2 in the wrong room is evidence to check, never a decision that replaces
the plan.
"""

from __future__ import annotations

import functools
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from .schemas import Attribute, Decision, RecordUpdate, Sighting, SourceRef, StoredDecision

_FMT = "%Y-%m-%dT%H:%M:%S.%fZ"


def to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def ts(dt: datetime) -> str:
    return to_utc(dt).strftime(_FMT)


def from_ts(s: str | None) -> datetime | None:
    if s is None:
        return None
    return datetime.strptime(s, _FMT).replace(tzinfo=timezone.utc)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    origin_id INTEGER,
    item_tag TEXT NOT NULL,
    attribute TEXT NOT NULL,
    value TEXT NOT NULL,
    valid_from TEXT NOT NULL,
    valid_to TEXT,
    known_from TEXT NOT NULL,
    known_to TEXT,
    speaker_role TEXT NOT NULL,
    confidence REAL NOT NULL,
    source_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_dec_item ON decisions(item_tag, attribute);
CREATE TABLE IF NOT EXISTS sightings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_tag TEXT,
    room_tag TEXT,
    observed_at TEXT NOT NULL,
    known_at TEXT NOT NULL,
    sighting_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS record_updates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dedupe_key TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL,
    item_tag TEXT NOT NULL,
    proposed_at TEXT NOT NULL,
    decided_at TEXT,
    update_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ingested (
    content_hash TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    ref TEXT NOT NULL,
    known_at TEXT NOT NULL,
    report_json TEXT
);
"""


class SystemTimeError(ValueError):
    pass


def _locked(fn):
    @functools.wraps(fn)
    def wrapper(self, *a, **kw):
        with self._lock:
            return fn(self, *a, **kw)

    return wrapper


class DecisionStore:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # MCP servers call tools from worker threads; one connection, serialised by a lock.
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self.db.executescript(_SCHEMA)

    def close(self) -> None:
        self.db.close()

    # ---------- decisions ----------
    def _row(self, r: sqlite3.Row) -> StoredDecision:
        return StoredDecision(
            id=r["id"],
            item_tag=r["item_tag"],
            attribute=Attribute(r["attribute"]),
            value=r["value"],
            valid_from=from_ts(r["valid_from"]),
            valid_to=from_ts(r["valid_to"]),
            known_from=from_ts(r["known_from"]),
            known_to=from_ts(r["known_to"]),
            speaker_role=r["speaker_role"],
            confidence=r["confidence"],
            source=SourceRef.model_validate_json(r["source_json"]),
        )

    def _active(self, item: str, attribute: str) -> list[sqlite3.Row]:
        return list(
            self.db.execute(
                "SELECT * FROM decisions WHERE item_tag=? AND attribute=? AND known_to IS NULL ORDER BY valid_from",
                (item, attribute),
            )
        )

    @_locked
    def assert_decision(self, d: Decision, known_at: datetime) -> StoredDecision:
        """Record a decision learned at `known_at` (system time).

        Idempotent: asserting the same decision from the same source twice is a no-op.
        A later decision on the same item/attribute closes the earlier one's valid time
        (as a new system-time version, so the old state stays queryable).
        Decisions arriving late (said earlier than ones we already hold) slot in correctly.
        """
        attr = d.attribute.value
        vf = ts(d.valid_from)
        ka = ts(known_at)
        src = d.source.model_dump_json()
        with self.db:
            active = self._active(d.item_tag, attr)
            for r in active:
                if r["known_from"] > ka:
                    raise SystemTimeError(
                        f"known_at {ka} is earlier than an existing version known from {r['known_from']}"
                    )
                if r["value"] == d.value and r["valid_from"] == vf and r["source_json"] == src:
                    return self._row(r)  # duplicate assertion

            later = [r["valid_from"] for r in active if r["valid_from"] > vf]
            new_valid_to = min(later) if later else None

            for r in active:
                overlaps = r["valid_from"] < vf and (r["valid_to"] is None or r["valid_to"] > vf)
                if overlaps:
                    self.db.execute("UPDATE decisions SET known_to=? WHERE id=?", (ka, r["id"]))
                    self.db.execute(
                        """INSERT INTO decisions (origin_id,item_tag,attribute,value,valid_from,valid_to,
                           known_from,known_to,speaker_role,confidence,source_json)
                           VALUES (?,?,?,?,?,?,?,NULL,?,?,?)""",
                        (r["origin_id"], r["item_tag"], r["attribute"], r["value"], r["valid_from"], vf,
                         ka, r["speaker_role"], r["confidence"], r["source_json"]),
                    )
            cur = self.db.execute(
                """INSERT INTO decisions (origin_id,item_tag,attribute,value,valid_from,valid_to,
                   known_from,known_to,speaker_role,confidence,source_json)
                   VALUES (NULL,?,?,?,?,?,?,NULL,?,?,?)""",
                (d.item_tag, attr, d.value, vf, new_valid_to, ka, d.speaker_role, d.confidence, src),
            )
            new_id = cur.lastrowid
            self.db.execute("UPDATE decisions SET origin_id=? WHERE id=?", (new_id, new_id))
            return self._row(self.db.execute("SELECT * FROM decisions WHERE id=?", (new_id,)).fetchone())

    @_locked
    def as_of(
        self, item: str, attribute: Attribute | str, valid_at: datetime, known_at: datetime
    ) -> list[StoredDecision]:
        """Decisions that held at `valid_at`, as SiteTruth knew them at `known_at`.

        More than one result means two decisions conflict for the same moment.
        """
        attr = attribute.value if isinstance(attribute, Attribute) else attribute
        va, ka = ts(valid_at), ts(known_at)
        rows = self.db.execute(
            """SELECT * FROM decisions WHERE item_tag=? AND attribute=?
               AND valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)
               AND known_from <= ? AND (known_to IS NULL OR known_to > ?)
               ORDER BY valid_from DESC, id DESC""",
            (item, attr, va, va, ka, ka),
        )
        return [self._row(r) for r in rows]

    @_locked
    def timeline(self, item: str, known_at: datetime | None = None) -> list[StoredDecision]:
        """All decision intervals for an item as known at `known_at` (default: now)."""
        if known_at is None:
            rows = self.db.execute(
                "SELECT * FROM decisions WHERE item_tag=? AND known_to IS NULL ORDER BY attribute, valid_from",
                (item,),
            )
        else:
            ka = ts(known_at)
            rows = self.db.execute(
                """SELECT * FROM decisions WHERE item_tag=? AND known_from <= ?
                   AND (known_to IS NULL OR known_to > ?) ORDER BY attribute, valid_from""",
                (item, ka, ka),
            )
        return [self._row(r) for r in rows]

    @_locked
    def audit(self, item: str) -> list[StoredDecision]:
        """Every version ever stored for an item, including superseded system-time versions."""
        rows = self.db.execute("SELECT * FROM decisions WHERE item_tag=? ORDER BY id", (item,))
        return [self._row(r) for r in rows]

    @_locked
    def items(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT DISTINCT item_tag FROM decisions ORDER BY item_tag")]

    # ---------- ingestion log (idempotency) ----------
    @_locked
    def already_ingested(self, content_hash: str) -> dict | None:
        r = self.db.execute("SELECT * FROM ingested WHERE content_hash=?", (content_hash,)).fetchone()
        if r is None:
            return None
        return {"kind": r["kind"], "ref": r["ref"], "known_at": r["known_at"],
                "report": json.loads(r["report_json"]) if r["report_json"] else None}

    @_locked
    def mark_ingested(self, content_hash: str, kind: str, ref: str, known_at: datetime, report: dict) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO ingested VALUES (?,?,?,?,?)",
                (content_hash, kind, ref, ts(known_at), json.dumps(report, default=str)),
            )

    # ---------- sightings ----------
    @_locked
    def add_sighting(self, s: Sighting, known_at: datetime) -> int:
        with self.db:
            cur = self.db.execute(
                "INSERT INTO sightings (item_tag, room_tag, observed_at, known_at, sighting_json) VALUES (?,?,?,?,?)",
                (s.item_tag, s.room_tag, ts(s.observed_at), ts(known_at), s.model_dump_json()),
            )
            return cur.lastrowid

    @_locked
    def sightings_for(self, item: str, known_at: datetime | None = None) -> list[Sighting]:
        if known_at is None:
            rows = self.db.execute(
                "SELECT sighting_json FROM sightings WHERE item_tag=? ORDER BY observed_at", (item,)
            )
        else:
            rows = self.db.execute(
                "SELECT sighting_json FROM sightings WHERE item_tag=? AND known_at <= ? ORDER BY observed_at",
                (item, ts(known_at)),
            )
        return [Sighting.model_validate_json(r[0]) for r in rows]

    @_locked
    def sightings_in_room(self, room: str, known_at: datetime | None = None) -> list[Sighting]:
        """Every sighting whose photo showed this room (any item, matched or not), oldest first."""
        q, args = "SELECT sighting_json FROM sightings WHERE room_tag=?", [room]
        if known_at is not None:
            q, args = q + " AND known_at <= ?", args + [ts(known_at)]
        return [Sighting.model_validate_json(r[0]) for r in self.db.execute(q + " ORDER BY observed_at", args)]

    # ---------- record updates (approval queue) ----------
    def _update(self, r: sqlite3.Row) -> RecordUpdate:
        u = RecordUpdate.model_validate_json(r["update_json"])
        u.id, u.status = r["id"], r["status"]
        return u

    @_locked
    def propose_update(self, u: RecordUpdate, at: datetime) -> RecordUpdate:
        """Queue an update for approval. Idempotent: the same change from the same decision is queued once,
        and an update a person already approved or rejected is not proposed again."""
        key = u.dedupe_key()
        r = self.db.execute("SELECT * FROM record_updates WHERE dedupe_key=?", (key,)).fetchone()
        if r is not None:
            return self._update(r)
        u = u.model_copy(update={"id": None, "status": "pending", "proposed_at": at})
        with self.db:
            cur = self.db.execute(
                "INSERT INTO record_updates (dedupe_key,status,item_tag,proposed_at,update_json) VALUES (?,?,?,?,?)",
                (key, "pending", u.item_tag, ts(at), u.model_dump_json()))
        return self.get_update(cur.lastrowid)

    @_locked
    def get_update(self, update_id: int) -> RecordUpdate | None:
        r = self.db.execute("SELECT * FROM record_updates WHERE id=?", (update_id,)).fetchone()
        return self._update(r) if r else None

    @_locked
    def list_updates(self, status: str | None = None, item: str | None = None) -> list[RecordUpdate]:
        q, args = "SELECT * FROM record_updates WHERE 1=1", []
        if status:
            q, args = q + " AND status=?", args + [status]
        if item:
            q, args = q + " AND item_tag=?", args + [item]
        return [self._update(r) for r in self.db.execute(q + " ORDER BY id", args)]

    @_locked
    def set_update_status(self, update_id: int, status: str, at: datetime, by: str | None = None,
                          note: str | None = None) -> RecordUpdate:
        """Approve, reject or withdraw a pending update. Only pending updates can change status."""
        u = self.get_update(update_id)
        if u is None:
            raise ValueError(f"No record update #{update_id}.")
        if u.status != "pending":
            raise ValueError(f"Record update #{update_id} is already {u.status}"
                             + (f" ({u.note})" if u.note else "") + "; only pending updates can be decided.")
        if u.proposed_at and to_utc(at) < to_utc(u.proposed_at):
            raise SystemTimeError(f"Update #{update_id} was proposed at {u.proposed_at}; it cannot be decided "
                                  f"earlier ({at}).")
        u = u.model_copy(update={"status": status, "decided_at": at, "decided_by": by, "note": note})
        with self.db:
            self.db.execute("UPDATE record_updates SET status=?, decided_at=?, update_json=? WHERE id=?",
                            (status, ts(at), u.model_dump_json(), update_id))
        return u

    @_locked
    def approved_updates(self, known_at: datetime | None = None) -> list[RecordUpdate]:
        """Approved updates in approval order; with known_at, only those approved by then."""
        if known_at is None:
            rows = self.db.execute(
                "SELECT * FROM record_updates WHERE status='approved' ORDER BY decided_at, id")
        else:
            rows = self.db.execute(
                "SELECT * FROM record_updates WHERE status='approved' AND decided_at <= ? ORDER BY decided_at, id",
                (ts(known_at),))
        return [self._update(r) for r in rows]
