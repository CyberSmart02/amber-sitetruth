"""Project records: what the systems know (orders, equipment schedule, drawings, rooms).

Loaded from plain CSV files so any team can swap in their own project.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from .schemas import SourceRef
from .text import canonical_model, canonical_tag, compact, contains_key, spaced, tag_key


@dataclass(frozen=True)
class Room:
    tag: str
    level: str
    name: str
    drawing_sheet: str
    aliases: tuple[str, ...]
    row: int


@dataclass(frozen=True)
class ScheduleRow:
    tag: str
    description: str
    manufacturer: str
    model: str
    room_tag: str
    rev: str
    issued: str
    row: int
    amended: str = ""  # set when an approved SiteTruth update changed this row (never written to the CSV)


@dataclass(frozen=True)
class POLine:
    po_number: str
    line: int
    tag: str
    description: str
    manufacturer: str
    model: str
    qty: int
    deliver_to: str
    status: str
    row: int
    amended: str = ""


@dataclass(frozen=True)
class Drawing:
    sheet: str
    title: str
    level: str
    rev: str
    rooms: tuple[str, ...]
    equipment_tags: tuple[str, ...]
    row: int
    amended: str = ""


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def _split(value: str) -> tuple[str, ...]:
    return tuple(v.strip() for v in value.split(";") if v.strip())


@dataclass
class ProjectRecords:
    root: Path
    project_name: str
    rooms: dict[str, Room] = field(default_factory=dict)
    schedule: dict[str, ScheduleRow] = field(default_factory=dict)
    po_lines: list[POLine] = field(default_factory=list)
    drawings: list[Drawing] = field(default_factory=list)

    # ---------- loading ----------
    @classmethod
    def load(cls, root: str | Path) -> "ProjectRecords":
        root = Path(root)
        name = root.name
        meta = root / "project.txt"
        if meta.exists():
            name = meta.read_text(encoding="utf-8").strip().splitlines()[0]
        rec = cls(root=root, project_name=name)
        for i, r in enumerate(_read_csv(root / "rooms.csv"), start=2):
            tag = r["room_tag"].upper()
            rec.rooms[tag] = Room(tag, r["level"], r["name"], r["drawing_sheet"], _split(r.get("aliases", "")), i)
        for i, r in enumerate(_read_csv(root / "equipment_schedule.csv"), start=2):
            tag = canonical_tag(r["tag"]) or r["tag"]
            rec.schedule[tag] = ScheduleRow(
                tag, r["description"], r["manufacturer"], r["model"], r["room_tag"].upper(), r["rev"], r["issued"], i
            )
        for i, r in enumerate(_read_csv(root / "purchase_orders.csv"), start=2):
            rec.po_lines.append(
                POLine(
                    r["po_number"], int(r["line"]), canonical_tag(r["tag"]) or r["tag"], r["description"],
                    r["manufacturer"], r["model"], int(r["qty"]), r["deliver_to"].upper(), r["status"], i,
                )
            )
        for i, r in enumerate(_read_csv(root / "drawings.csv"), start=2):
            rec.drawings.append(
                Drawing(
                    r["sheet"], r["title"], r["level"], r["rev"],
                    tuple(x.upper() for x in _split(r["rooms"])),
                    tuple(canonical_tag(x) or x for x in _split(r["equipment_tags"])),
                    i,
                )
            )
        rec._validate()
        return rec

    def _validate(self) -> None:
        for row in self.schedule.values():
            if row.room_tag not in self.rooms:
                raise ValueError(f"equipment_schedule row {row.row}: unknown room {row.room_tag}")

    # ---------- lookups ----------
    def known_tags(self) -> set[str]:
        return set(self.schedule) | {p.tag for p in self.po_lines}

    def po_lines_for(self, tag: str) -> list[POLine]:
        return [p for p in self.po_lines if p.tag == tag]

    def drawings_for(self, tag: str) -> list[Drawing]:
        return [d for d in self.drawings if tag in d.equipment_tags]

    def room_keys(self, room: Room) -> list[str]:
        keys = [compact(room.tag)] + [compact(a) for a in room.aliases]
        return [k for k in keys if k]

    def room_phrases(self, room: Room) -> list[str]:
        """Spaced phrases for a room (used for negation checks in speech)."""
        return [spaced(room.tag)] + [spaced(a) for a in room.aliases]

    def resolve_room(self, raw: str | None) -> str | None:
        """Exact match of a room reference (tag or alias) to a room tag."""
        if not raw:
            return None
        c = compact(raw)
        for room in self.rooms.values():
            if c in self.room_keys(room):
                return room.tag
        return None

    def rooms_in_text(self, text: str) -> set[str]:
        """All rooms whose tag or alias appears inside free text (OCR, transcripts)."""
        c = compact(text)
        return {room.tag for room in self.rooms.values() if any(contains_key(c, k) for k in self.room_keys(room))}

    def tags_in_text(self, text: str) -> set[str]:
        c = compact(text)
        return {t for t in self.known_tags() if contains_key(c, tag_key(t))}

    def resolve_tag(self, raw: str | None) -> str | None:
        tag = canonical_tag(raw)
        return tag if tag in self.known_tags() else None

    def expected_model(self, tag: str) -> tuple[str | None, str, list[SourceRef]]:
        """Model the records expect, preferring the order line over the schedule."""
        lines = self.po_lines_for(tag)
        if lines:
            p = lines[0]
            return p.model, "purchase_order", [self.po_source(p)]
        row = self.schedule.get(tag)
        if row:
            return row.model, "equipment_schedule", [self.schedule_source(row)]
        return None, "none", []

    @staticmethod
    def same_model(a: str | None, b: str | None) -> bool:
        return bool(a and b and canonical_model(a) == canonical_model(b))

    # ---------- sources ----------
    def schedule_source(self, row: ScheduleRow) -> SourceRef:
        return SourceRef(
            kind="equipment_schedule",
            ref=f"equipment_schedule.csv ({row.rev}, issued {row.issued})",
            locator=f"row {row.row}" + (f"; {row.amended}" if row.amended else ""),
            quote=f"{row.tag} | {row.model} | {row.room_tag}",
        )

    def po_source(self, p: POLine) -> SourceRef:
        return SourceRef(
            kind="purchase_order",
            ref=f"{p.po_number} line {p.line}",
            locator=f"purchase_orders.csv row {p.row}" + (f"; {p.amended}" if p.amended else ""),
            quote=f"{p.tag} | {p.manufacturer} {p.model} | qty {p.qty} | {p.status}",
        )

    def drawing_source(self, d: Drawing) -> SourceRef:
        return SourceRef(
            kind="drawing",
            ref=f"{d.sheet} rev {d.rev}",
            locator=f"drawings.csv row {d.row}" + (f"; {d.amended}" if d.amended else ""),
            quote=f"{d.title}: {', '.join(d.equipment_tags)}",
        )

    def room_source(self, room: Room) -> SourceRef:
        return SourceRef(
            kind="room_register",
            ref=f"rooms.csv {room.tag}",
            locator=f"row {room.row}",
            quote=f"{room.tag} = {room.name} (sheet {room.drawing_sheet})",
        )
