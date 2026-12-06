"""Record updates: draft them from grounded decisions, queue them for approval, layer approved ones over the records.

  draft_updates   what would have to change in the records for them to agree with a decision
  as_action       the same update as a check's `update_record` action (the checker and the queue share drafts)
  apply_updates   the records with approved updates layered on top (the CSV files are never rewritten)
  reconcile       after a recording is ingested: draft every update the current decisions call for, and
                  withdraw pending ones that no decision supports any more

Decisions are evidence; records change only when a person approves. That keeps the site's own mistakes
(and any model mistake that slipped past grounding) out of the project's systems.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime

from .records import ProjectRecords
from .schemas import Action, Attribute, Flag, RecordUpdate, StoredDecision


def draft_updates(item: str, attr: Attribute, d: StoredDecision, records: ProjectRecords) -> list[RecordUpdate]:
    """Updates that would make `records` agree with decision `d`. Empty when they already agree."""
    common = dict(item_tag=item, attribute=attr, because=d.source, decision_id=d.id)
    out: list[RecordUpdate] = []
    if attr is Attribute.install_location:
        # schedule and drawings are checked independently: approving the schedule change alone must not
        # make the drawing changes look unnecessary
        row = records.schedule.get(item)
        if row and row.room_tag != d.value:
            out.append(RecordUpdate(
                record="equipment_schedule", key=item, target=f"equipment_schedule.csv row {row.row}", op="set",
                field="room_tag", from_value=row.room_tag, to_value=d.value,
                summary=f"Change {item} room from {row.room_tag} to {d.value}.",
                record_source=records.schedule_source(row), **common))
        for dr in records.drawings_for(item):
            if d.value not in dr.rooms:
                out.append(RecordUpdate(
                    record="drawing", key=dr.sheet, target=f"drawing {dr.sheet} rev {dr.rev}", op="remove",
                    field="equipment_tags", to_value=item,
                    summary=f"Remove {item} from {dr.sheet} ({', '.join(dr.rooms)}).",
                    record_source=records.drawing_source(dr), **common))
        for dr in records.drawings:
            if d.value in dr.rooms and item not in dr.equipment_tags:
                out.append(RecordUpdate(
                    record="drawing", key=dr.sheet, target=f"drawing {dr.sheet} rev {dr.rev}", op="add",
                    field="equipment_tags", to_value=item, summary=f"Add {item} to {dr.sheet} ({d.value}).",
                    record_source=records.drawing_source(dr), **common))
        return out

    rec_model, rec_from, rec_src = records.expected_model(item)
    if not rec_model or records.same_model(rec_model, d.value):
        return out
    if rec_from == "purchase_order":
        p = records.po_lines_for(item)[0]
        record, key = "purchase_order", f"{p.po_number} line {p.line}"
    else:
        record, key = "equipment_schedule", item
    out.append(RecordUpdate(
        record=record, key=key, target=rec_src[0].ref, op="set", field="model", from_value=rec_model,
        to_value=d.value, summary=f"Change {item} model from {rec_model} to {d.value}.",
        record_source=rec_src[0], **common))
    return out


def as_action(u: RecordUpdate) -> Action:
    payload = {"because": u.because.model_dump(), "requires_approval": True, "record": u.record, "key": u.key,
               "op": u.op, "field": u.field, "to": u.to_value, "update_key": u.dedupe_key()}
    if u.op == "set":
        payload["from"] = u.from_value
    if u.id is not None:
        payload.update(update_id=u.id, status=u.status)
    return Action(type="update_record", target=u.target, summary=u.summary, payload=payload)


def _note(u: RecordUpdate, fmt) -> str:
    when = fmt(u.decided_at) if u.decided_at else "?"
    return f"amended by SiteTruth update #{u.id} (approved {when} by {u.decided_by})"


def apply_updates(records: ProjectRecords, updates: list[RecordUpdate], fmt=None) -> ProjectRecords:
    """A copy of `records` with approved updates applied in approval order. The base records are untouched."""
    if not updates:
        return records
    fmt = fmt or (lambda dt: dt.isoformat())
    out = dataclasses.replace(records, schedule=dict(records.schedule), po_lines=list(records.po_lines),
                              drawings=list(records.drawings))

    def amend(old: str, note: str) -> str:
        return f"{old}; {note}" if old else note

    for u in updates:
        note = _note(u, fmt)
        if u.record == "equipment_schedule" and u.key in out.schedule:
            row = out.schedule[u.key]
            out.schedule[u.key] = dataclasses.replace(row, **{u.field: u.to_value, "amended": amend(row.amended, note)})
        elif u.record == "purchase_order":
            for i, p in enumerate(out.po_lines):
                if f"{p.po_number} line {p.line}" == u.key:
                    out.po_lines[i] = dataclasses.replace(p, **{u.field: u.to_value,
                                                                "amended": amend(p.amended, note)})
        elif u.record == "drawing":
            for i, dr in enumerate(out.drawings):
                if dr.sheet != u.key:
                    continue
                tags = list(dr.equipment_tags)
                if u.op == "add" and u.to_value not in tags:
                    tags.append(u.to_value)
                elif u.op == "remove":
                    tags = [t for t in tags if t != u.to_value]
                out.drawings[i] = dataclasses.replace(dr, equipment_tags=tuple(tags),
                                                      amended=amend(dr.amended, note))
    return out


def reconcile(records_at, store, at: datetime) -> tuple[list[RecordUpdate], list[Flag]]:
    """Bring the approval queue in line with the decisions in force at `at`.

    records_at(t) gives the records as known at t (base records plus updates approved by then).
    Returns the pending updates after reconciling, and flags for items whose decisions conflict
    (no update is drafted for those: a person has to settle the conflict first).
    """
    records = records_at(at)
    wanted: set[str] = set()
    flags: list[Flag] = []
    for item in store.items():
        for attr in Attribute:
            ds = store.as_of(item, attr, at, at)
            if not ds:
                continue
            if len({d.value.upper() for d in ds}) > 1:
                flags.append(Flag(reason="DECISION_CONFLICT",
                                  detail={"item_tag": item, "attribute": attr.value,
                                          "values": sorted({d.value for d in ds})},
                                  source=ds[0].source))
                continue
            for u in draft_updates(item, attr, ds[0], records):
                stored = store.propose_update(u, at)
                if stored.status == "pending":
                    wanted.add(stored.dedupe_key())
    for p in store.list_updates("pending"):
        # a backfilled recording (ingested with an earlier known_at) must not withdraw later proposals
        if p.dedupe_key() not in wanted and p.proposed_at and p.proposed_at <= at:
            store.set_update_status(p.id, "withdrawn", at, by="sitetruth",
                                    note="No current decision calls for this change any more "
                                         "(superseded, in conflict, or the record already agrees).")
    return store.list_updates("pending"), flags
