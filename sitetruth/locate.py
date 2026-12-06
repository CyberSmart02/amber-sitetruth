"""Where is it, and what is around it?

  where_is(item)    last sighting (photo, time, room) against where the item should be: the latest decision
                    heard on site, else the records. An item last seen at its order's delivery point is
                    "at_delivery_point" (staged, waiting to move), not misplaced.
  room_view(room)   what belongs in a room, what has been seen there, what is missing, what should not be there.

Both read only what SiteTruth already holds: sightings from checked photos, decisions, and the records as known
at the requested time. A sighting is evidence of where something was when the photo was taken, never a plan.
"""

from __future__ import annotations

from datetime import datetime

from .checker import fmt
from .records import ProjectRecords
from .schemas import (Attribute, ItemLocation, RoomItem, RoomView, Sighting, SourceRef, StoredDecision)
from .store import DecisionStore, to_utc


def _photo_source(s: Sighting) -> SourceRef:
    return s.photo.model_copy(update={"locator": f"{s.photo.locator}, taken {fmt(s.observed_at)}"})


def _sightings(store: DecisionStore, tag: str, valid_at: datetime, known_at: datetime) -> list[Sighting]:
    """Legible sightings of `tag` taken by `valid_at` and known by `known_at`, newest first, one per photo."""
    seen, out = set(), []
    for s in sorted(store.sightings_for(tag, known_at), key=lambda s: s.observed_at, reverse=True):
        if not s.legible or to_utc(s.observed_at) > to_utc(valid_at) or s.photo.locator in seen:
            continue
        seen.add(s.photo.locator)
        out.append(s)
    return out


def planned_room(records: ProjectRecords, store: DecisionStore, tag: str, valid_at: datetime,
                 known_at: datetime) -> tuple[str | None, str, list[StoredDecision], list[SourceRef]]:
    """(room, where it comes from, the decisions in force, sources). More than one decision = conflict."""
    ds = store.as_of(tag, Attribute.install_location, valid_at, known_at)
    if len({d.value for d in ds}) > 1:
        return None, "none", ds, [d.source for d in ds]
    if ds:
        return ds[0].value, "decision", ds, [ds[0].source]
    row = records.schedule.get(tag)
    if row:
        return row.room_tag, "equipment_schedule", [], [records.schedule_source(row)]
    return None, "none", [], []


def _room_name(records: ProjectRecords, room: str | None) -> str:
    r = records.rooms.get(room or "")
    return f"{room} ({r.name})" if r else str(room)


def where_is(records: ProjectRecords, store: DecisionStore, tag: str, valid_at: datetime,
             known_at: datetime) -> ItemLocation:
    plan, plan_from, decisions, plan_src = planned_room(records, store, tag, valid_at, known_at)
    sightings = _sightings(store, tag, valid_at, known_at)
    last = sightings[0] if sightings else None
    po = (records.po_lines_for(tag) or [None])[0]
    sources: list[SourceRef] = ([_photo_source(last)] if last else []) + plan_src
    if po:
        sources.append(records.po_source(po))
    if last and last.room_tag and last.room_tag in records.rooms:
        sources.append(records.room_source(records.rooms[last.room_tag]))

    def said(d: StoredDecision) -> str:
        who = d.speaker_role if d.speaker_role != "unknown" else "speaker not identified"
        return f"decided on site ({who}, {fmt(d.valid_from)}, {d.source.ref} at {d.source.locator})"

    why = (said(decisions[0]) if plan_from == "decision" else
           f"per equipment schedule {records.schedule[tag].rev}" if plan_from == "equipment_schedule" else "")
    seen = (f"Last seen in {_room_name(records, last.room_tag)} at {fmt(last.observed_at)} "
            f"({last.photo.ref}, {last.device_id})." if last and last.room_tag else "")

    if len(decisions) > 1:
        status = "decision_conflict"
        summary = (f"Conflicting decisions for where {tag} goes: "
                   + "; ".join(f"{d.value} ({said(d)})" for d in decisions) + ". " + seen).strip()
    elif last is None:
        status = "not_seen"
        summary = f"{tag} has not been seen in any checked photo. It should go to {_room_name(records, plan)}" \
                  + (f", {why}." if why else ".")
        if po:
            summary += f" {po.po_number} line {po.line} is {po.status}, delivery point {_room_name(records, po.deliver_to)}."
        else:
            summary += " It is on no purchase order."
    elif last.room_tag is None:
        status = "room_unknown"
        summary = (f"{tag} was last photographed at {fmt(last.observed_at)} ({last.photo.ref}) with no readable "
                   f"room tag, so where it is cannot be said.")
    elif plan is None:
        status = "no_plan"
        summary = f"{seen} No decision or schedule row says where {tag} goes."
    elif last.room_tag == plan:
        status = "in_place"
        summary = f"{seen} That is where it should be: {why}."
    elif po and last.room_tag == po.deliver_to:
        status = "at_delivery_point"
        summary = f"{seen} That is its delivery point ({po.po_number} line {po.line}); it goes to " \
                  f"{_room_name(records, plan)}, {why}."
    else:
        status = "wrong_place"
        summary = f"{seen} It should go to {_room_name(records, plan)}, {why}."

    return ItemLocation(
        item_tag=tag, status=status, last_seen_room=last.room_tag if last else None,
        last_seen_at=last.observed_at if last else None, planned_room=plan, planned_from=plan_from,
        order_status=po.status if po else None, delivered_to=po.deliver_to if po else None, summary=summary,
        sightings=[_photo_source(s) for s in sightings[:5]], sources=sources,
        confidence=round(last.confidence, 3) if last and last.room_tag else 0.0,
        needs_human=status in ("wrong_place", "decision_conflict", "room_unknown", "no_plan"),
        valid_at=valid_at, knowledge_as_of=known_at,
    )


def room_view(records: ProjectRecords, store: DecisionStore, room: str, valid_at: datetime,
              known_at: datetime) -> RoomView:
    items: list[RoomItem] = []
    planned, seen = [], []
    for tag in sorted(records.known_tags()):
        plan, plan_from, decisions, plan_src = planned_room(records, store, tag, valid_at, known_at)
        conflict = len(decisions) > 1
        loc = where_is(records, store, tag, valid_at, known_at)
        here_now = loc.last_seen_room == room
        if conflict and room in {d.value for d in decisions}:
            items.append(RoomItem(item_tag=tag, status="decision_conflict", last_seen_room=loc.last_seen_room,
                                  last_seen_at=loc.last_seen_at, message=loc.summary, sources=loc.sources))
            continue
        if plan == room:
            planned.append(tag)
            if here_now:
                seen.append(tag)
                status, msg = "in_place", f"{tag} belongs here and was last seen here at {fmt(loc.last_seen_at)}."
            elif loc.last_seen_room:
                status = "seen_elsewhere"
                msg = f"{tag} belongs here but was last seen in {_room_name(records, loc.last_seen_room)} at " \
                      f"{fmt(loc.last_seen_at)}."
            else:
                status = "not_seen"
                msg = f"{tag} belongs here but has not been seen here." + (
                    f" Order: {loc.order_status}, delivery point {loc.delivered_to}." if loc.order_status
                    else " It is on no purchase order.")
            items.append(RoomItem(item_tag=tag, status=status, planned_room=plan, planned_from=plan_from,
                                  last_seen_room=loc.last_seen_room, last_seen_at=loc.last_seen_at, message=msg,
                                  sources=plan_src + loc.sightings[:1]))
        elif here_now:
            seen.append(tag)
            staged = loc.status == "at_delivery_point"
            items.append(RoomItem(
                item_tag=tag, status="at_delivery_point" if staged else "should_not_be_here", planned_room=plan,
                planned_from=plan_from, last_seen_room=room, last_seen_at=loc.last_seen_at,
                message=(f"{tag} is staged here (its delivery point); it goes to {_room_name(records, plan)}."
                         if staged else
                         f"{tag} was last seen here at {fmt(loc.last_seen_at)} but goes to "
                         f"{_room_name(records, plan)}." if plan else
                         f"{tag} was last seen here but nothing says where it goes."),
                sources=loc.sightings[:1] + plan_src))

    # labels photographed here that match no record (e.g. an item nobody ordered)
    unknown: dict[str, Sighting] = {}
    for s in store.sightings_in_room(room, known_at):
        if s.item_tag is None and s.item_tag_raw and s.legible and to_utc(s.observed_at) <= to_utc(valid_at):
            unknown[s.item_tag_raw] = s
    for raw, s in sorted(unknown.items()):
        items.append(RoomItem(item_tag=None, item_tag_raw=raw, status="not_in_records", last_seen_room=room,
                              last_seen_at=s.observed_at,
                              message=f"A label reading '{raw}' was photographed here at {fmt(s.observed_at)}, but "
                                      f"no schedule row or order line has this tag. Not matched to anything.",
                              sources=[_photo_source(s)]))

    order = {"should_not_be_here": 0, "decision_conflict": 0, "not_in_records": 1, "seen_elsewhere": 2,
             "not_seen": 3, "at_delivery_point": 4, "in_place": 5}
    items.sort(key=lambda i: (order[i.status], i.item_tag or i.item_tag_raw or ""))
    counts = {}
    for i in items:
        counts[i.status] = counts.get(i.status, 0) + 1
    r = records.rooms[room]
    parts = [f"{len(planned)} item(s) belong in {room} ({r.name})"]
    for k, label in (("in_place", "in place"), ("seen_elsewhere", "seen elsewhere"), ("not_seen", "not seen yet"),
                     ("should_not_be_here", "should not be here"), ("at_delivery_point", "staged here"),
                     ("not_in_records", "not in any record"), ("decision_conflict", "with conflicting decisions")):
        if counts.get(k):
            parts.append(f"{counts[k]} {label}")
    sources = [records.room_source(r)] + [records.drawing_source(d) for d in records.drawings if room in d.rooms]
    return RoomView(
        room_tag=room, room_name=r.name, planned=planned, seen=seen, items=items, summary=", ".join(parts) + ".",
        needs_human=any(i.status in ("should_not_be_here", "not_in_records", "decision_conflict") for i in items),
        sources=sources, valid_at=valid_at, knowledge_as_of=known_at,
    )
