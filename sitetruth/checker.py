"""The site check: does what the photo shows agree with what was decided and what the records say?

Order of authority for "where should this item go / which model":
  1. the latest decision heard on site (as known at `knowledge_as_of`)
  2. the project records (order line, equipment schedule, drawings)
When 1 and 2 disagree, the records are out of date: we say so and draft the update.
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone

from .records import ProjectRecords
from .schemas import Action, Attribute, CheckResult, Finding, Sighting, SourceRef, StoredDecision, Verdict
from .store import DecisionStore
from .text import compact

HOLD_CODES = {"WRONG_LOCATION", "MODEL_MISMATCH"}
UNMATCHED_CODES = {
    "PERSON_IN_FRAME", "UNREADABLE", "NOT_IN_RECORDS", "ROOM_UNKNOWN", "ROOM_AMBIGUOUS",
    "NOT_ON_ORDER", "DECISION_CONFLICT",
}


def threshold() -> float:
    return float(os.getenv("SITETRUTH_CONFIDENCE_THRESHOLD", "0.7"))


def site_tz() -> timezone:
    raw = os.getenv("SITETRUTH_SITE_TZ", "+05:30")
    sign = -1 if raw.startswith("-") else 1
    hh, mm = raw.lstrip("+-").split(":")
    return timezone(sign * timedelta(hours=int(hh), minutes=int(mm)))


def fmt(dt: datetime) -> str:
    return dt.astimezone(site_tz()).strftime("%d %b %Y %H:%M")


def _said(d: StoredDecision) -> str:
    where = f"{d.source.ref} at {d.source.locator}" if d.source.locator else d.source.ref
    return f"{d.speaker_role}, {fmt(d.valid_from)}, {where}"


def _po_ref_matches(raw: str, records: ProjectRecords, item: str) -> bool | None:
    lines = records.po_lines_for(item)
    if not raw or not lines:
        return None
    c = compact(raw)
    for p in lines:
        if compact(p.po_number) not in c:
            continue
        if "line" not in c or re.search(rf"line{p.line}(?!\d)", c):
            return True
    return False


def check(
    sighting: Sighting,
    records: ProjectRecords,
    store: DecisionStore,
    valid_at: datetime | None = None,
    knowledge_as_of: datetime | None = None,
    now: datetime | None = None,
) -> CheckResult:
    now = now or datetime.now(timezone.utc)
    valid_at = valid_at or sighting.observed_at
    knowledge = knowledge_as_of or now
    findings: list[Finding] = []
    actions: list[Action] = []
    sources: list[SourceRef] = [sighting.photo]
    used_decisions: list[StoredDecision] = []
    item = sighting.item_tag

    def result(room_exp=None, room_from="none", model_exp=None, model_from="none") -> CheckResult:
        codes = {f.code for f in findings}
        if codes & HOLD_CODES:
            verdict = Verdict.HOLD
        elif codes & UNMATCHED_CODES:
            verdict = Verdict.UNMATCHED
        else:
            verdict = Verdict.OK
        conf = sighting.confidence
        for d in used_decisions:
            conf = min(conf, d.confidence)
        if verdict is Verdict.UNMATCHED:
            conf = min(conf, 0.5)
        needs_human = verdict is not Verdict.OK or conf < threshold() or "MODEL_NOT_READ" in codes
        sev = {"blocking": 0, "warning": 1, "info": 2}
        findings.sort(key=lambda f: sev[f.severity])
        prio = {"hold_work": 0, "retake_photo": 1, "verify_on_site": 2, "update_record": 3}
        actions.sort(key=lambda a: prio[a.type])
        seen = []
        uniq = []
        for s in sources:
            k = (s.kind, s.ref, s.locator)
            if k not in seen:
                seen.append(k)
                uniq.append(s)
        return CheckResult(
            verdict=verdict, item_tag=item, room_seen=sighting.room_tag, room_expected=room_exp,
            room_expected_from=room_from, model_seen=sighting.model_raw, model_expected=model_exp,
            model_expected_from=model_from, confidence=round(conf, 3), needs_human=needs_human,
            findings=findings, actions=actions, sources=uniq, sighting=sighting, valid_at=valid_at,
            knowledge_as_of=knowledge,
        )

    # ---------- can we read it at all? ----------
    if "PERSON_IN_FRAME" in sighting.issues:
        findings.append(Finding(code="PERSON_IN_FRAME", severity="blocking",
                                message="A person is in frame. The photo was not stored or read.", sources=[]))
        actions.append(Action(type="retake_photo", target=sighting.photo.ref,
                              summary="Retake the photo without people in frame."))
        return result()
    if "UNREADABLE" in sighting.issues:
        findings.append(Finding(code="UNREADABLE", severity="blocking",
                                message="The equipment label cannot be read, so the item cannot be matched.",
                                sources=[sighting.photo]))
        actions.append(Action(type="retake_photo", target=sighting.photo.ref,
                              summary="Retake the photo closer to the equipment label, in focus."))
        return result()
    if item is None:
        findings.append(Finding(code="NOT_IN_RECORDS", severity="blocking",
                                message=f"The label reads '{sighting.item_tag_raw}', but no schedule row or order "
                                        f"line has this tag. Not matched to anything.",
                                sources=[sighting.photo]))
        actions.append(Action(type="verify_on_site", target=sighting.item_tag_raw or "unknown item",
                              summary=f"Find out what '{sighting.item_tag_raw}' is and who ordered it."))
        return result()

    row = records.schedule.get(item)
    po_lines = records.po_lines_for(item)

    # ---------- where should it be? ----------
    room_exp, room_from = None, "none"
    loc = store.as_of(item, Attribute.install_location, valid_at, knowledge)
    if len({d.value for d in loc}) > 1:
        findings.append(Finding(
            code="DECISION_CONFLICT", severity="blocking",
            message=f"Conflicting decisions for where {item} goes: "
                    + "; ".join(f"{d.value} ({_said(d)})" for d in loc),
            sources=[d.source for d in loc]))
        sources += [d.source for d in loc]
        actions.append(Action(type="verify_on_site", target=item,
                              summary=f"Get one decision on where {item} goes before work continues."))
    elif loc:
        d = loc[0]
        used_decisions.append(d)
        room_exp, room_from = d.value, "decision"
        sources.append(d.source)
        if row and row.room_tag != d.value:
            stale_src = [records.schedule_source(row)]
            actions.append(Action(
                type="update_record", target=f"equipment_schedule.csv row {row.row}",
                summary=f"Change {item} room from {row.room_tag} to {d.value}.",
                payload={"field": "room_tag", "from": row.room_tag, "to": d.value,
                         "because": d.source.model_dump(), "requires_approval": True}))
            for dr in records.drawings_for(item):
                if d.value not in dr.rooms:
                    stale_src.append(records.drawing_source(dr))
                    actions.append(Action(
                        type="update_record", target=f"drawing {dr.sheet} rev {dr.rev}",
                        summary=f"Remove {item} from {dr.sheet} ({', '.join(dr.rooms)}).",
                        payload={"because": d.source.model_dump(), "requires_approval": True}))
            for dr in records.drawings:
                if d.value in dr.rooms and item not in dr.equipment_tags:
                    stale_src.append(records.drawing_source(dr))
                    actions.append(Action(
                        type="update_record", target=f"drawing {dr.sheet} rev {dr.rev}",
                        summary=f"Add {item} to {dr.sheet} ({d.value}).",
                        payload={"because": d.source.model_dump(), "requires_approval": True}))
            findings.append(Finding(
                code="STALE_RECORD", severity="warning",
                message=f"Records still put {item} in {row.room_tag}, but it was decided to go to {d.value} "
                        f"({_said(d)}).",
                sources=stale_src + [d.source]))
            sources += stale_src
    elif row:
        room_exp, room_from = row.room_tag, "equipment_schedule"
        sources.append(records.schedule_source(row))
        sources += [records.drawing_source(dr) for dr in records.drawings_for(item)]

    # ---------- is it there? ----------
    if sighting.room_tag is None:
        code = "ROOM_AMBIGUOUS" if "ROOM_AMBIGUOUS" in sighting.issues else "ROOM_UNKNOWN"
        findings.append(Finding(code=code, severity="blocking",
                                message="No readable room tag in the photo, so the location cannot be checked.",
                                sources=[sighting.photo]))
        actions.append(Action(type="retake_photo", target=sighting.photo.ref,
                              summary="Retake with the room tag or room sign in frame."))
    elif room_exp and sighting.room_tag != room_exp:
        why = (f"decided on site ({_said(loc[0])})" if room_from == "decision"
               else f"per equipment schedule {row.rev}, row {row.row}")
        findings.append(Finding(
            code="WRONG_LOCATION", severity="blocking",
            message=f"{item} is in {sighting.room_tag}, but it should go to {room_exp}: {why}.",
            sources=[sighting.photo] + ([loc[0].source] if room_from == "decision" else [records.schedule_source(row)])))
        actions.append(Action(
            type="hold_work", target=item, summary=f"Hold: do not install {item} in {sighting.room_tag}.",
            payload={"room_seen": sighting.room_tag, "room_expected": room_exp,
                     "notify": sorted({d.speaker_role for d in used_decisions if d.speaker_role != "unknown"})}))
    elif room_exp is None and "DECISION_CONFLICT" not in {f.code for f in findings}:
        findings.append(Finding(code="NO_PLANNED_LOCATION", severity="warning",
                                message=f"No decision or schedule row says where {item} goes.", sources=[]))

    if sighting.room_tag:
        room = records.rooms.get(sighting.room_tag)
        if room:
            sources.append(records.room_source(room))

    # ---------- is it the right model? ----------
    model_exp, model_from = None, "none"
    mdl = store.as_of(item, Attribute.model, valid_at, knowledge)
    rec_model, rec_from, rec_src = records.expected_model(item)
    if len({compact(d.value) for d in mdl}) > 1:
        findings.append(Finding(code="DECISION_CONFLICT", severity="blocking",
                                message=f"Conflicting model decisions for {item}: "
                                        + "; ".join(f"{d.value} ({_said(d)})" for d in mdl),
                                sources=[d.source for d in mdl]))
        sources += [d.source for d in mdl]
    elif mdl:
        d = mdl[0]
        used_decisions.append(d)
        model_exp, model_from = d.value, "decision"
        sources.append(d.source)
        if rec_model and not records.same_model(rec_model, d.value):
            findings.append(Finding(
                code="STALE_RECORD", severity="warning",
                message=f"{rec_src[0].ref} still says model {rec_model}, but {d.value} was approved ({_said(d)}).",
                sources=rec_src + [d.source]))
            actions.append(Action(
                type="update_record", target=rec_src[0].ref,
                summary=f"Change {item} model from {rec_model} to {d.value}.",
                payload={"field": "model", "from": rec_model, "to": d.value,
                         "because": d.source.model_dump(), "requires_approval": True}))
            sources += rec_src
    elif rec_model:
        model_exp, model_from = rec_model, rec_from
        sources += rec_src

    if sighting.model_raw is None:
        findings.append(Finding(code="MODEL_NOT_READ", severity="warning",
                                message="The model number on the label could not be read; model not verified.",
                                sources=[sighting.photo]))
    elif model_exp and not records.same_model(sighting.model_raw, model_exp):
        findings.append(Finding(
            code="MODEL_MISMATCH", severity="blocking",
            message=f"Label says model {sighting.model_raw}, but {model_exp} is expected "
                    f"({'decided on site' if model_from == 'decision' else model_from.replace('_', ' ')}).",
            sources=[sighting.photo] + ([mdl[0].source] if model_from == "decision" else rec_src)))
        actions.append(Action(type="hold_work", target=item,
                              summary=f"Hold: {item} label shows {sighting.model_raw}, expected {model_exp}.",
                              payload={"model_seen": sighting.model_raw, "model_expected": model_exp}))

    # ---------- can we match it to an order? ----------
    if not po_lines:
        findings.append(Finding(
            code="NOT_ON_ORDER", severity="blocking",
            message=f"{item} is in the equipment schedule but on no purchase order, so this unit cannot be "
                    f"matched to an order line.",
            sources=[records.schedule_source(row)] if row else []))
        actions.append(Action(type="verify_on_site", target=item,
                              summary=f"Ask procurement where this {item} came from before installing it."))
    else:
        match = _po_ref_matches(sighting.po_ref_raw or "", records, item)
        if match is False:
            findings.append(Finding(
                code="PO_REF_MISMATCH", severity="warning",
                message=f"Label order reference '{sighting.po_ref_raw}' does not match "
                        + ", ".join(f"{p.po_number} line {p.line}" for p in po_lines) + ".",
                sources=[sighting.photo] + [records.po_source(p) for p in po_lines]))
        sources += [records.po_source(p) for p in po_lines]

    if sighting.confidence < threshold():
        findings.append(Finding(code="LOW_CONFIDENCE_READ", severity="warning",
                                message=f"Photo read confidence {sighting.confidence:.2f} is below "
                                        f"{threshold():.2f}; a person should confirm the label.",
                                sources=[sighting.photo]))

    return result(room_exp, room_from, model_exp, model_from)
