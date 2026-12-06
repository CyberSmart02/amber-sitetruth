"""Extract decisions from a transcript, then ground every one of them.

The model proposes decisions; deterministic checks decide what gets stored:
  - the quote must exist in the cited transcript segments
  - the item and the value must be mentioned there
  - the value must not only appear negated ("will NOT go in the L3 plant room")
  - item and room must exist in the project records
Anything that fails is returned as a Flag for a person, never stored.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta

from .records import ProjectRecords
from .schemas import Attribute, Decision, Flag, SourceRef, TranscriptSegment
from .text import canonical_model, canonical_tag, compact, contains_key, negated_before, phrase_positions, spaced, tag_key

SYSTEM = """You extract equipment decisions from construction site conversations (site walks, calls, meetings).

Only extract decisions that are made, approved or confirmed in the conversation. Skip questions, unapproved
proposals, and anything said to NOT happen (a statement like "X will not go in room R" is not a decision to put X in R).

Supported attributes:
- install_location: where an item will be installed. value = one room tag from the room list.
- model: which model/variant is accepted for an item. value = the model number, letters and digits with a
  hyphen, e.g. "EF-45".

Rules:
- item_tag must be one of the known equipment tags. If a conversation mentions an item or room that is not in
  the lists, put it in "unresolved" instead of guessing a close match.
- quote must be copied word for word from the cited segment(s). Segments are short (about one sentence);
  a quote may span consecutive segments.
- segment_indices: the [index] numbers of every segment the quote comes from.
- speaker_role: the role of the person who says the quote, as they introduced themselves earlier in the
  transcript (e.g. "Site manager here" -> "site manager"). A speaker keeps talking until another person
  introduces themselves. If no role was stated, "unknown".
- confidence: 0 to 1, how sure you are this is a firm decision.

Return JSON only:
{"decisions": [{"item_tag": str, "attribute": "install_location"|"model", "value": str,
                "segment_indices": [int], "quote": str, "speaker_role": str, "confidence": float}],
 "unresolved": [{"mention": str, "reason": str, "segment_indices": [int]}]}"""


def _mmss(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:04.1f}"


def build_prompt(records: ProjectRecords, segments: list[TranscriptSegment]) -> str:
    items = "\n".join(
        f"- {tag}: {row.description}" for tag, row in sorted(records.schedule.items())
    )
    extra = sorted(records.known_tags() - set(records.schedule))
    if extra:
        items += "\n" + "\n".join(f"- {t}" for t in extra)
    rooms = "\n".join(
        f"- {r.tag}: {r.name} (also called: {', '.join(r.aliases) or '-'})" for r in records.rooms.values()
    )
    lines = "\n".join(f"[{s.index}] ({_mmss(s.start)}-{_mmss(s.end)}) {s.text}" for s in segments)
    return f"Known equipment tags:\n{items}\n\nRooms:\n{rooms}\n\nTranscript:\n{lines}"


def _value_mentions(records: ProjectRecords, attr: Attribute, value: str, text: str) -> tuple[bool, bool]:
    """(mentioned, only_negated) for a decision value inside some text."""
    if attr is Attribute.model:
        mentioned = contains_key(compact(text), compact(value))
        return mentioned, False
    room = records.rooms.get(value)
    if room is None:
        return False, False
    s = spaced(text)
    positions: list[int] = []
    for phrase in records.room_phrases(room):
        positions += phrase_positions(s, phrase)
    if not positions:
        # e.g. "L3PR" written without spaces
        mentioned = any(contains_key(compact(text), k) for k in records.room_keys(room))
        return mentioned, False
    return True, all(negated_before(s, p) for p in positions)


ROLES = (
    "site manager", "project manager", "project engineer", "site engineer", "structural engineer",
    "mechanical lead", "electrical lead", "procurement lead", "mep coordinator", "safety officer",
    "quality inspector", "commissioning lead", "superintendent", "foreman", "architect", "owner's rep",
)


def _edit(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _role_match(words: list[str], role: str) -> bool:
    """`words` start with `role`: first word exact, later words allowing small speech-to-text slips
    ("Procurement led" for procurement lead, "Mechanical Add" for mechanical lead)."""
    parts = role.split()
    if len(words) < len(parts) or words[0] != parts[0]:
        return False
    return all(w == p or (len(p) >= 4 and _edit(w, p) <= 2) for w, p in zip(words[1:], parts[1:]))


def introduced_role(text: str) -> str | None:
    """The role a speaker introduces at the start of a segment ("Site manager here.", "Structural engineer."),
    or None."""
    words = re.sub(r"[^a-z' ]", " ", text.lower()).split()
    if words[:2] == ["this", "is"]:
        words = words[3:] if len(words) > 2 and words[2] == "the" else words[2:]
    return next((r for r in ROLES if _role_match(words, r)), None)


def _grounded_role(claimed: str, first_cited: TranscriptSegment, segments: list[TranscriptSegment]) -> str:
    """Keep the model's speaker role only if that role introduced themselves at or before the quote.

    The transcript carries no voice identity, and speakers do not re-introduce themselves on every turn,
    so the role is the one field the model could otherwise invent. Unsupported roles become "unknown".
    """
    claimed_words = re.sub(r"[^a-z' ]", " ", (claimed or "").lower()).split()
    role = next((r for r in ROLES if claimed_words == r.split() or _role_match(claimed_words, r)), None)
    if role is None:
        return "unknown"
    seen = {introduced_role(s.text) for s in segments if s.start <= first_cited.start}
    return role if role in seen else "unknown"


def _anchor(quote: str, segments: list[TranscriptSegment], max_window: int = 4) -> list[TranscriptSegment]:
    """The shortest run of consecutive segments that contains the quote word for word, or []."""
    q = compact(quote)
    if not q:
        return []
    ordered = sorted(segments, key=lambda s: s.start)
    for n in range(1, max_window + 1):
        for i in range(len(ordered) - n + 1):
            window = ordered[i:i + n]
            if q in compact(" ".join(s.text for s in window)):
                return window
    return []


def ground_decisions(
    raw: dict,
    records: ProjectRecords,
    segments: list[TranscriptSegment],
    recording_ref: str,
    started_at: datetime,
) -> tuple[list[Decision], list[Flag]]:
    by_index = {s.index: s for s in segments}
    decisions: list[Decision] = []
    flags: list[Flag] = []

    for u in raw.get("unresolved", []) or []:
        idx = [i for i in u.get("segment_indices", []) if i in by_index]
        src = None
        if idx:
            seg = by_index[idx[0]]
            src = SourceRef(kind="recording", ref=recording_ref, locator=f"{_mmss(seg.start)}-{_mmss(seg.end)}",
                            quote=seg.text)
        flags.append(Flag(reason="UNRESOLVED_MENTION", detail={"mention": u.get("mention"), "why": u.get("reason")},
                          source=src))

    for d in raw.get("decisions", []) or []:
        detail = {k: d.get(k) for k in ("item_tag", "attribute", "value", "quote", "segment_indices")}
        try:
            attr = Attribute(d.get("attribute"))
        except ValueError:
            flags.append(Flag(reason="UNSUPPORTED_ATTRIBUTE", detail=detail))
            continue

        item = canonical_tag(d.get("item_tag"))
        if item not in records.known_tags():
            flags.append(Flag(reason="UNKNOWN_ITEM", detail=detail))
            continue

        value = d.get("value") or ""
        if attr is Attribute.install_location:
            room = records.resolve_room(value)
            if room is None:
                flags.append(Flag(reason="UNKNOWN_ROOM", detail=detail))
                continue
            value = room
        else:
            if not canonical_model(value):
                flags.append(Flag(reason="EMPTY_VALUE", detail=detail))
                continue

        quote = (d.get("quote") or "").strip()
        cited = [by_index[i] for i in d.get("segment_indices", []) or [] if i in by_index]
        cited_text = " ".join(s.text for s in cited)
        if not quote or not cited or compact(quote) not in compact(cited_text):
            # re-anchor: the quote may sit in other segments than cited, or span consecutive sentences
            cited = _anchor(quote, segments)
            cited_text = " ".join(s.text for s in cited)
            if not cited:
                flags.append(Flag(reason="UNGROUNDED_QUOTE", detail=detail))
                continue

        src = SourceRef(
            kind="recording", ref=recording_ref,
            locator=f"{_mmss(cited[0].start)}-{_mmss(cited[-1].end)}", quote=quote,
        )
        if not contains_key(compact(cited_text), tag_key(item)):
            flags.append(Flag(reason="ITEM_NOT_IN_QUOTE", detail=detail, source=src))
            continue
        mentioned, only_negated = _value_mentions(records, attr, value, quote)
        if not mentioned:
            mentioned, only_negated = _value_mentions(records, attr, value, cited_text)
        if not mentioned:
            flags.append(Flag(reason="VALUE_NOT_IN_QUOTE", detail=detail, source=src))
            continue
        if only_negated:
            flags.append(Flag(reason="NEGATED_IN_QUOTE", detail=detail, source=src))
            continue

        conf = max(0.0, min(1.0, float(d.get("confidence", 0.5) or 0.5)))
        role = _grounded_role(d.get("speaker_role") or "", cited[0], segments)
        if role == "unknown":
            conf *= 0.9
        if attr is Attribute.model:
            value = value.strip().upper()
        decisions.append(
            Decision(
                item_tag=item, attribute=attr, value=value,
                valid_from=started_at + timedelta(seconds=cited[0].start),
                speaker_role=role, confidence=round(conf, 3), source=src,
            )
        )
    return decisions, flags


def extract_decisions(model, records, segments, recording_ref, started_at):
    raw, usage = model.complete_json(SYSTEM, build_prompt(records, segments))
    if not isinstance(raw, dict):
        raw = json.loads(raw)
    decisions, flags = ground_decisions(raw, records, segments, recording_ref, started_at)
    return decisions, flags, usage
