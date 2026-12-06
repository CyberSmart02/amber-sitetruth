"""MCP server: lets Amber (or any MCP client) call SiteTruth's tools directly.

Run:   sitetruth serve                  (stdio)
       sitetruth serve --http           (streamable HTTP on port 8000; SITETRUTH_HOST / SITETRUTH_PORT)

Environment: SITETRUTH_PROJECT (default data/sample_project), SITETRUTH_DB (default runs/sitetruth.db),
plus the model settings in sitetruth/llm.py and NEO4J_* for Graphiti memory.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import functools

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .pipeline import SiteTruth

INSTRUCTIONS = """SiteTruth checks the job site against the project's records and the decisions made out loud on site.
Use check_here with a site photo (equipment label + room tag in frame) before work happens at a spot.
Use ingest_recording for site walks, calls and meetings (synthetic voices only), so decisions reach memory.
Use what_was_decided to see the current decision for an item, or what was known at an earlier time.
Use where_is for where an item was last seen against where it should be, and whats_planned for what belongs in a
room (by name or from a photo of the room sign), what is there, and what is missing.
Use record_updates to see the record changes drafted from decisions; approve_record_update / reject_record_update
only after the responsible person has said so (pass their role, never a name).
Every answer carries sources (order line, schedule row, drawing, photo, or moment in a recording), a confidence,
and needs_human. When SiteTruth cannot match something it returns UNMATCHED instead of guessing."""

_agent: SiteTruth | None = None


def get_agent() -> SiteTruth:
    global _agent
    if _agent is None:
        from .memory import memory_from_env

        project = os.getenv("SITETRUTH_PROJECT", "data/sample_project")
        db = os.getenv("SITETRUTH_DB", "runs/sitetruth.db")
        _agent = SiteTruth(project, db_path=db, memory=memory_from_env(Path(project).name))
    return _agent


def _allowed_roots() -> list[Path]:
    roots = [Path.cwd().resolve(), Path(os.getenv("SITETRUTH_PROJECT", "data/sample_project")).resolve()]
    roots += [Path(p).resolve() for p in os.getenv("SITETRUTH_ALLOWED_DIRS", "").split(os.pathsep) if p]
    return roots


def _resolve(path: str) -> Path:
    p = Path(path)
    candidates = [p] if p.is_absolute() else [Path.cwd() / p, get_agent().project_dir / p]
    for c in candidates:
        c = c.resolve()
        if c.exists() and any(c.is_relative_to(r) for r in _allowed_roots()):
            return c
    raise ValueError(f"File not found or outside allowed folders: {path}")


server = MCPServer("sitetruth", instructions=INSTRUCTIONS, version="0.1.0")


def _clear_errors(fn):
    """Expected problems (missing file, bad time, no recorded model answer) reach the caller as readable errors."""

    @functools.wraps(fn)
    def wrapper(*a, **kw):
        from .llm import CacheMiss

        try:
            return fn(*a, **kw)
        except (ValueError, FileNotFoundError, CacheMiss) as exc:
            raise ToolError(str(exc)) from exc

    return wrapper


@server.tool(structured_output=True)
@_clear_errors
def check_here(
    photo_path: str,
    observed_at: str | None = None,
    device_id: str = "CAM-00",
    valid_at: str | None = None,
    knowledge_as_of: str | None = None,
) -> dict[str, Any]:
    """Check a site photo: is this the right item, in the right place, and the right model?

    photo_path: photo with the equipment label and the room tag in frame (no people).
    observed_at: ISO time the photo was taken (defaults to EXIF time, then now).
    valid_at / knowledge_as_of: optional ISO times to audit "what did we know then".
    Returns verdict OK / HOLD / UNMATCHED, findings with sources, drafted actions, confidence, needs_human.
    """
    return get_agent().check_here(_resolve(photo_path), observed_at, device_id, valid_at,
                                  knowledge_as_of).model_dump(mode="json")


@server.tool(structured_output=True)
@_clear_errors
def read_photo(photo_path: str, observed_at: str | None = None, device_id: str = "CAM-00") -> dict[str, Any]:
    """Read a site photo into a sighting (item tag, model, room) without running the check."""
    sighting, usage = get_agent().read_photo(_resolve(photo_path), observed_at, device_id)
    return {"sighting": sighting.model_dump(mode="json"), "usage": usage}


@server.tool(structured_output=True)
@_clear_errors
def ingest_recording(
    audio_path: str, started_at: str, known_at: str | None = None, device_id: str = "REC-00"
) -> dict[str, Any]:
    """Transcribe a site walk, call or meeting and store the grounded decisions it contains.

    started_at: ISO time the recording began (decisions are timed from it).
    known_at: when the recording reached the system (defaults to now).
    Ingesting the same file twice is a no-op. Ungrounded or unmatched decisions are returned as flags.
    """
    return get_agent().ingest_recording(_resolve(audio_path), started_at, known_at, device_id).model_dump(mode="json")


@server.tool(structured_output=True)
@_clear_errors
def what_was_decided(item: str, valid_at: str | None = None, knowledge_as_of: str | None = None) -> dict[str, Any]:
    """Current decisions for an equipment tag (location, model), with sources, the records' view and the timeline.

    Use valid_at and knowledge_as_of (ISO times) to ask what was decided, as known at an earlier moment.
    """
    return get_agent().what_was_decided(item, valid_at, knowledge_as_of)


@server.tool(structured_output=True)
@_clear_errors
def where_is(item: str, valid_at: str | None = None, knowledge_as_of: str | None = None) -> dict[str, Any]:
    """Where an equipment item is (its last photo: room, time, device) against where it should be.

    status: in_place, wrong_place, at_delivery_point (staged where its order was delivered), not_seen,
    room_unknown, no_plan, decision_conflict. Sources: the photo, the decision or schedule row, the order line.
    """
    return get_agent().where_is(item, valid_at, knowledge_as_of).model_dump(mode="json")


@server.tool(structured_output=True)
@_clear_errors
def whats_planned(room: str | None = None, photo_path: str | None = None, valid_at: str | None = None,
                  knowledge_as_of: str | None = None) -> dict[str, Any]:
    """What belongs in a room, what has been seen there, what is missing and what should not be there.

    room: room tag or spoken name ("level 4 plant room"), or photo_path: a photo of the room sign.
    Labels photographed in the room that match no record are listed as not_in_records.
    """
    if not room and not photo_path:
        raise ValueError("Give a room (tag or name) or a photo_path of the room sign.")
    return get_agent().whats_planned(room, _resolve(photo_path) if photo_path else None, valid_at,
                                     knowledge_as_of).model_dump(mode="json")


@server.tool(structured_output=True)
@_clear_errors
def record_updates(status: str = "pending", item: str | None = None) -> dict[str, Any]:
    """Record updates SiteTruth has drafted from decisions heard on site, for a person to approve.

    status: pending (default), approved, rejected, withdrawn, or "" for all. item: optional equipment tag.
    Each update names the record row it changes, the old and new value, and the decision (recording, span,
    quote) it comes from. Updates are drafted when a recording is ingested, before any photo is checked.
    """
    if status not in ("", "pending", "approved", "rejected", "withdrawn"):
        raise ValueError("status must be pending, approved, rejected, withdrawn, or empty for all.")
    ups = get_agent().record_updates(status or None, item)
    return {"count": len(ups), "updates": [u.model_dump(mode="json") for u in ups]}


@server.tool(structured_output=True)
@_clear_errors
def approve_record_update(update_id: int, approved_by_role: str, note: str | None = None) -> dict[str, Any]:
    """Approve a pending record update. This changes what SiteTruth treats as the project's records.

    Ask the responsible person before calling this. approved_by_role: their role (e.g. "project engineer"),
    never a name. An update whose decision has been superseded is withdrawn instead and an error is returned.
    """
    return get_agent().decide_record_update(update_id, True, approved_by_role, note).model_dump(mode="json")


@server.tool(structured_output=True)
@_clear_errors
def reject_record_update(update_id: int, rejected_by_role: str, note: str | None = None) -> dict[str, Any]:
    """Reject a pending record update (it will not be proposed again for the same decision)."""
    return get_agent().decide_record_update(update_id, False, rejected_by_role, note).model_dump(mode="json")


@server.tool(structured_output=True)
@_clear_errors
def ask_site_memory(question: str, valid_at: str | None = None, include_sightings: bool = False) -> dict[str, Any]:
    """Open question over everything heard on site (Graphiti temporal memory), e.g. "why was CH-2 moved?".

    Each fact has valid_at / invalid_at and the episodes (recordings) it came from.
    """
    agent = get_agent()
    if agent.memory is None:
        return {"available": False,
                "reason": "Graphiti memory is not configured (set NEO4J_URI and install graphiti-core)."}
    from .pipeline import parse_time

    facts = agent.memory.ask(question, parse_time(valid_at), include_sightings)
    return {"available": True, "question": question, "facts": facts}


@server.tool(structured_output=True)
@_clear_errors
def project_vocabulary() -> dict[str, Any]:
    """Equipment tags and rooms this project knows, so callers can phrase requests in the project's terms."""
    rec = get_agent().records
    return {
        "project": rec.project_name,
        "rooms": [{"tag": r.tag, "name": r.name, "aliases": list(r.aliases)} for r in rec.rooms.values()],
        "equipment": [{"tag": t, "description": row.description, "planned_room": row.room_tag}
                      for t, row in sorted(rec.schedule.items())],
    }


def main(http: bool = False) -> None:
    if not http:
        server.run("stdio")
        return
    # SITETRUTH_HOST=0.0.0.0 inside a container; the default keeps the server on this machine only
    server.run("streamable-http", host=os.getenv("SITETRUTH_HOST", "127.0.0.1"),
               port=int(os.getenv("SITETRUTH_PORT", "8000")))
