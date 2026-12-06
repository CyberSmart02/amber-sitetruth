"""Shared data formats.

Every tool returns these models as JSON, so Amber (or any other agent) can chain
SiteTruth's outputs into its own inputs without parsing free text.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

SourceKind = Literal[
    "recording",
    "photo",
    "purchase_order",
    "equipment_schedule",
    "drawing",
    "room_register",
]


class SourceRef(BaseModel):
    """Where a piece of evidence came from. Attached to every answer."""

    kind: SourceKind
    ref: str = Field(description="File name or record id, e.g. 'walk_03.wav' or 'PO-1042 line 2'")
    locator: str | None = Field(
        default=None, description="Position inside the source, e.g. '00:14.2-00:19.8' or 'row 3'"
    )
    quote: str | None = Field(default=None, description="Exact text from the source that supports the answer")


class Attribute(str, Enum):
    install_location = "install_location"
    model = "model"


class Decision(BaseModel):
    """A decision heard on site (valid time = when it was said)."""

    item_tag: str
    attribute: Attribute
    value: str
    valid_from: datetime
    speaker_role: str = "unknown"
    confidence: float = Field(ge=0.0, le=1.0)
    source: SourceRef


class StoredDecision(Decision):
    """A decision as kept in the bitemporal store.

    valid_from / valid_to: when the decision held on site (valid time).
    known_from / known_to: when SiteTruth's memory held this version (system time).
    """

    id: int
    valid_to: datetime | None = None
    known_from: datetime
    known_to: datetime | None = None


class Flag(BaseModel):
    """Something the agent could not match. Flagged for a person instead of guessed."""

    reason: str
    detail: dict[str, Any] = Field(default_factory=dict)
    source: SourceRef | None = None


class TranscriptSegment(BaseModel):
    index: int
    start: float
    end: float
    text: str


class IngestReport(BaseModel):
    recording: SourceRef
    started_at: datetime
    known_at: datetime
    segments: int
    decisions_stored: list[Decision]
    flagged: list[Flag]
    usage: dict[str, Any] = Field(default_factory=dict)


class Sighting(BaseModel):
    """What one photo shows, after grounding and privacy checks."""

    photo: SourceRef
    observed_at: datetime
    device_id: str
    legible: bool
    item_tag: str | None = None
    item_tag_raw: str | None = None
    model_raw: str | None = None
    room_tag: str | None = None
    room_tag_raw: str | None = None
    po_ref_raw: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    ocr_confirmed: dict[str, bool | None] = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)
    reader: str = "unknown"


class Verdict(str, Enum):
    OK = "OK"
    HOLD = "HOLD"
    UNMATCHED = "UNMATCHED"


class Finding(BaseModel):
    code: str
    severity: Literal["info", "warning", "blocking"]
    message: str
    sources: list[SourceRef] = Field(default_factory=list)


class Action(BaseModel):
    type: Literal["hold_work", "update_record", "verify_on_site", "retake_photo"]
    target: str
    summary: str
    payload: dict[str, Any] = Field(default_factory=dict)


class CheckResult(BaseModel):
    verdict: Verdict
    item_tag: str | None
    room_seen: str | None
    room_expected: str | None
    room_expected_from: Literal["decision", "equipment_schedule", "none"]
    model_seen: str | None
    model_expected: str | None
    model_expected_from: Literal["decision", "purchase_order", "equipment_schedule", "none"]
    confidence: float = Field(ge=0.0, le=1.0)
    needs_human: bool
    findings: list[Finding]
    actions: list[Action]
    sources: list[SourceRef]
    sighting: Sighting
    valid_at: datetime
    knowledge_as_of: datetime
    usage: dict[str, Any] = Field(default_factory=dict)
