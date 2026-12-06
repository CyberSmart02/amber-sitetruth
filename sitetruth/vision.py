"""Read a site photo into a grounded Sighting.

Readers:
  LLMLabelReader - a vision model reads the equipment label and room sign, and
                   says whether a person is in frame.
  OCRLabelReader - offline: Tesseract OCR plus simple parsing. No API key needed.

Grounding: when the vision model is used and Tesseract is installed, every field
the model reads (tag, model, room) is cross-checked against independent OCR text.
Unconfirmed fields lower the confidence; they are never silently trusted.

Privacy: EXIF metadata (including GPS) is stripped before a photo is stored, and
photos with a person in frame are refused.
"""

from __future__ import annotations

import io
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

from .records import ProjectRecords
from .schemas import Sighting, SourceRef
from .text import canonical_tag, compact, contains_key

VISION_SYSTEM = """You read text in construction site photos for an equipment check.

Report only what is printed and legible in the photo. Copy text exactly as printed, including leading zeros and
hyphens. Never correct, complete or guess characters you cannot read; use null instead.

Return JSON only:
{"people_visible": bool,           // true if any person or part of a person is in frame
 "legible": bool,                  // false if the equipment label cannot be read
 "equipment_label": {"tag": str|null, "model": str|null,
                     "po": str|null},   // the order reference exactly as printed, e.g. "PO-1042 LINE 2"
 "room_sign": str|null,            // full text of any room tag or room sign, e.g. "ROOM L3-PR LEVEL 3 PLANT ROOM"
 "all_text": [str],                // every line of text you can read
 "confidence": float}              // 0-1, how sure you are of the tag and room text"""


@dataclass
class RawRead:
    legible: bool
    tag: str | None = None
    model: str | None = None
    po: str | None = None
    room_text: str | None = None
    all_text: str = ""
    people_visible: bool | None = None
    confidence: float = 0.0
    reader: str = "unknown"
    usage: dict = field(default_factory=dict)


def tesseract_available() -> bool:
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return True


def _prep_for_ocr(img: Image.Image) -> Image.Image:
    g = ImageOps.grayscale(img)
    if g.width < 1600:
        scale = 1600 / g.width
        g = g.resize((int(g.width * scale), int(g.height * scale)))
    return g


def ocr_text(img: Image.Image) -> tuple[str, float]:
    import pytesseract

    data = pytesseract.image_to_data(_prep_for_ocr(img), output_type=pytesseract.Output.DICT)
    words, confs, lines = [], [], {}
    for i, w in enumerate(data["text"]):
        w = w.strip()
        c = float(data["conf"][i])
        if w and c >= 0:
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, []).append(w)
            words.append(w)
            confs.append(c)
    text = "\n".join(" ".join(ws) for ws in lines.values())
    mean = (sum(confs) / len(confs) / 100.0) if confs else 0.0
    return text, mean


_ROOM_RE = re.compile(r"\bROOM\b[\s:\-]*([A-Z0-9][A-Z0-9\-]{1,12})", re.I)
_MODEL_RE = re.compile(r"\bMODEL\b[\s:\-]*([A-Z0-9][A-Z0-9\-\.]{1,20})", re.I)
_PO_RE = re.compile(r"\b(PO[\s\-]?\d{3,6}(?:\s*(?:LINE|LN|/)\s*\d+)?)", re.I)
_TAG_LINE_RE = re.compile(r"^\s*([A-Z]{1,4}[\s\-]?\d{1,3})\s*$")


def parse_label_text(text: str) -> dict:
    """Pull tag, model, PO and room-sign text out of raw OCR lines."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    room_lines = [ln for ln in lines if _ROOM_RE.search(ln) or "PLANT ROOM" in ln.upper() or "ROOM" in ln.upper()]
    model = next((m.group(1) for ln in lines if (m := _MODEL_RE.search(ln))), None)
    po = next((m.group(1) for ln in lines if (m := _PO_RE.search(ln))), None)
    tag = None
    for ln in lines:
        if ln in room_lines or _MODEL_RE.search(ln) or _PO_RE.search(ln):
            continue
        m = _TAG_LINE_RE.match(ln.upper())
        if m:
            tag = m.group(1).replace(" ", "-")
            break
    return {"tag": tag, "model": model, "po": po, "room_text": " ".join(room_lines) or None}


class OCRLabelReader:
    name = "ocr-tesseract"

    def read(self, img: Image.Image, image_bytes: bytes) -> RawRead:
        text, conf = ocr_text(img)
        p = parse_label_text(text)
        legible = p["tag"] is not None
        return RawRead(
            legible=legible, tag=p["tag"], model=p["model"], po=p["po"], room_text=p["room_text"],
            all_text=text, people_visible=None, confidence=round(conf if legible else 0.0, 3),
            reader=self.name, usage={"model": "tesseract", "latency_s": 0.0},
        )


class LLMLabelReader:
    name = "vision-llm"

    def __init__(self, model, model_name: str | None = None) -> None:
        self.model = model
        self.model_name = model_name

    def read(self, img: Image.Image, image_bytes: bytes) -> RawRead:
        from .llm import vision_model

        from .llm import CacheMiss

        try:
            raw, usage = self.model.complete_json(
                VISION_SYSTEM, "Read this site photo.", images=[image_bytes], model=self.model_name or vision_model()
            )
        except CacheMiss:
            if not tesseract_available():
                raise
            return OCRLabelReader().read(img, image_bytes)  # no recorded vision answer: read with local OCR
        except Exception as exc:  # vision model unreachable or refused: the site still gets a local OCR read
            if not tesseract_available():
                raise
            fallback = OCRLabelReader().read(img, image_bytes)
            fallback.usage["vision_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            return fallback
        label = raw.get("equipment_label") or {}
        all_text = raw.get("all_text") or []
        if isinstance(all_text, list):
            all_text = "\n".join(str(x) for x in all_text)
        tag = label.get("tag")
        po = label.get("po")
        # models often shorten the order reference ("1042"); keep the full printed line if they also copied it
        full = next((m.group(1) for ln in str(all_text).splitlines() if (m := _PO_RE.search(ln))), None)
        if full and (not po or compact(str(po)) in compact(full)):
            po = full
        return RawRead(
            legible=bool(raw.get("legible")) and bool(tag),
            tag=tag, model=label.get("model"), po=po, room_text=raw.get("room_sign"),
            all_text=str(all_text), people_visible=raw.get("people_visible"),
            confidence=max(0.0, min(1.0, float(raw.get("confidence", 0.0) or 0.0))),
            reader=self.name, usage=usage,
        )


def load_photo(path: Path) -> tuple[Image.Image, bytes, datetime | None]:
    """Open a photo, read its capture time, and return a copy with all EXIF removed (GPS included)."""
    with Image.open(path) as im:
        im.load()
        taken = None
        try:
            exif = im.getexif()
            # 0x8769 = Exif IFD; 0x9003 = DateTimeOriginal; 0x0132 = DateTime. GPS (0x8825) is never read.
            raw = exif.get_ifd(0x8769).get(0x9003) or exif.get(0x0132)
            if raw:
                taken = datetime.strptime(str(raw), "%Y:%m:%d %H:%M:%S")
        except Exception:
            taken = None
        im = ImageOps.exif_transpose(im).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)  # saved without exif
    clean = buf.getvalue()
    return Image.open(io.BytesIO(clean)).convert("RGB"), clean, taken


def build_sighting(
    raw: RawRead,
    records: ProjectRecords,
    photo_ref: SourceRef,
    observed_at: datetime,
    device_id: str,
    ocr: str | None,
) -> Sighting:
    issues: list[str] = []
    confirmed: dict[str, bool | None] = {}
    conf = raw.confidence

    if raw.people_visible:
        return Sighting(photo=photo_ref, observed_at=observed_at, device_id=device_id, legible=False,
                        confidence=0.0, issues=["PERSON_IN_FRAME"], reader=raw.reader)

    if raw.people_visible is None:
        issues.append("PEOPLE_CHECK_UNAVAILABLE")

    ocr_c = compact(ocr) if ocr is not None else None
    for name, value in (("tag", raw.tag), ("model", raw.model), ("room", raw.room_text)):
        if value is None:
            continue
        if ocr_c is None:
            confirmed[name] = None
        else:
            key = compact(value)
            if name == "room":
                ok = bool(records.rooms_in_text(value) & records.rooms_in_text(ocr)) or contains_key(ocr_c, key)
            else:
                ok = contains_key(ocr_c, key)
            confirmed[name] = ok
            if not ok and name in ("tag", "room"):
                conf *= 0.8
                issues.append(f"{name.upper()}_NOT_CONFIRMED_BY_OCR")
    if ocr_c is None and raw.reader != "ocr-tesseract":
        conf *= 0.9

    item = None
    if not raw.legible or not raw.tag:
        issues.append("UNREADABLE")
    else:
        item = records.resolve_tag(raw.tag)
        if item is None:
            issues.append("NOT_IN_RECORDS")

    room = None
    if raw.room_text:
        room = records.resolve_room(raw.room_text)
        if room is None:
            found = records.rooms_in_text(raw.room_text)
            if len(found) == 1:
                room = next(iter(found))
            elif len(found) > 1:
                issues.append("ROOM_AMBIGUOUS")
    if room is None and "ROOM_AMBIGUOUS" not in issues:
        issues.append("ROOM_UNKNOWN")

    return Sighting(
        photo=photo_ref, observed_at=observed_at, device_id=device_id, legible=raw.legible,
        item_tag=item, item_tag_raw=raw.tag, model_raw=raw.model, room_tag=room, room_tag_raw=raw.room_text,
        po_ref_raw=raw.po, confidence=round(max(0.0, min(1.0, conf)), 3), ocr_confirmed=confirmed,
        issues=issues, reader=raw.reader,
    )


def canonical_or_raw(tag: str | None) -> str | None:
    return canonical_tag(tag) or tag
