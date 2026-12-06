from datetime import datetime, timezone
from pathlib import Path

import pytest
from PIL import Image

from sitetruth.schemas import SourceRef
from sitetruth.vision import OCRLabelReader, RawRead, build_sighting, load_photo, parse_label_text, tesseract_available

from .conftest import SAMPLE

PHOTOS = SAMPLE / "photos"
NOW = datetime(2026, 12, 4, 9, tzinfo=timezone.utc)
REF = SourceRef(kind="photo", ref="x.jpg")


def sight(records, raw, ocr=None):
    return build_sighting(raw, records, REF, NOW, "CAM-01", ocr)


def test_parse_label_text():
    p = parse_label_text("ROOM L3-PR\nLEVEL 3 PLANT ROOM\nCH-02\nMODEL: CHL500W\nPO-1042 LINE 2")
    assert p == {"tag": "CH-02", "model": "CHL500W", "po": "PO-1042 LINE 2",
                 "room_text": "ROOM L3-PR LEVEL 3 PLANT ROOM"}


def test_person_in_frame_is_refused(records):
    s = sight(records, RawRead(legible=True, tag="CH-2", room_text="ROOM L3-PR", people_visible=True, confidence=0.9))
    assert s.issues == ["PERSON_IN_FRAME"] and s.item_tag is None and s.room_tag is None


def test_grounded_read(records):
    raw = RawRead(legible=True, tag="CH-02", model="CHL500W", room_text="ROOM L4-PR", people_visible=False,
                  confidence=0.95, reader="vision-llm")
    s = sight(records, raw, ocr="ROOM L4-PR\nCH-02\nMODEL: CHL500W")
    assert s.item_tag == "CH-2" and s.room_tag == "L4-PR"
    assert s.ocr_confirmed == {"tag": True, "model": True, "room": True}
    assert s.confidence == 0.95 and s.issues == []


def test_model_claim_not_backed_by_ocr_lowers_confidence(records):
    raw = RawRead(legible=True, tag="CH-2", room_text="ROOM L4-PR", people_visible=False, confidence=0.9,
                  reader="vision-llm")
    s = sight(records, raw, ocr="ROOM L3-PR\nCH-2")
    assert s.ocr_confirmed["room"] is False
    assert "ROOM_NOT_CONFIRMED_BY_OCR" in s.issues and s.confidence == pytest.approx(0.72)


def test_unknown_tag_and_missing_room(records):
    s = sight(records, RawRead(legible=True, tag="CT-9", people_visible=False, confidence=0.9))
    assert s.item_tag is None and "NOT_IN_RECORDS" in s.issues and "ROOM_UNKNOWN" in s.issues


def test_unreadable(records):
    s = sight(records, RawRead(legible=False, people_visible=False, confidence=0.1))
    assert "UNREADABLE" in s.issues


def test_exif_and_gps_are_stripped(tmp_path):
    img = Image.new("RGB", (64, 64), "white")
    exif = img.getexif()
    exif[0x0132] = "2026:12:04 09:10:00"
    gps = exif.get_ifd(0x8825)
    gps[2] = (17.0, 35.0, 0.0)  # latitude
    p = tmp_path / "with_exif.jpg"
    img.save(p, "JPEG", exif=exif)
    _, clean, taken = load_photo(p)
    assert taken == datetime(2026, 12, 4, 9, 10)
    out = Image.open(__import__("io").BytesIO(clean))
    assert len(out.getexif()) == 0


@pytest.mark.skipif(not tesseract_available(), reason="tesseract not installed")
@pytest.mark.parametrize(
    "photo,tag,room",
    [("ch2_l3.jpg", "CH-2", "L3-PR"), ("ch02_l4.jpg", "CH-2", "L4-PR"), ("ef4_l4_ef45.jpg", "EF-4", "L4-PR")],
)
def test_ocr_reader_on_sample_photos(records, photo, tag, room):
    img, clean, _ = load_photo(PHOTOS / photo)
    raw = OCRLabelReader().read(img, clean)
    s = sight(records, raw)
    assert (s.item_tag, s.room_tag) == (tag, room)


@pytest.mark.skipif(not tesseract_available(), reason="tesseract not installed")
def test_ocr_reader_blurry_is_unreadable(records):
    img, clean, _ = load_photo(PHOTOS / "ch1_blurry.jpg")
    s = sight(records, OCRLabelReader().read(img, clean))
    assert "UNREADABLE" in s.issues


def test_vision_reader_keeps_the_full_printed_order_reference():
    from sitetruth.vision import LLMLabelReader

    class Shortens:
        def complete_json(self, system, user, images=None, model=None):
            return {"people_visible": False, "legible": True,
                    "equipment_label": {"tag": "CH-2", "model": "CHL-500W", "po": "1042"},
                    "room_sign": "ROOM L3-PR", "all_text": ["CH-2", "PO-1042 LINE 2"], "confidence": 1.0}, {}

    raw = LLMLabelReader(Shortens(), "m").read(Image.new("RGB", (8, 8)), b"")
    assert raw.po == "PO-1042 LINE 2" and raw.tag == "CH-2"


@pytest.mark.skipif(not tesseract_available(), reason="tesseract not installed")
def test_vision_reader_falls_back_to_ocr_when_the_model_is_unreachable():
    from sitetruth.vision import LLMLabelReader

    class Down:
        def complete_json(self, *a, **k):
            raise ConnectionError("gateway down")

    img, data, _ = load_photo(SAMPLE / "photos" / "ch2_l3.jpg")
    raw = LLMLabelReader(Down(), "m").read(img, data)
    assert raw.reader == "ocr-tesseract" and raw.tag == "CH-2" and "gateway down" in raw.usage["vision_error"]
