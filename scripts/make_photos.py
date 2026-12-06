"""Generate synthetic site photos (labelled crates + room signs) and a printable label sheet.

These stand in for phone photos so the whole pipeline can be tested without a
site visit. For the demo, print labels/label_sheet.pdf, stick the labels on boxes,
tape the room signs to walls, and photograph them with a phone (no people in frame).

Usage:
  python scripts/make_photos.py [--project data/sample_project]
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


def font(size: int) -> ImageFont.ImageFont:
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


def room_sign(draw: ImageDraw.ImageDraw, room_tag: str, room_name: str, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=(18, 52, 110), outline=(240, 240, 240), width=6)
    draw.text((x0 + 24, y0 + 22), f"ROOM {room_tag}", font=font(54), fill=(255, 255, 255))
    draw.text((x0 + 24, y0 + 100), room_name.upper(), font=font(30), fill=(255, 255, 255))


def fitted(draw: ImageDraw.ImageDraw, text: str, size: int, max_w: int) -> ImageFont.ImageFont:
    """Largest font up to `size` whose text fits in max_w pixels (labels must never be cut off)."""
    while size > 12:
        f = font(size)
        if draw.textlength(text, font=f) <= max_w:
            return f
        size -= 2
    return font(size)


def crate_label(draw: ImageDraw.ImageDraw, tag: str, model: str | None, po: str | None,
                box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    max_w = (x1 - x0) - 52
    draw.rectangle(box, fill=(250, 250, 246), outline=(30, 30, 30), width=4)
    draw.text((x0 + 26, y0 + 18), tag, font=fitted(draw, tag, 92, max_w), fill=(10, 10, 10))
    if model:
        line = f"MODEL: {model}"
        draw.text((x0 + 26, y0 + 130), line, font=fitted(draw, line, 46, max_w), fill=(10, 10, 10))
    if po:
        draw.text((x0 + 26, y0 + 192), po, font=fitted(draw, po, 40, max_w), fill=(10, 10, 10))


def scene(spec: dict, rooms: dict[str, str], seed: int) -> Image.Image:
    rnd = random.Random(seed)
    w, h = 1280, 960
    img = Image.new("RGB", (w, h), (150, 150, 146))
    d = ImageDraw.Draw(img)
    # concrete wall + floor
    for y in range(h):
        shade = 140 + int(25 * y / h) + rnd.randint(-3, 3)
        d.line([(0, y), (w, y)], fill=(shade, shade, shade - 4))
    d.rectangle((0, 700, w, h), fill=(112, 110, 104))
    # crate
    d.rectangle((220, 360, 940, 900), fill=(156, 112, 66), outline=(90, 60, 30), width=8)
    for yy in range(400, 900, 70):
        d.line([(220, yy), (940, yy)], fill=(120, 84, 48), width=4)
    if spec.get("tag"):
        crate_label(d, spec["tag"], spec.get("model"), spec.get("po"), (290, 430, 870, 690))
    if spec.get("room"):
        room_sign(d, spec["room"], rooms.get(spec["room"], spec["room"]), (840, 50, 1250, 230))
    img = img.rotate(rnd.uniform(-3, 3), resample=Image.BICUBIC, expand=False, fillcolor=(120, 120, 120))
    # sensor noise
    noise = Image.effect_noise((w, h), 18).convert("RGB")
    img = Image.blend(img, noise, 0.06)
    if spec.get("blur"):
        img = img.filter(ImageFilter.GaussianBlur(spec["blur"]))
    return img


def label_sheet(out_pdf: Path, labels: list[dict], rooms: dict[str, str]) -> None:
    pages = []
    for spec in labels:
        page = Image.new("RGB", (1240, 1754), "white")  # A4 at 150 dpi
        d = ImageDraw.Draw(page)
        crate_label(d, spec["tag"], spec.get("model"), spec.get("po"), (60, 80, 1180, 420))
        pages.append(page)
    for room_tag, name in rooms.items():
        page = Image.new("RGB", (1240, 1754), "white")
        room_sign(ImageDraw.Draw(page), room_tag, name, (60, 80, 1180, 360))
        pages.append(page)
    pages[0].save(out_pdf, save_all=True, append_images=pages[1:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="data/sample_project")
    args = ap.parse_args()
    root = Path(args.project)
    photo_dir = root / "photos"
    manifest = yaml.safe_load((photo_dir / "manifest.yaml").read_text(encoding="utf-8"))
    import csv

    with (root / "rooms.csv").open(encoding="utf-8") as f:
        rooms = {r["room_tag"]: r["name"] for r in csv.DictReader(f)}
    for i, p in enumerate(manifest["photos"]):
        if not p.get("synthetic", False):
            continue
        img = scene(p["scene"], rooms, seed=i)
        out = photo_dir / p["file"]
        img.save(out, "JPEG", quality=85)
        print("wrote", out)
    labels_dir = root / "labels"
    labels_dir.mkdir(exist_ok=True)
    seen, labels = set(), []
    for p in manifest["photos"]:
        s = p.get("scene", {})
        key = (s.get("tag"), s.get("model"), s.get("po"))
        if s.get("tag") and key not in seen and not s.get("blur"):
            seen.add(key)
            labels.append(s)
    label_sheet(labels_dir / "label_sheet.pdf", labels, rooms)
    print("wrote", labels_dir / "label_sheet.pdf")


if __name__ == "__main__":
    main()
