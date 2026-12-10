"""Readable screen context for thumbnails: remove chrome, then find one useful UI region.

The screen is evidence, not a wallpaper.  ``salient_crop`` finds browser/OS edge bands, searches only the remaining
content for a 16:9 crop at 2--3x zoom, and favours edges, text and cursor-like highlights.  Tesseract supplies text
boxes when both its executable and the optional ``pytesseract`` package are present; otherwise the same geometry uses
an edge-density heuristic.  Nothing in this module fetches a model or reaches the network.
"""

from __future__ import annotations

import functools
import re
import shutil
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from scipy import ndimage as ndi

CHROME_TOP_MAX = 0.20
CHROME_BOTTOM_MAX = 0.14
MIN_CONTENT_SHARE = 0.55
SCAN_W = 640
GRID = (17, 11)
CHROME_WORD = re.compile(
    r"(?:https?://|www\.|localhost|new\s+tab|address|bookmarks?|extensions?|file|edit|view|history|window|help|downloads?)",
    re.I,
)
CLOCK = re.compile(r"^(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*[ap]m)?$", re.I)
SYSTEM_READOUT = re.compile(
    r"(?:\b(?:cpu|gpu|ram|memory|mem|disk|swap|uptime|load)\b|\b\d+(?:\.\d+)?\s*(?:gb|mb|mhz|ghz)\b)", re.I
)


@functools.cache
def tesseract_available() -> bool:
    if not shutil.which("tesseract"):
        return False
    try:
        import pytesseract  # noqa: F401, PLC0415
    except ImportError:
        return False
    return True


def ocr_boxes(img: Image.Image) -> tuple[list[dict[str, Any]], str]:
    """Tesseract words as pixel boxes, or an empty heuristic result when the optional OCR stack is unavailable."""
    if not tesseract_available():
        return [], "heuristic"
    try:
        import pytesseract  # noqa: PLC0415

        d = pytesseract.image_to_data(img.convert("RGB"), output_type=pytesseract.Output.DICT, config="--psm 11")
    except Exception:  # noqa: BLE001 - a missing language pack/broken binary degrades to geometry
        return [], "heuristic"
    out = []
    for i, raw in enumerate(d.get("text") or []):
        text = " ".join(str(raw).split())
        try:
            conf = float(d["conf"][i])
        except (KeyError, IndexError, TypeError, ValueError):
            conf = -1.0
        if not text or conf < 20:
            continue
        out.append(
            {
                "text": text,
                "box": [int(d["left"][i]), int(d["top"][i]), int(d["width"][i]), int(d["height"][i])],
                "confidence": round(conf, 1),
            }
        )
    return out, "tesseract"


def _proxy(img: Image.Image) -> tuple[np.ndarray, float]:
    w, h = img.size
    scale = min(1.0, SCAN_W / max(1, w))
    size = (max(2, round(w * scale)), max(2, round(h * scale)))
    return np.asarray(img.convert("L").resize(size, Image.Resampling.BOX), np.float32), scale


def _edge_map(gray: np.ndarray) -> np.ndarray:
    gx = ndi.sobel(gray, axis=1, mode="reflect")
    gy = ndi.sobel(gray, axis=0, mode="reflect")
    return np.hypot(gx, gy)


def _band_boundary(gray: np.ndarray, top: bool) -> int:
    """Likely content boundary from a full-width horizontal separator plus UI texture, or the image edge."""
    h, w = gray.shape
    limit = max(2, round(h * (CHROME_TOP_MAX if top else CHROME_BOTTOM_MAX)))
    if top:
        lo, hi = max(2, round(0.025 * h)), limit
        rows = range(lo, hi)
    else:
        lo, hi = h - limit, min(h - 2, round(0.985 * h))
        rows = range(lo, hi)
    if hi <= lo:
        return 0 if top else h
    step = np.mean(np.abs(np.diff(gray, axis=0)), axis=1)
    edge = _edge_map(gray)
    best: tuple[float, int] | None = None
    for y in rows:
        a, b = (0, y) if top else (y, h)
        band = edge[a:b]
        if band.size == 0:
            continue
        texture = float((band > 45).mean())
        line = float(step[min(y, len(step) - 1)])
        score = line * (0.35 + min(texture, 0.20) * 4.0)
        if best is None or score > best[0]:
            best = (score, y)
    # A weak separator is ordinary content; do not manufacture a chrome band.
    if best is None or best[0] < 5.5:
        return 0 if top else h
    return best[1]


def chrome_bounds(img: Image.Image, boxes: list[dict] | None = None) -> dict[str, Any]:
    """Content rectangle and evidence for stripped top/browser and bottom/OS chrome."""
    gray, scale = _proxy(img)
    h, w = gray.shape
    top, bottom = _band_boundary(gray, True), _band_boundary(gray, False)
    words = boxes or []
    ocr_hits = []
    for word in words:
        x, y, bw, bh = word["box"]
        text = str(word.get("text") or "")
        edge = y + bh / 2
        hit_top = edge <= img.height * CHROME_TOP_MAX and bool(CHROME_WORD.search(text))
        hit_bottom = edge >= img.height * (1 - CHROME_BOTTOM_MAX) and bool(CLOCK.match(text.strip()))
        if hit_top or hit_bottom:
            ocr_hits.append(text)
            if hit_top:
                top = max(top, round((y + bh + 4) * scale))
            if hit_bottom:
                bottom = min(bottom, round((y - 4) * scale))
    if bottom - top < MIN_CONTENT_SHARE * h:
        top, bottom = 0, h
    rect = [0, round(top / scale), img.width, round((bottom - top) / scale)]
    return {
        "content": rect,
        "top_px": rect[1],
        "bottom_px": max(0, img.height - rect[1] - rect[3]),
        "ocr_hits": ocr_hits,
    }


def _integral(a: np.ndarray) -> np.ndarray:
    return np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def _window(ii: np.ndarray, x: int, y: int, w: int, h: int) -> float:
    return float(ii[y + h, x + w] - ii[y, x + w] - ii[y + h, x] + ii[y, x])


def _contains(box: list[int], crop: list[int]) -> bool:
    x, y, w, h = box
    cx, cy, cw, ch = crop
    return x + w / 2 >= cx and x + w / 2 <= cx + cw and y + h / 2 >= cy and y + h / 2 <= cy + ch


def chrome_present(img: Image.Image, boxes: list[dict] | None = None) -> tuple[bool, list[str]]:
    """Whether a proposed crop still contains recognisable OS/browser chrome."""
    boxes = boxes if boxes is not None else ocr_boxes(img)[0]
    reasons = []
    for word in boxes:
        _x, y, _w, h = word["box"]
        text = str(word.get("text") or "").strip()
        if y + h / 2 < img.height * 0.20 and CHROME_WORD.search(text):
            reasons.append(f"browser text: {text}")
        if y + h / 2 > img.height * 0.86 and CLOCK.match(text):
            reasons.append(f"OS clock: {text}")
        if SYSTEM_READOUT.search(text):
            reasons.append(f"system readout: {text}")
    gray, _ = _proxy(img)
    edge = _edge_map(gray)
    for name, band in (
        ("top UI strip", edge[: max(2, gray.shape[0] // 10)]),
        ("bottom UI strip", edge[-max(2, gray.shape[0] // 10) :]),
    ):
        if band.size and float((band > 55).mean()) > 0.28 and float(np.std(band.mean(1))) > 10:
            reasons.append(name)
    return bool(reasons), reasons


def grade_screen(img: Image.Image, variant: int = 0) -> tuple[Image.Image, dict[str, Any]]:
    """A restrained deterministic lift/stretch that makes a cropped UI read at feed size without changing its content."""
    a = np.asarray(img.convert("RGB"), np.float32)
    before = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    lo, hi = (float(v) for v in np.percentile(before, (10, 90)))
    variant = max(0, min(2, int(variant)))
    contrast = float(np.clip((78.0 + 10.0 * variant) / max(hi - lo, 1.0), 1.0, 1.28 + 0.16 * variant))
    mid = float(np.median(before))
    lifted = np.clip((a - mid) * contrast + mid, 0, 255)
    mean = float((lifted @ np.array([0.2126, 0.7152, 0.0722], np.float32)).mean())
    gain = float(np.clip((112.0 + 4.0 * variant) / max(mean, 1.0), 1.0, 1.22 + 0.06 * variant))
    lifted = np.clip(lifted * gain, 0, 255)
    after = lifted @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    alo, ahi = (float(v) for v in np.percentile(after, (10, 90)))
    info = {
        "mean_before": round(float(before.mean()), 2),
        "mean_after": round(float(after.mean()), 2),
        "range_before": round(hi - lo, 2),
        "range_after": round(ahi - alo, 2),
        "contrast_gain": round(contrast, 3),
        "brightness_gain": round(gain, 3),
        "variant": variant,
        "bright": bool(float(after.mean()) >= 92.0),
        "high_contrast": bool(ahi - alo >= 58.0),
    }
    return Image.fromarray(np.rint(lifted).astype(np.uint8), "RGB"), info


def salient_crop(
    img: Image.Image,
    zoom: float = 2.4,
    aspect: float = 16 / 9,
    *,
    grade_variant: int = 0,
    focus_max_x: float | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Crop the most readable non-chrome UI region and return the crop plus deterministic evidence."""
    zoom = float(np.clip(zoom, 2.0, 3.0))
    boxes, ocr_engine = ocr_boxes(img)
    chrome = chrome_bounds(img, boxes)
    cx, cy, cw, ch = chrome["content"]
    target_w = min(cw, max(8, round(img.width / zoom)))
    target_h = max(8, round(target_w / aspect))
    if target_h > ch:
        target_h = ch
        target_w = min(cw, max(8, round(target_h * aspect)))
    gray = np.asarray(img.convert("L"), np.float32)
    edge = _edge_map(gray)
    # UI density: stable local edge energy; useful OCR and tiny high-contrast cursor-like islands get extra weight.
    density = ndi.uniform_filter(np.clip(edge, 0, 160), size=(max(3, img.height // 90), max(3, img.width // 160)))
    sal = density + 0.25 * ndi.uniform_filter(np.abs(gray - ndi.uniform_filter(gray, 11)), size=5)
    forbidden = []
    for word in boxes:
        x, y, w, h = word["box"]
        if y >= cy and y + h <= cy + ch:
            if SYSTEM_READOUT.search(str(word.get("text") or "")):
                forbidden.append(word)
                sal[max(cy, y - 8) : min(cy + ch, y + h + 8), max(cx, x - 12) : min(cx + cw, x + w + 12)] -= 180
            else:
                sal[max(cy, y - 3) : min(cy + ch, y + h + 3), max(cx, x - 3) : min(cx + cw, x + w + 3)] += 55
    # A small bright/dark island often is the pointer; it is useful but cannot outweigh readable UI.
    local = np.abs(gray - ndi.uniform_filter(gray, size=15))
    sal += 0.18 * np.clip(local - 45, 0, 120)
    ii = _integral(sal)
    xs = np.linspace(cx, max(cx, cx + cw - target_w), GRID[0]).round().astype(int)
    ys = np.linspace(cy, max(cy, cy + ch - target_h), GRID[1]).round().astype(int)
    best: tuple[float, int, int] | None = None
    for y in sorted(set(ys)):
        for x in sorted(set(xs)):
            score = _window(ii, x, y, target_w, target_h) / max(1, target_w * target_h)
            inside = sum(_contains(w["box"], [x, y, target_w, target_h]) for w in boxes if w not in forbidden)
            blocked = sum(_contains(w["box"], [x, y, target_w, target_h]) for w in forbidden)
            score += min(inside, 12) * 1.8
            score -= blocked * 60.0
            if best is None or score > best[0]:
                best = (score, x, y)
    assert best is not None
    _, x, y = best
    region = [x, y, target_w, target_h]
    crop = img.crop((x, y, x + target_w, y + target_h)).convert("RGB")
    crop_boxes = []
    for word in boxes:
        if _contains(word["box"], region):
            bx, by, bw, bh = word["box"]
            crop_boxes.append({**word, "box": [bx - x, by - y, bw, bh]})
    bad, reasons = chrome_present(crop, crop_boxes)
    focus_boxes = [b for b in crop_boxes if focus_max_x is None or (b["box"][0] + b["box"][2] / 2) / target_w <= focus_max_x]
    if focus_boxes:
        focus_word = max(focus_boxes, key=lambda b: (b["box"][2] * b["box"][3], b["confidence"]))
        bx, by, bw, bh = focus_word["box"]
        focus = [round((bx + bw / 2) / target_w, 4), round((by + bh / 2) / target_h, 4)]
    else:
        sub = sal[y : y + target_h, x : x + target_w].copy()
        if focus_max_x is not None:
            sub[:, max(1, round(focus_max_x * target_w)) :] = sub.min()
        fy, fx = np.unravel_index(int(np.argmax(ndi.gaussian_filter(sub, max(2, target_h / 36)))), sub.shape)
        focus = [round(fx / target_w, 4), round(fy / target_h, 4)]
    crop, grade = grade_screen(crop, grade_variant)
    info = {
        "zoom": round(img.width / target_w, 3),
        "region": region,
        "focus": focus,
        "score": round(best[0], 3),
        "ocr_engine": ocr_engine,
        "ocr_words": len(crop_boxes),
        "chrome": chrome,
        "chrome_present": bad,
        "chrome_reasons": reasons,
        "system_readouts": [w["text"] for w in crop_boxes if SYSTEM_READOUT.search(str(w.get("text") or ""))],
        "grade": grade,
    }
    return crop, info


def screen_backdrop(img: Image.Image, *, stat: bool = False) -> tuple[Image.Image, dict[str, Any]]:
    """Keep a zoomed UI crop recognizable behind the presenter while making headline contrast predictable."""
    radius = max(1.2, img.width / (150 if stat else 190))
    dim = 0.48 if stat else 0.56
    softened = img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=radius))
    softened = ImageEnhance.Brightness(softened).enhance(dim)
    return softened, {"blur_px": round(radius, 2), "brightness": dim, "kind": "stat" if stat else "screen-grid"}
