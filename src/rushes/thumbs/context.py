"""Readable screen context for thumbnails: remove chrome, then find one useful UI region.

The screen is evidence, not a wallpaper.  ``salient_crop`` finds browser/OS edge bands, searches only the remaining
content for a 16:9 crop at 2--3x zoom, and favours edges, text and cursor-like highlights.  Tesseract supplies text
boxes when both its executable and the optional ``pytesseract`` package are present; otherwise the same geometry uses
an edge-density heuristic.  Nothing in this module fetches a model or reaches the network.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from scipy import ndimage as ndi

from .. import screen as _screen
from ..screen import GRID, SYSTEM_READOUT, chrome_bounds, chrome_present


def tesseract_available() -> bool:
    """Compatibility seam for thumbnail tests and optional OCR discovery."""
    return _screen.tesseract_available()


def ocr_boxes(img: Image.Image) -> tuple[list[dict[str, Any]], str]:
    """Tesseract words as pixel boxes, or an empty heuristic result when the optional OCR stack is unavailable."""
    return _screen.ocr_boxes(img, tesseract_available)


def _proxy(img: Image.Image) -> tuple[np.ndarray, float]:
    return _screen.proxy(img)


def _edge_map(gray: np.ndarray) -> np.ndarray:
    return _screen.edge_map(gray)


def _integral(a: np.ndarray) -> np.ndarray:
    return _screen.integral(a)


def _window(ii: np.ndarray, x: int, y: int, w: int, h: int) -> float:
    return _screen.window_sum(ii, x, y, w, h)


def _contains(box: list[int], crop: list[int]) -> bool:
    return _screen.contains(box, crop)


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
