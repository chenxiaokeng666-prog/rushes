"""Deterministic screen analysis shared by screen reframing and thumbnail context.

The functions in this module operate on sampled :class:`PIL.Image.Image` frames.  OCR is optional; full-width/height
separators and edge texture provide the offline fallback.  Coordinates are pixels unless a function explicitly says
they are normalised.
"""

from __future__ import annotations

import functools
import re
import shutil
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

CHROME_TOP_MAX = 0.20
CHROME_BOTTOM_MAX = 0.14
CHROME_SIDE_MAX = 0.12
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


def ocr_boxes(img: Image.Image, available: Callable[[], bool] = tesseract_available) -> tuple[list[dict[str, Any]], str]:
    """Tesseract words as pixel boxes, or an empty heuristic result without the optional OCR stack."""
    if not available():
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


def proxy(img: Image.Image) -> tuple[np.ndarray, float]:
    w, h = img.size
    scale = min(1.0, SCAN_W / max(1, w))
    size = (max(2, round(w * scale)), max(2, round(h * scale)))
    return np.asarray(img.convert("L").resize(size, Image.Resampling.BOX), np.float32), scale


def edge_map(gray: np.ndarray) -> np.ndarray:
    gx = ndi.sobel(gray, axis=1, mode="reflect")
    gy = ndi.sobel(gray, axis=0, mode="reflect")
    return np.hypot(gx, gy)


def _band_boundary(gray: np.ndarray, top: bool) -> tuple[int, float]:
    """Likely horizontal content boundary and its score, or the image edge and zero."""
    h, _w = gray.shape
    limit = max(2, round(h * (CHROME_TOP_MAX if top else CHROME_BOTTOM_MAX)))
    if top:
        lo, hi = max(2, round(0.025 * h)), limit
        rows = range(lo, hi)
    else:
        lo, hi = h - limit, min(h - 2, round(0.985 * h))
        rows = range(lo, hi)
    if hi <= lo:
        return (0 if top else h), 0.0
    step = np.mean(np.abs(np.diff(gray, axis=0)), axis=1)
    edge = edge_map(gray)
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
    # A test pattern or page content has plenty of ordinary row edges; an actual chrome separator is much stronger.
    # OCR below can still establish a band when its visual separator is subtle.
    if best is None or best[0] < 24.0:
        return (0 if top else h), 0.0
    return best[1], best[0]


def _side_boundary(gray: np.ndarray, left: bool) -> tuple[int, float]:
    """Likely vertical taskbar/window border and score, or the image edge and zero."""
    h, w = gray.shape
    limit = max(2, round(w * CHROME_SIDE_MAX))
    if left:
        lo, hi, cols = max(2, round(0.01 * w)), limit, range(max(2, round(0.01 * w)), limit)
    else:
        lo, hi, cols = w - limit, min(w - 2, round(0.99 * w)), range(w - limit, min(w - 2, round(0.99 * w)))
    if hi <= lo:
        return (0 if left else w), 0.0
    core_y = slice(round(h * 0.20), max(round(h * 0.80), round(h * 0.20) + 1))
    step = np.mean(np.abs(np.diff(gray[core_y], axis=1)), axis=0)
    edge = edge_map(gray)
    best: tuple[float, int] | None = None
    for x in cols:
        a, b = (0, x) if left else (x, w)
        band = edge[core_y, a:b]
        if band.size == 0:
            continue
        texture = float((band > 45).mean())
        if texture < 0.012:
            continue
        line = float(step[min(x, len(step) - 1)])
        score = line * (0.25 + min(texture, 0.24) * 3.5)
        if best is None or score > best[0]:
            best = (score, x)
    # Side taskbars are uncommon; demand stronger evidence than a top browser separator.
    if best is None or best[0] < 8.0:
        return (0 if left else w), 0.0
    return best[1], best[0]


def chrome_bounds(img: Image.Image, boxes: list[dict] | None = None) -> dict[str, Any]:
    """Content rectangle and evidence for browser/window chrome and OS taskbars."""
    gray, scale = proxy(img)
    h, w = gray.shape
    (top, top_score), (bottom, bottom_score) = _band_boundary(gray, True), _band_boundary(gray, False)
    (left, left_score), (right, right_score) = _side_boundary(gray, True), _side_boundary(gray, False)
    words = boxes or []
    ocr_hits = []
    for word in words:
        x, y, bw, bh = word["box"]
        text = str(word.get("text") or "")
        edge_y = y + bh / 2
        edge_x = x + bw / 2
        hit_top = edge_y <= img.height * CHROME_TOP_MAX and bool(CHROME_WORD.search(text))
        hit_bottom = edge_y >= img.height * (1 - CHROME_BOTTOM_MAX) and bool(CLOCK.match(text.strip()))
        hit_left = edge_x <= img.width * CHROME_SIDE_MAX and bool(CLOCK.match(text.strip()))
        hit_right = edge_x >= img.width * (1 - CHROME_SIDE_MAX) and bool(CLOCK.match(text.strip()))
        if hit_top or hit_bottom or hit_left or hit_right:
            ocr_hits.append(text)
            if hit_top:
                top = max(top, round((y + bh + 4) * scale))
                top_score = max(top_score, 20.0)
            if hit_bottom:
                bottom = min(bottom, round((y - 4) * scale))
                bottom_score = max(bottom_score, 20.0)
            if hit_left:
                left = max(left, round((x + bw + 4) * scale))
                left_score = max(left_score, 20.0)
            if hit_right:
                right = min(right, round((x - 4) * scale))
                right_score = max(right_score, 20.0)
    if bottom - top < MIN_CONTENT_SHARE * h:
        top, bottom, top_score, bottom_score = 0, h, 0.0, 0.0
    if right - left < MIN_CONTENT_SHARE * w:
        left, right, left_score, right_score = 0, w, 0.0, 0.0
    rect = [round(left / scale), round(top / scale), round((right - left) / scale), round((bottom - top) / scale)]
    return {
        "content": rect,
        "top_px": rect[1],
        "bottom_px": max(0, img.height - rect[1] - rect[3]),
        "left_px": rect[0],
        "right_px": max(0, img.width - rect[0] - rect[2]),
        "scores": {
            "top": round(top_score, 3),
            "bottom": round(bottom_score, 3),
            "left": round(left_score, 3),
            "right": round(right_score, 3),
        },
        "ocr_hits": ocr_hits,
    }


def median_chrome_bounds(frames: Sequence[Image.Image], boxes: Sequence[list[dict]] | None = None) -> dict[str, Any]:
    """One stable content rectangle for a screen rush from per-frame detections (median, with majority support)."""
    if not frames:
        return {"content": [0, 0, 0, 0], "samples": 0, "detected": False, "bands": {}}
    rows = [chrome_bounds(frame, boxes[i] if boxes and i < len(boxes) else None) for i, frame in enumerate(frames)]
    fw, fh = frames[0].size
    sides = {
        "left": [r["left_px"] for r in rows],
        "top": [r["top_px"] for r in rows],
        "right": [r["right_px"] for r in rows],
        "bottom": [r["bottom_px"] for r in rows],
    }
    # A band must recur in at least half the samples. This rejects ordinary page separators and scene edges.
    cutoffs = {"left": fw * 0.008, "right": fw * 0.008, "top": fh * 0.012, "bottom": fh * 0.012}
    med: dict[str, int] = {}
    support: dict[str, int] = {}
    for name, values in sides.items():
        present = [int(v) for v in values if v >= cutoffs[name]]
        support[name] = len(present)
        med[name] = int(round(float(np.median(present)))) if 2 * len(present) >= len(frames) and present else 0
    left, top, right, bottom = med["left"], med["top"], med["right"], med["bottom"]
    if fw - left - right < MIN_CONTENT_SHARE * fw:
        left = right = 0
    if fh - top - bottom < MIN_CONTENT_SHARE * fh:
        top = bottom = 0
    return {
        "content": [left, top, fw - left - right, fh - top - bottom],
        "samples": len(frames),
        "detected": any((left, top, right, bottom)),
        "bands": {name: {"px": med[name], "support": support[name]} for name in sides},
        "ocr_hits": sorted({hit for row in rows for hit in row["ocr_hits"]}),
    }


def integral(a: np.ndarray) -> np.ndarray:
    return np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def window_sum(ii: np.ndarray, x: int, y: int, w: int, h: int) -> float:
    return float(ii[y + h, x + w] - ii[y, x + w] - ii[y + h, x] + ii[y, x])


def contains(box: Sequence[int | float], crop: Sequence[int | float]) -> bool:
    x, y, w, h = box
    cx, cy, cw, ch = crop
    return x + w / 2 >= cx and x + w / 2 <= cx + cw and y + h / 2 >= cy and y + h / 2 <= cy + ch


def chrome_present(
    img: Image.Image, boxes: list[dict] | None = None, *, reject_system_readouts: bool = True
) -> tuple[bool, list[str]]:
    """Whether a proposed crop still contains recognisable OS/browser chrome."""
    boxes = boxes if boxes is not None else ocr_boxes(img)[0]
    reasons = []
    for word in boxes:
        x, y, w, h = word["box"]
        text = str(word.get("text") or "").strip()
        if y + h / 2 < img.height * 0.20 and CHROME_WORD.search(text):
            reasons.append(f"browser text: {text}")
        if y + h / 2 > img.height * 0.86 and CLOCK.match(text):
            reasons.append(f"OS clock: {text}")
        if (x + w / 2 < img.width * 0.12 or x + w / 2 > img.width * 0.88) and CLOCK.match(text):
            reasons.append(f"OS side clock: {text}")
        if reject_system_readouts and SYSTEM_READOUT.search(text):
            reasons.append(f"system readout: {text}")
    gray, _ = proxy(img)
    edge = edge_map(gray)
    bands = (
        ("top UI strip", edge[: max(2, gray.shape[0] // 10)]),
        ("bottom UI strip", edge[-max(2, gray.shape[0] // 10) :]),
        ("left UI strip", edge[:, : max(2, gray.shape[1] // 14)]),
        ("right UI strip", edge[:, -max(2, gray.shape[1] // 14) :]),
    )
    for name, band in bands:
        axis = 1 if name.startswith(("top", "bottom")) else 0
        if band.size and float((band > 55).mean()) > 0.28 and float(np.std(band.mean(axis))) > 10:
            reasons.append(name)
    return bool(reasons), reasons


def _fit_window(content: Sequence[int], zoom: float, aspect: float, frame_size: tuple[int, int] | None = None) -> tuple[int, int]:
    _cx, _cy, cw, ch = (int(v) for v in content)
    fw = frame_size[0] if frame_size else cw
    target_w = min(cw, max(8, round(fw / max(1.0, zoom))))
    target_h = max(8, round(target_w / aspect))
    if target_h > ch:
        target_h = ch
        target_w = min(cw, max(8, round(target_h * aspect)))
    return target_w, target_h


def select_salient_region(
    frame: Image.Image,
    content: Sequence[int],
    zoom: float,
    *,
    boxes: list[dict] | None = None,
    terms: Sequence[str] = (),
    changed: np.ndarray | None = None,
    overlay_box: Sequence[float] | None = None,
    aspect: float | None = None,
) -> dict[str, Any]:
    """Choose a readable crop from edges, changed pixels, cursor-like detail and transcript-matching OCR words.

    ``overlay_box`` is normalised in the output crop. A candidate loses the salience that would land under it.
    """
    rgb = frame.convert("RGB")
    gray = np.asarray(rgb.convert("L"), np.float32)
    boxes = boxes or []
    aspect = float(aspect or frame.width / max(1, frame.height))
    cx, cy, cw, ch = (int(v) for v in content)
    tw, th = _fit_window(content, float(zoom), aspect, frame.size)
    edge = edge_map(gray)
    density = ndi.uniform_filter(np.clip(edge, 0, 160), size=(max(3, frame.height // 90), max(3, frame.width // 160)))
    sal = density + 0.25 * ndi.uniform_filter(np.abs(gray - ndi.uniform_filter(gray, 11)), size=5)
    if changed is not None and changed.shape == gray.shape:
        sal += 150.0 * ndi.gaussian_filter(np.clip(changed.astype(np.float32), 0, 1), max(2, frame.height / 180))
    local = np.abs(gray - ndi.uniform_filter(gray, size=15))
    sal += 0.18 * np.clip(local - 45, 0, 120)  # a small high-contrast island is often the pointer
    wanted = {re.sub(r"\W+", "", str(t)).casefold() for t in terms if len(str(t)) >= 3}
    wanted.discard("")
    forbidden = []
    for word in boxes:
        x, y, w, h = (int(v) for v in word["box"])
        if y < cy or y + h > cy + ch or x < cx or x + w > cx + cw:
            continue
        text = str(word.get("text") or "")
        if SYSTEM_READOUT.search(text):
            forbidden.append(word)
            sal[max(cy, y - 8) : min(cy + ch, y + h + 8), max(cx, x - 12) : min(cx + cw, x + w + 12)] -= 180
            continue
        token = re.sub(r"\W+", "", text).casefold()
        lift = 125 if token in wanted else 55
        sal[max(cy, y - 3) : min(cy + ch, y + h + 3), max(cx, x - 3) : min(cx + cw, x + w + 3)] += lift
    ii = integral(sal)
    xs = np.linspace(cx, max(cx, cx + cw - tw), GRID[0]).round().astype(int)
    ys = np.linspace(cy, max(cy, cy + ch - th), GRID[1]).round().astype(int)
    best: tuple[float, int, int] | None = None
    for y in sorted(set(ys)):
        for x in sorted(set(xs)):
            score = window_sum(ii, x, y, tw, th) / max(1, tw * th)
            inside = [w for w in boxes if w not in forbidden and contains(w["box"], [x, y, tw, th])]
            score += min(len(inside), 12) * 1.8
            score -= sum(contains(w["box"], [x, y, tw, th]) for w in forbidden) * 60.0
            matched = sum(re.sub(r"\W+", "", str(w.get("text") or "")).casefold() in wanted for w in inside)
            score += matched * 18.0
            if overlay_box:
                ox, oy, ow, oh = (float(v) for v in overlay_box)
                sx, sy, sw, sh = x + ox * tw, y + oy * th, ow * tw, oh * th
                covered = window_sum(ii, round(sx), round(sy), max(1, round(sw)), max(1, round(sh))) / max(1, sw * sh)
                score -= max(0.0, covered) * 0.65
                score -= 25.0 * sum(contains(w["box"], [sx, sy, sw, sh]) for w in inside)
            key = (score, -y, -x)
            if best is None or key > (best[0], -best[2], -best[1]):
                best = (score, x, y)
    assert best is not None
    score, x, y = best
    region = [x, y, tw, th]
    text_heights = sorted(float(w["box"][3]) for w in boxes if contains(w["box"], region) and w not in forbidden)
    line_px = text_heights[len(text_heights) // 2] if text_heights else None
    return {
        "region": region,
        "centre": [round((x + tw / 2) / frame.width, 6), round((y + th / 2) / frame.height, 6)],
        "zoom": round(frame.width / tw, 6),
        "score": round(float(score), 3),
        "ocr_words": sum(contains(w["box"], region) for w in boxes),
        "line_px": None if line_px is None else round(line_px, 3),
    }


def smooth_reframes(
    targets: Sequence[dict[str, Any]], *, min_interval_s: float = 4.0, max_zoom: float = 2.5
) -> list[dict[str, Any]]:
    """Suppress close targets, clamp scale, and retain deterministic eased pan destinations.

    A target is ``{t, zoom, centre, score}``. Within ``min_interval_s`` the stronger target wins; otherwise the last
    framing holds until the next target's eased transition.
    """
    out: list[dict[str, Any]] = []
    for raw in sorted(targets, key=lambda x: (float(x["t"]), -float(x.get("score", 0.0)))):
        row = {
            **raw,
            "t": round(float(raw["t"]), 6),
            "zoom": round(min(max_zoom, max(1.0, float(raw["zoom"]))), 6),
            "centre": [round(float(v), 6) for v in raw["centre"]],
            "ease": "ease-in-out",
        }
        if out and row["t"] - out[-1]["t"] < min_interval_s:
            if float(row.get("score", 0.0)) > float(out[-1].get("score", 0.0)):
                out[-1] = row
            continue
        out.append(row)
    return out


def estimated_text_height(img: Image.Image, boxes: list[dict] | None = None) -> tuple[float | None, str]:
    """Median rendered text height as a share of frame height, using OCR or an edge-component fallback."""
    boxes = boxes if boxes is not None else ocr_boxes(img)[0]
    heights = sorted(float(b["box"][3]) / img.height for b in boxes if 2 <= float(b["box"][3]) <= img.height * 0.12)
    if heights:
        return heights[len(heights) // 2], "ocr"
    gray, _scale = proxy(img)
    edge = edge_map(gray)
    strong = edge > max(45.0, float(np.percentile(edge, 82)))
    joined = ndi.binary_closing(strong, structure=np.ones((2, 3), bool))
    labels, n = ndi.label(joined)
    hs = []
    for sl in ndi.find_objects(labels, n):
        if sl is None:
            continue
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if 2 <= h <= gray.shape[0] * 0.055 and 1 <= w <= gray.shape[1] * 0.20 and w / h <= 12:
            hs.append(h / gray.shape[0])
    return (float(np.median(hs)), "edge") if len(hs) >= 8 else (None, "unmeasured")


def frame_gates(
    frames: Sequence[Image.Image], box_sets: Sequence[list[dict]] | None = None, minimum_text_share: float = 0.012
) -> tuple[dict[str, bool], dict[str, Any]]:
    """The two screen QA gates and their evidence for already-rendered master frames."""
    heights, methods, chrome = [], [], []
    for i, frame in enumerate(frames):
        boxes = box_sets[i] if box_sets is not None and i < len(box_sets) else ocr_boxes(frame)[0]
        h, method = estimated_text_height(frame, boxes)
        if h is not None:
            heights.append(h)
        methods.append(method)
        bad, reasons = chrome_present(frame, boxes, reject_system_readouts=False)
        if bad:
            chrome.append(reasons)
    estimate = float(np.median(heights)) if heights else None
    gates = {
        "screen_readable": estimate is not None and estimate >= minimum_text_share,
        "no_os_chrome": bool(frames) and not chrome,
    }
    info = {
        "samples": len(frames),
        "text_height_share": None if estimate is None else round(estimate, 5),
        "minimum_text_height_share": minimum_text_share,
        "methods": methods,
        "chrome_hits": chrome,
    }
    return gates, info
