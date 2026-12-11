"""Thumbnail geometry shared by every ``thumbnails`` render engine (ADR 0010).

A template's ``params.json`` holds a ``layout`` block (all shares of the canvas):

- ``face``: ``{cx, cy, h}``: where the face's centre goes and the face height to aim for. The frame is scaled to
  cover the canvas and zoomed towards ``h``, but never past 1:1 source pixels (a thumbnail never enlarges the filmed
  picture, and so never the face);
- ``text``: ``{x, y, w, h, max_size, lines, align, valign}``: the headline's box; the text is fitted (balanced lines,
  the largest size that fits, at most ``max_size`` of the height);
- ``panel``: ``{side, from, to}``: a scrim of ``colors.surface`` behind the text, opaque from the ``side`` edge
  (left, right, top, bottom) up to ``from`` and fading out at ``to``, or absent;
- ``callout`` (optional): ``{x, y, w, zoom}``: a 16:9 card showing the busiest region of the frame clear of the
  face, magnified ``zoom`` times through `cutout.upscale` (which refuses any region with a face: then 1:1);
- ``depth``: ``behind`` (the subject cut-out is layered over the text) or ``flat``; ``tuck`` (share of the text size
  the last line may sit below the top of the head).

`build` turns a template, a real frame, its cut-out and face box into a **scene**: the canvas files (``bg.png`` the
frame as placed, ``subject.png`` the cut-out as placed, ``callout.png``) and the words with their positions. The scene
is what the engines draw (HTML through HyperFrames, or Pillow), so both place every word at the same spot.

Occlusion (text behind the subject): no letter and no word-height more than ``MAX_HIDDEN`` hidden, and the first
letter of every word is never touched. Text-behind layouts move the text up until that holds; otherwise text goes
beside the subject in a flat layout.

Mask pass: every engine also draws the headline alone with each letter in a code colour (``rgb(255, 16 x (word + 1),
8 x (letter + 1))``, coverage in alpha). `decode_words` reads it back into word boxes, glyph masks and letters: the
scorecard measures contrast behind exactly those glyphs, and the occlusion check uses the same masks.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..contract import RushesError

MAX_HIDDEN = 0.25
STROKE_EM = 0.05  # dark outline around the glyphs, as a share of the font size (outside the glyph)
STROKE = "#0b0d10"
SURFACE = "#0b0d10e0"
TEXT = "#ffffff"
MAX_WORDS_CODED = 15  # word codes 16..240 in G
MAX_LETTERS_CODED = 31  # letter codes 8..248 in B
MIN_SIZE = 18
MAX_ENLARGE = 1.5  # the whole frame may be resampled (Lanczos, no model) up to this factor; never past it with a face
TUCK_MIN_HIDDEN = 0.05  # a tucked letter must really go behind the head (else it is not text-behind)
TUCK_MIN_SIZE = 0.08  # the tuck search shrinks the headline down to this share of the height (or half its fit)
TUCK_ZOOMS = (1.0, 1.12, 1.25, 1.4, 1.6)  # extra zoom towards the face the tuck may try (capped by MAX_ENLARGE, face_max)
FACE_PAD = 0.15  # text keeps this share of the face box clear on every side
PANEL_FADE = 0.14  # a moved scrim fades out over this share of the canvas past its text band
TEXT_MARGIN = 0.04  # canvas margin of a band chosen to keep text off the face
CALLOUT_MIN_DETAIL = 5.0  # mean luma step per pixel a callout region needs (blurred backgrounds sit around 1-3)


# ------------------------------------------------------------------------------------------------- colours, fonts
def hex_rgba(s: str) -> tuple[int, int, int, int]:
    h = str(s).lstrip("#")
    a = int(h[6:8], 16) if len(h) >= 8 else 255
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, max(1, int(size)))


def line_height(font: ImageFont.FreeTypeFont) -> int:
    asc, desc = font.getmetrics()
    return asc + desc


# ------------------------------------------------------------------------------------------------- text fitting
def split_lines(words: list[str], k: int) -> list[list[str]]:
    """``words`` in ``k`` lines, as even in length as possible (no orphan word when it can be avoided)."""
    if k <= 1 or len(words) <= 1:
        return [words]
    k = min(k, len(words))
    best: tuple[int, list[list[str]]] | None = None

    def rec(i: int, left: int, acc: list[list[str]]) -> None:
        nonlocal best
        if left == 1:
            lines = [*acc, words[i:]]
            cost = max(len(" ".join(x)) for x in lines)
            if best is None or cost < best[0]:
                best = (cost, lines)
            return
        for j in range(i + 1, len(words) - left + 2):
            rec(j, left - 1, [*acc, words[i:j]])

    rec(0, k, [])
    assert best is not None
    return best[1]


def fit_text(
    text: str, font_path: str, box_w: float, box_h: float, max_size: float, max_lines: int
) -> tuple[list[list[str]], int]:
    """(lines, size): the largest font size at which ``text`` fits ``box_w`` x ``box_h`` in at most ``max_lines``."""
    words = text.split()
    best: tuple[int, list[list[str]]] = (MIN_SIZE, [words])
    for k in range(1, max(1, max_lines) + 1):
        lines = split_lines(words, k)
        lo, hi = MIN_SIZE, int(max_size)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            f = load_font(font_path, mid)
            w = max(f.getlength(" ".join(ln)) for ln in lines)
            if w <= box_w and line_height(f) * len(lines) <= box_h:
                lo = mid
            else:
                hi = mid - 1
        if lo > best[0] or (lo == best[0] and len(lines) < len(best[1])):
            best = (lo, lines)
        if len(lines) == len(words):
            break
    return best[1], best[0]


def place_text(
    lines: list[list[str]], size: int, font_path: str, box: dict, W: int, H: int, y: float | None = None
) -> list[dict]:
    """Scene lines: each word with its left x and the line's top y (px), the last word flagged as the accent."""
    f = load_font(font_path, size)
    lh = line_height(f)
    bx, by, bw, bh = box["x"] * W, box["y"] * H, box["w"] * W, box["h"] * H
    total = lh * len(lines)
    if y is None:
        valign = box.get("valign", "top")
        y = by if valign == "top" else (by + bh - total if valign == "bottom" else by + (bh - total) / 2)
    out = []
    space = f.getlength(" ")
    n_words = sum(len(ln) for ln in lines)
    k = 0
    for i, ln in enumerate(lines):
        lw = f.getlength(" ".join(ln))
        align = box.get("align", "left")
        x = bx if align == "left" else (bx + (bw - lw) / 2 if align == "center" else bx + bw - lw)
        words = []
        for w in ln:
            k += 1
            words.append({"text": w, "x": round(x, 2), "accent": k == n_words and n_words > 1})
            x += f.getlength(w) + space
        out.append({"y": round(y + i * lh, 2), "size": size, "words": words})
    return out


# ------------------------------------------------------------------------------------------------- drawing (Pillow)
def letter_offsets(word: str, font: ImageFont.FreeTypeFont) -> list[float]:
    return [font.getlength(word[:i]) for i in range(len(word))]


def letter_masks(lines: list[dict], font_path: str) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Every letter of the headline as ``(word index, letter index, x0, y0, coverage)``: coverage is a uint8 crop of
    the letter alone, drawn where the scene puts it (Pillow, anchor left-ascender, the same positions as the render)."""
    out = []
    wi = 0
    for line in lines:
        f = load_font(font_path, line["size"])
        for word in line["words"]:
            for li, (ch, dx) in enumerate(zip(word["text"], letter_offsets(word["text"], f))):
                x, y = word["x"] + dx, line["y"]
                b = f.getbbox(ch, anchor="la")
                x0, y0 = int(np.floor(x + b[0])) - 1, int(np.floor(y + b[1])) - 1
                w, h = int(np.ceil(x + b[2])) + 2 - x0, int(np.ceil(y + b[3])) + 2 - y0
                if w <= 0 or h <= 0 or ch.isspace():
                    continue
                cov = Image.new("L", (w, h), 0)
                ImageDraw.Draw(cov).text((x - x0, y - y0), ch, font=f, fill=255, anchor="la")
                out.append((wi, li, x0, y0, np.asarray(cov)))
            wi += 1
    return out


def draw_mask(scene: dict, font_path: str) -> Image.Image:
    """The mask pass with Pillow: each letter in its code colour, coverage in alpha, transparent elsewhere."""
    W, H = scene["width"], scene["height"]
    out = np.zeros((H, W, 4), np.uint8)
    for wi, li, x0, y0, cov in letter_masks(scene["lines"], font_path):
        cx0, cy0 = max(0, -x0), max(0, -y0)
        X0, Y0 = max(0, x0), max(0, y0)
        X1, Y1 = min(W, x0 + cov.shape[1]), min(H, y0 + cov.shape[0])
        if X1 <= X0 or Y1 <= Y0:
            continue
        c = cov[cy0 : cy0 + Y1 - Y0, cx0 : cx0 + X1 - X0]
        region = out[Y0:Y1, X0:X1]
        take = c > region[..., 3]
        region[take] = (255, code_g(wi), code_b(li), 0)
        region[..., 3] = np.where(take, c, region[..., 3])
    return Image.fromarray(out, "RGBA")


def draw_text(img: Image.Image, scene: dict, font_path: str) -> None:
    d = ImageDraw.Draw(img)
    cols = scene["colors"]
    for line in scene["lines"]:
        f = load_font(font_path, line["size"])
        sw = max(1, round(float(scene.get("stroke", STROKE_EM)) * line["size"]))
        for word in line["words"]:
            fill = hex_rgba(cols["accent"] if word["accent"] else cols["text"])[:3]
            d.text(
                (word["x"], line["y"]),
                word["text"],
                font=f,
                fill=fill,
                anchor="la",
                stroke_width=sw,
                stroke_fill=hex_rgba(cols["stroke"])[:3],
            )


def code_g(wi: int) -> int:
    return 16 * (min(wi, MAX_WORDS_CODED - 1) + 1)


def code_b(li: int) -> int:
    return 8 * (min(li, MAX_LETTERS_CODED - 1) + 1)


def decode_words(mask: Path | Image.Image, scene: dict) -> list[dict]:
    """Word boxes, glyph masks and letters from a mask pass: ``{text, box, mask, color, letters: [{char, px, box}]}``
    per headline word, in reading order (words with no pixel are left out)."""
    im = mask if isinstance(mask, Image.Image) else Image.open(mask)
    a = np.asarray(im.convert("RGBA"))
    alpha = a[..., 3]
    on = alpha >= 64
    wcode = np.where(on, np.rint(a[..., 1] / 16.0).astype(int) - 1, -1)
    lcode = np.where(on, np.rint(a[..., 2] / 8.0).astype(int) - 1, -1)
    cols = scene["colors"]
    out, wi = [], 0
    for line in scene["lines"]:
        for word in line["words"]:
            sel = wcode == min(wi, MAX_WORDS_CODED - 1)
            wi += 1
            if not sel.any():
                continue
            ys, xs = np.nonzero(sel)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            letters = []
            for li, ch in enumerate(word["text"]):
                ls = sel & (lcode == min(li, MAX_LETTERS_CODED - 1))
                if ls.any():
                    ly, lx = np.nonzero(ls)
                    lb = [int(lx.min()), int(ly.min()), int(lx.max()) + 1, int(ly.max()) + 1]
                else:
                    lb = None
                letters.append({"char": ch, "px": int(ls.sum()), "box": lb, "_mask": ls})
            col = hex_rgba(cols["accent"] if word["accent"] else cols["text"])[:3]
            out.append(
                {
                    "text": word["text"],
                    "box": [x0, y0, x1, y1],
                    "mask": (alpha[y0:y1, x0:x1] >= 128) & sel[y0:y1, x0:x1],
                    "color": list(col),
                    "letters": letters,
                }
            )
    return out


def occlusion(words: list[dict], subject_alpha: np.ndarray | None) -> dict:
    """``max_letter_hidden`` (share of the most hidden letter's pixels under the subject, alpha > 0.5) and
    ``max_word_height_hidden`` (hidden area as an equivalent vertical share across the full word width), plus the most
    hidden first letter."""
    if subject_alpha is None:
        return {"max_letter_hidden": 0.0, "max_word_height_hidden": 0.0, "first_letter_hidden": 0.0}
    cover = subject_alpha > 0.5
    worst, word_height, first = 0.0, 0.0, 0.0
    for w in words:
        hidden_px = 0
        for i, lt in enumerate(w["letters"]):
            if not lt["px"]:
                continue
            hidden = lt["_mask"] & cover
            hid = float(hidden.sum()) / lt["px"]
            worst = max(worst, hid)
            hidden_px += int(hidden.sum())
            if i == 0:
                first = max(first, hid)
        bw, bh = w["box"][2] - w["box"][0], w["box"][3] - w["box"][1]
        word_height = max(word_height, hidden_px / max(1, bw * bh))
    return {
        "max_letter_hidden": round(worst, 4),
        "max_word_height_hidden": round(word_height, 4),
        "first_letter_hidden": round(first, 4),
    }


def public_words(words: list[dict]) -> list[dict]:
    """Words without numpy arrays, for JSON."""
    return [
        {
            "text": w["text"],
            "box": w["box"],
            "color": w["color"],
            "letters": [{k: v for k, v in lt.items() if k != "_mask"} for lt in w["letters"]],
        }
        for w in words
    ]


# ------------------------------------------------------------------------------------------------- placing the frame
def transform(
    src: tuple[int, int],
    W: int,
    H: int,
    face: list[float] | None,
    target: dict,
    zoom: float = 1.0,
    *,
    free_subject: bool = False,
) -> tuple[float, float, float]:
    """(scale, ox, oy): source px -> canvas px (``x * scale + ox``). Covers the canvas; with a face, zoomed towards
    ``target["h"]`` times ``zoom`` (at most ``MAX_ENLARGE``: plain Lanczos resampling of the whole frame, ADR 0010
    ruling) and shifted so the face centre lands at ``target`` (cx, cy), as far as the cover allows."""
    sw, sh = src
    s0 = max(W / sw, H / sh)
    s = s0
    if face:
        want = float(target.get("h", 0.4)) * H / max(1.0, face[3]) * zoom
        s = min(max(s0, want), max(s0, MAX_ENLARGE))
    dw, dh = sw * s, sh * s
    if face:
        fcx, fcy = face[0] + face[2] / 2, face[1] + face[3] / 2
        ox = float(target.get("cx", 0.5)) * W - fcx * s
        oy = float(target.get("cy", 0.5)) * H - fcy * s
    else:
        ox, oy = (W - dw) / 2, (H - dh) / 2
    if not free_subject:
        ox = min(0.0, max(W - dw, ox))
        oy = min(0.0, max(H - dh, oy))
    return s, ox, oy


def place(img: Image.Image, W: int, H: int, s: float, ox: float, oy: float) -> Image.Image:
    sw, sh = img.size
    big = img.resize((max(1, round(sw * s)), max(1, round(sh * s))), Image.LANCZOS)
    x, y = int(round(-ox)), int(round(-oy))
    return big.crop((x, y, x + W, y + H))


def busiest_region(gray: np.ndarray, win: tuple[int, int], avoid: list[list[float]]) -> tuple[int, int, float] | None:
    """(x, y, detail) of the ``win`` (w, h) window with the most edges (``detail``: mean absolute luma step per pixel),
    overlapping no ``avoid`` box (x, y, w, h)."""
    Hs, Ws = gray.shape
    ww, wh = win
    if ww > Ws or wh > Hs:
        return None
    g = gray.astype(np.float32)
    e = np.zeros_like(g)
    e[:, 1:] += np.abs(np.diff(g, axis=1))
    e[1:, :] += np.abs(np.diff(g, axis=0))
    ii = np.pad(e.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best, at = -1.0, None
    sx, sy = max(1, (Ws - ww) // 16), max(1, (Hs - wh) // 9)
    for y in range(0, Hs - wh + 1, sy):
        for x in range(0, Ws - ww + 1, sx):
            if any(x < b[0] + b[2] and b[0] < x + ww and y < b[1] + b[3] and b[1] < y + wh for b in avoid):
                continue
            v = ii[y + wh, x + ww] - ii[y, x + ww] - ii[y + wh, x] + ii[y, x]
            if v > best:
                best, at = v, (x, y)
    return None if at is None else (at[0], at[1], float(best) / (ww * wh))


def _pad(b: list[float], k: float) -> list[float]:
    return [b[0] - k * b[2], b[1] - k * b[3], b[2] * (1 + 2 * k), b[3] * (1 + 2 * k)]


def _overlaps(a: list[float], b: list[float]) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def keep_head_inside(
    face: list[float], s: float, ox: float, oy: float, W: int, H: int, *, shoulder_crop: bool = False
) -> tuple[float, float]:
    """Shift a freely placed cut-out just enough to keep the inferred full head and chin inside safe margins."""
    x, y, w, h = (float(v) for v in face)
    left = 0.015 * W - (x - 0.16 * w) * s
    right = 0.985 * W - (x + 1.16 * w) * s
    top = 0.02 * H - (y - 0.26 * h) * s
    bottom_margin = 0.02 if shoulder_crop else 0.06
    bottom = (1.0 - bottom_margin) * H - (y + h) * s
    ox = (left + right) / 2 if left > right else float(np.clip(ox, left, right))
    oy = (top + bottom) / 2 if top > bottom else float(np.clip(oy, top, bottom))
    return ox, oy


def clear_of_face(
    text: str, font: str, tb: dict, face: list[float], W: int, H: int, blocks: list[dict]
) -> tuple[dict, list, int]:
    """The template's text box, or (when it overlaps the padded face) the largest band clear of the face: above,
    below (never into the bottom-right corner band), left or right of it. Text never covers a face. Returns
    (box, lines, size)."""
    fx, fy, fw, fh = _pad(face, FACE_PAD)
    m = TEXT_MARGIN
    lines = int(tb.get("lines", 2))
    mx = float(tb.get("max_size", 0.14))

    def box_px(b: dict) -> list[float]:
        return [b["x"] * W, b["y"] * H, b["w"] * W, b["h"] * H]

    def fit(b: dict) -> tuple[list, int]:
        if b["w"] <= 0.05 or b["h"] <= 0.05:
            return [], 0
        if any(_overlaps(box_px(b), [k["x"], k["y"], k["w"], k["h"]]) for k in blocks):
            return [], 0
        return fit_text(text, font, b["w"] * W, b["h"] * H, mx * H, lines)

    if not _overlaps(box_px(tb), [fx, fy, fw, fh]):
        return (tb, *fit(tb)) if fit(tb)[1] else (tb, *fit_text(text, font, tb["w"] * W, tb["h"] * H, mx * H, lines))
    x0, x1, y0, y1 = fx / W, (fx + fw) / W, fy / H, (fy + fh) / H
    bottom = 1.0 - (1.0 - 0.80) - m  # stay above the duration stamp band
    cands = [
        {"x": m, "y": m, "w": 1 - 2 * m, "h": y0 - 2 * m, "align": "center", "valign": "bottom", "side": "top"},
        {"x": m, "y": y1 + m, "w": 1 - 2 * m, "h": bottom - y1 - m, "align": "center", "valign": "top", "side": "bottom"},
        {"x": m, "y": m, "w": x0 - 2 * m, "h": bottom - m, "align": "left", "valign": "center", "side": "left"},
        {"x": x1 + m, "y": m, "w": 1 - x1 - 2 * m, "h": bottom - m, "align": "right", "valign": "center", "side": "right"},
    ]
    best = (tb, [], 0)
    for c in cands:
        got = fit(c)
        if got[1] > best[2]:
            best = (c, *got)
    if not best[2]:  # nothing clear: the template's box at the smallest size, the scorecard will say so
        return (tb, *fit_text(text, font, tb["w"] * W, tb["h"] * H, mx * H, lines))
    return best


# ------------------------------------------------------------------------------------------------- the scene
def _tuck_eval(masks: list, dy: float, sub_a: np.ndarray, face: list[float]) -> dict | None:
    """Occlusion of a candidate tuck (letter crops from `letter_masks`, moved down ``dy`` px): None when a glyph
    touches the face box or leaves the canvas, else ``{max_letter_hidden, first_letter_hidden}``."""
    H, W = sub_a.shape
    fx0, fy0 = int(face[0]), int(face[1])
    fx1, fy1 = int(np.ceil(face[0] + face[2])), int(np.ceil(face[1] + face[3]))
    worst, word_height, first = 0.0, 0.0, 0.0
    word_cover: dict[int, tuple[int, int, int, int, int]] = {}
    d = int(round(dy))
    for wi, li, x0, y0, g, n in masks:
        y0 += d
        h, w = g.shape
        X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        if X1 - X0 < w or Y1 - Y0 < h:
            return None  # (partly) off the canvas
        a0, b0, a1, b1 = max(X0, fx0), max(Y0, fy0), min(X1, fx1), min(Y1, fy1)
        if a1 > a0 and b1 > b0 and g[b0 - Y0 : b1 - Y0, a0 - X0 : a1 - X0].any():
            return None  # a glyph on the face
        hidden = g & (sub_a[Y0:Y1, X0:X1] > 0.5)
        hid = float(hidden.sum()) / n
        worst = max(worst, hid)
        left, top, right, bottom, hidden_px = word_cover.get(wi, (X0, Y0, X1, Y1, 0))
        word_cover[wi] = (
            min(left, X0),
            min(top, Y0),
            max(right, X1),
            max(bottom, Y1),
            hidden_px + int(hidden.sum()),
        )
        if li == 0:
            first = max(first, hid)
    for left, top, right, bottom, hidden_px in word_cover.values():
        word_height = max(word_height, hidden_px / max(1, (right - left) * (bottom - top)))
    return {
        "max_letter_hidden": round(worst, 4),
        "max_word_height_hidden": round(word_height, 4),
        "first_letter_hidden": round(first, 4),
    }


def _tuck_places(tb: dict, fo: list[float], head: float | None, W: int, H: int) -> list[tuple[str, dict, float, float]]:
    """Where a tucked headline may go for one view, best first: ``(where, text box, lowest baseline, highest
    baseline)`` in px. ``crown``: the template's box, its last line behind the top of the head; ``shoulder-left`` /
    ``shoulder-right``: a band beside the face, its last letters behind the shoulder line."""
    out = []
    if head is not None and fo[1] - head >= 0.02 * H:
        out.append(("crown", tb, fo[1] - 0.02 * H, head))
    gap = 0.03 * W
    left = (fo[0] - gap) / W - TEXT_MARGIN
    if left >= 0.22:
        out.append(("shoulder-left", {**tb, "x": TEXT_MARGIN, "w": left, "align": "left"}, 0.97 * H, fo[1]))
    right = 1 - TEXT_MARGIN - (fo[0] + fo[2] + gap) / W
    if right >= 0.22:
        x = (fo[0] + fo[2] + gap) / W
        out.append(("shoulder-right", {**tb, "x": x, "w": right, "align": "right"}, 0.97 * H, fo[1]))
    return out


def tuck(
    text: str, font: str, tb: dict, size0: int, frame_size: tuple[int, int], subject: Image.Image, face: list[float],
    target: dict, W: int, H: int, face_max: float,
) -> dict | None:  # fmt: skip
    """Search a text-behind placement: the headline's last line behind the crown of the head, or beside the face with
    its last letters behind the shoulder line (`_tuck_places`); never a glyph on the face box, every letter at most
    ``MAX_HIDDEN`` hidden, at least one at least ``TUCK_MIN_HIDDEN``, first letters untouched. For each place in turn
    it tries sizes from ``size0`` down to ``max(size0 / 2, TUCK_MIN_SIZE x H)``, 1..``tb.lines`` lines, extra zoom
    towards the face (capped by ``MAX_ENLARGE`` and ``face_max``), then the height.
    Returns ``{s, ox, oy, lines, occlusion, bottom, side, tuck: {where, size, fit_size, zoom, lines}}`` or None."""
    words = text.split()
    max_lines = max(1, int(tb.get("lines", 2)))
    floor = max(MIN_SIZE, int(max(0.5 * size0, TUCK_MIN_SIZE * H)))
    views = []  # per zoom: transform, subject alpha, face box, places
    seen = set()
    for z in TUCK_ZOOMS:
        s, ox, oy = transform(frame_size, W, H, face, target, zoom=z, free_subject=True)
        key = (round(s, 4), round(ox), round(oy))
        if key in seen:
            continue
        seen.add(key)
        fo = [face[0] * s + ox, face[1] * s + oy, face[2] * s, face[3] * s]
        if fo[3] / H > face_max:
            break
        sub_a = np.asarray(place(subject.convert("RGBA"), W, H, s, ox, oy))[..., 3].astype(np.float32) / 255.0
        cols = sub_a[:, int(max(0, fo[0])) : int(min(W, fo[0] + fo[2]))]
        rows = np.nonzero((cols > 0.5).any(axis=1))[0]
        views.append((z, s, ox, oy, sub_a, fo, _tuck_places(tb, fo, float(rows[0]) if len(rows) else None, W, H)))
    for where in ("crown", "shoulder-left", "shoulder-right"):
        size = size0
        while size >= floor:
            f = load_font(font, size)
            lh = line_height(f)
            desc = f.getmetrics()[1]
            for k in range(1, min(max_lines, len(words)) + 1):
                lw = split_lines(words, k)
                width = max(f.getlength(" ".join(x)) for x in lw)
                for z, s, ox, oy, sub_a, fo, places in views:
                    for name, box, lo, hi in places:
                        if name != where or width > box["w"] * W:
                            continue
                        lines0 = place_text(lw, size, font, box, W, H, y=0.0)
                        masks = [
                            (wi, li, x0, y0, c >= 128, int((c >= 128).sum())) for wi, li, x0, y0, c in letter_masks(lines0, font)
                        ]
                        masks = [m for m in masks if m[5]]
                        base, step = lo, (0.006 if where == "crown" else 0.01) * H
                        while base >= hi:
                            y = base - (lh - desc) - lh * (k - 1)
                            if y < 0.02 * H:
                                break
                            occ = _tuck_eval(masks, y, sub_a, fo)
                            if (
                                occ is not None
                                and TUCK_MIN_HIDDEN <= occ["max_letter_hidden"] <= MAX_HIDDEN
                                and occ["max_word_height_hidden"] <= MAX_HIDDEN
                                and occ["first_letter_hidden"] == 0.0
                            ):
                                lines = place_text(lw, size, font, box, W, H, y=y)
                                side = {"crown": "top", "shoulder-left": "left", "shoulder-right": "right"}[where]
                                found = {"s": s, "ox": ox, "oy": oy, "lines": lines, "occlusion": occ, "side": side}
                                found |= {"bottom": base + desc, "box": box}
                                return found | {"tuck": {"where": where, "size": size, "fit_size": size0, "zoom": z, "lines": k}}
                            base -= step
            size = int(size * 0.92) if size > floor else floor - 1
    return None


def build(
    spec: dict,
    frame: Image.Image | None,
    subject: Image.Image | None,
    face: list[float] | None,
    text: str,
    workdir: Path,
    W: int,
    H: int,
    *,
    font: str,
    accent: str | None = None,
    detect: Callable[[Image.Image], list | None] | None = None,
    face_max: float = 0.55,
    focus: list[float] | None = None,
) -> tuple[dict, dict[str, Path]]:
    """The scene of one candidate and its canvas files (in ``workdir``). ``frame`` is the real frame (None: a plain
    surface, used when no frame may be shown), ``subject`` its cut-out (RGBA, same size) or None for a text layout,
    ``face`` the face box ``[x, y, w, h]`` in frame pixels or None; ``face_max`` caps the face height share a
    text-behind zoom may reach."""
    workdir.mkdir(parents=True, exist_ok=True)
    L = spec.get("layout") or {}
    colors = {"text": TEXT, "stroke": STROKE, "surface": SURFACE, **(spec.get("colors") or {})}
    colors["accent"] = accent or colors.get("accent") or TEXT
    assets: dict[str, Path] = {}
    reasons: dict[str, str] = {}
    if frame is not None and face is not None:
        s0 = max(W / frame.size[0], H / frame.size[1])
        if s0 > MAX_ENLARGE + 1e-6:  # never enlarge a face past plain resampling's limit
            reasons["layout"] = f"the frame would be enlarged {s0:.2f}x (over {MAX_ENLARGE}x) with a face in it"
            frame, face, subject = None, None, None
    use_subject = subject is not None and face is not None
    if frame is None:
        frame = Image.new("RGB", (W, H), hex_rgba(colors["surface"])[:3])
        face = None

    tb = dict(L.get("text") or {"x": 0.05, "y": 0.06, "w": 0.6, "h": 0.4, "max_size": 0.14, "lines": 2})
    lines_w, size = fit_text(text, font, tb["w"] * W, tb["h"] * H, float(tb.get("max_size", 0.14)) * H, int(tb.get("lines", 2)))
    tucked = None
    if use_subject and L.get("depth") == "behind" and text.strip():
        tucked = tuck(text, font, tb, size, frame.size, subject, face, L.get("face") or {}, W, H, face_max)
        if tucked is None:
            reasons["depth"] = "no tuck keeps every letter and word-height 5-25 % hidden, first letters and the face clear: flat"
    if tucked:
        s, ox, oy = tucked["s"], tucked["ox"], tucked["oy"]
    else:
        s, ox, oy = transform(frame.size, W, H, face, L.get("face") or {}, free_subject=use_subject)
        if use_subject and face is not None:
            ox, oy = keep_head_inside(face, s, ox, oy, W, H, shoulder_crop=spec.get("concept") == "reaction-stat")
    bg_s, bg_ox, bg_oy = transform(frame.size, W, H, None, {})
    bg = place(frame.convert("RGB"), W, H, bg_s, bg_ox, bg_oy)
    face_out = (
        [round(face[0] * s + ox, 1), round(face[1] * s + oy, 1), round(face[2] * s, 1), round(face[3] * s, 1)] if face else None
    )
    marker = None
    if focus is not None and L.get("marker"):
        mx = float(focus[0]) * frame.width * bg_s + bg_ox
        my = float(focus[1]) * frame.height * bg_s + bg_oy
        radius = float((L.get("marker") or {}).get("radius", 0.085)) * H
        line = max(4, round(H * 0.009))
        start = (max(0.04 * W, mx - 2.0 * radius), max(0.08 * H, my - 1.65 * radius))
        end = (mx - 0.72 * radius, my - 0.70 * radius)
        marker_box = [min(start[0], mx - radius), min(start[1], my - radius), 0.0, 0.0]
        marker_box[2] = max(start[0], mx + radius) - marker_box[0]
        marker_box[3] = max(start[1], my + radius) - marker_box[1]
        if not face_out or not _overlaps(marker_box, _pad(face_out, 0.08)):
            d = ImageDraw.Draw(bg)
            color = hex_rgba(colors["accent"])[:3]
            d.ellipse((mx - radius, my - radius, mx + radius, my + radius), outline=color, width=line)
            d.line((start, end), fill=color, width=line)
            ux, uy = end[0] - start[0], end[1] - start[1]
            norm = max(1.0, float(np.hypot(ux, uy)))
            ux, uy = ux / norm, uy / norm
            head = 0.28 * radius
            left = (end[0] - head * ux + 0.55 * head * uy, end[1] - head * uy - 0.55 * head * ux)
            right = (end[0] - head * ux - 0.55 * head * uy, end[1] - head * uy + 0.55 * head * ux)
            d.polygon((end, left, right), fill=color)
            marker = {"kind": "circle-arrow", "x": round(mx, 1), "y": round(my, 1), "radius": round(radius, 1)}
    assets["bg.png"] = workdir / "bg.png"
    bg.save(assets["bg.png"])
    if use_subject:
        sub = place(subject.convert("RGBA"), W, H, s, ox, oy)
        assets["subject.png"] = workdir / "subject.png"
        sub.save(assets["subject.png"])

    callout, callout_reason = None, None
    if L.get("callout"):
        c = L["callout"]
        cw, chh = int(round(c["w"] * W)), int(round(c["w"] * W * 9 / 16))
        zoom = float(c.get("zoom", 1.0))
        sw, sh = frame.size
        avoid = [[face[0] - 0.5 * face[2], face[1] - 0.6 * face[3], 2 * face[2], 2.4 * face[3]]] if face else []
        if use_subject:  # the card shows something beside the speaker, never part of them
            sa = np.asarray(subject.convert("RGBA"))[..., 3] > 127
            if sa.any():
                ys, xs = np.nonzero(sa)
                avoid.append([float(xs.min()), float(ys.min()), float(xs.max() - xs.min()), float(ys.max() - ys.min())])
        gray = np.asarray(frame.convert("L"))
        refused, why = "", "no region of the frame clear of the speaker"
        card = [round(c["x"] * W), round(c["y"] * H), cw, chh]
        if face_out and _overlaps(card, _pad(face_out, 0.25)):
            card[0] = W - card[0] - cw  # the other side of the frame
            if _overlaps(card, _pad(face_out, 0.25)):
                card, why = None, "the card would cover the face"
        for z in ([zoom, 1.0] if zoom > 1.0 else [1.0]) if card else []:
            win = (int(cw / (bg_s * z)), int(chh / (bg_s * z)))
            got = busiest_region(gray, win, avoid)
            if got is None:
                continue
            if got[2] < CALLOUT_MIN_DETAIL:
                why = f"nothing detailed enough to call out (detail {got[2]:.1f} < {CALLOUT_MIN_DETAIL})"
                break
            at = got[:2]
            crop = frame.crop((at[0], at[1], at[0] + win[0], at[1] + win[1])).convert("RGB")
            f = cw / win[0]
            if f > 1.0:
                from .cutout import detect_faces, upscale  # noqa: PLC0415

                try:
                    crop = upscale(crop, f, detect or detect_faces)
                except RushesError as e:
                    refused = e.message
                    continue
            crop = crop.resize((cw, chh), Image.LANCZOS)
            assets["callout.png"] = workdir / "callout.png"
            crop.save(assets["callout.png"])
            callout = {"src": "callout.png", "x": card[0], "y": card[1], "w": cw, "h": chh, "zoom": round(z, 3)}
            callout |= {"region": [at[0], at[1], win[0], win[1]], "detail": round(got[2], 2)}
            callout |= {"refused": refused} if refused else {}
            break
        if callout is None:
            callout_reason = why

    if tucked:
        lines = tucked["lines"]
        tb = tucked["box"]
        if tucked["side"] == "top":
            far = min(0.95, tucked["bottom"] / H)
            panel = {"side": "top", "from": round(max(0.0, far - 0.06), 4), "to": round(min(1.0, far + PANEL_FADE), 4)}
        else:  # beside the face: the scrim covers the band and fades towards the speaker
            far = tb["x"] + tb["w"] if tucked["side"] == "left" else 1 - tb["x"]
            panel = {"side": tucked["side"], "from": round(min(0.95, far), 4), "to": round(min(1.0, far + PANEL_FADE), 4)}
        if not L.get("panel"):
            panel = None
    else:
        if face_out and text.strip():
            tb, lines_w, size = clear_of_face(text, font, tb, face_out, W, H, [callout] if callout else [])
        lines = place_text(lines_w, size, font, tb, W, H) if text.strip() else []  # flat: never over the face
        panel = L.get("panel")
        if tb.get("side") and panel:  # the text moved to a band: its scrim goes with it
            far = {"top": tb["y"] + tb["h"], "bottom": 1 - tb["y"], "left": tb["x"] + tb["w"], "right": 1 - tb["x"]}[tb["side"]]
            panel = {"side": tb["side"], "from": round(min(0.95, far), 4), "to": round(min(1.0, far + PANEL_FADE), 4)}
    scene: dict[str, Any] = {
        "width": W,
        "height": H,
        "template": spec.get("name"),
        "background": "bg.png",
        "subject": "subject.png" if use_subject else None,
        "callout": callout,
        "callout_reason": callout_reason,
        "marker": marker,
        "text_box": tb,
        "panel": panel,
        "lines": lines,
        "colors": colors,
        "stroke": float(L.get("stroke", STROKE_EM)),
        "face_box": face_out,
        "depth": "behind" if tucked else "flat",
        "layout": "subject" if use_subject else "text",
        "zoom": round(s, 4),
        "tuck": tucked["tuck"] if tucked else None,
        "reasons": reasons,
        "occlusion": tucked["occlusion"]
        if tucked
        else {"max_letter_hidden": 0.0, "max_word_height_hidden": 0.0, "first_letter_hidden": 0.0},
    }
    return scene, assets
