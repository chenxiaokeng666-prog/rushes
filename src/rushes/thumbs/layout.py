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

Occlusion (text behind the subject): no letter more than ``MAX_HIDDEN`` hidden and the first letter of every word
never touched. Text-behind layouts move the text up until that holds; when it cannot, the scene goes ``flat``.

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

MAX_HIDDEN = 0.30
STROKE_EM = 0.05  # dark outline around the glyphs, as a share of the font size (outside the glyph)
STROKE = "#0b0d10"
SURFACE = "#0b0d10e0"
TEXT = "#ffffff"
MAX_WORDS_CODED = 15  # word codes 16..240 in G
MAX_LETTERS_CODED = 31  # letter codes 8..248 in B
MIN_SIZE = 18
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


def draw_mask(scene: dict, font_path: str) -> Image.Image:
    """The mask pass with Pillow: each letter in its code colour, coverage in alpha, transparent elsewhere."""
    W, H = scene["width"], scene["height"]
    out = np.zeros((H, W, 4), np.uint8)
    wi = 0
    for line in scene["lines"]:
        f = load_font(font_path, line["size"])
        for word in line["words"]:
            for li, (ch, dx) in enumerate(zip(word["text"], letter_offsets(word["text"], f))):
                cov = Image.new("L", (W, H), 0)
                ImageDraw.Draw(cov).text((word["x"] + dx, line["y"]), ch, font=f, fill=255, anchor="la")
                c = np.asarray(cov)
                take = c > out[..., 3]
                out[take] = (255, code_g(wi), code_b(li), 0)
                out[..., 3] = np.where(take, c, out[..., 3])
            wi += 1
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
    ``first_letter_hidden`` (the most hidden first letter of any word)."""
    if subject_alpha is None:
        return {"max_letter_hidden": 0.0, "first_letter_hidden": 0.0}
    cover = subject_alpha > 0.5
    worst, first = 0.0, 0.0
    for w in words:
        for i, lt in enumerate(w["letters"]):
            if not lt["px"]:
                continue
            hid = float((lt["_mask"] & cover).sum()) / lt["px"]
            worst = max(worst, hid)
            if i == 0:
                first = max(first, hid)
    return {"max_letter_hidden": round(worst, 4), "first_letter_hidden": round(first, 4)}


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
def transform(src: tuple[int, int], W: int, H: int, face: list[float] | None, target: dict) -> tuple[float, float, float]:
    """(scale, ox, oy): source px -> canvas px (``x * scale + ox``). Covers the canvas; with a face, zoomed towards
    ``target["h"]`` (never past 1:1 source pixels) and shifted so the face centre lands at ``target`` (cx, cy)."""
    sw, sh = src
    s0 = max(W / sw, H / sh)
    s = s0
    if face:
        want = float(target.get("h", 0.4)) * H / max(1.0, face[3])
        s = min(max(s0, want), max(s0, 1.0))
    dw, dh = sw * s, sh * s
    if face:
        fcx, fcy = face[0] + face[2] / 2, face[1] + face[3] / 2
        ox = float(target.get("cx", 0.5)) * W - fcx * s
        oy = float(target.get("cy", 0.5)) * H - fcy * s
    else:
        ox, oy = (W - dw) / 2, (H - dh) / 2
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
) -> tuple[dict, dict[str, Path]]:
    """The scene of one candidate and its canvas files (in ``workdir``). ``frame`` is the real frame (None: a plain
    surface, used when no frame may be shown), ``subject`` its cut-out (RGBA, same size) or None for a text layout,
    ``face`` the face box ``[x, y, w, h]`` in frame pixels or None."""
    workdir.mkdir(parents=True, exist_ok=True)
    L = spec.get("layout") or {}
    colors = {"text": TEXT, "stroke": STROKE, "surface": SURFACE, **(spec.get("colors") or {})}
    colors["accent"] = accent or colors.get("accent") or TEXT
    assets: dict[str, Path] = {}
    use_subject = subject is not None and face is not None
    if frame is None:
        frame = Image.new("RGB", (W, H), hex_rgba(colors["surface"])[:3])
        face = None
    s, ox, oy = transform(frame.size, W, H, face if use_subject or face else None, L.get("face") or {})
    bg = place(frame.convert("RGB"), W, H, s, ox, oy)
    assets["bg.png"] = workdir / "bg.png"
    bg.save(assets["bg.png"])
    face_out = (
        [round(face[0] * s + ox, 1), round(face[1] * s + oy, 1), round(face[2] * s, 1), round(face[3] * s, 1)] if face else None
    )
    sub_alpha = None
    if use_subject:
        sub = place(subject.convert("RGBA"), W, H, s, ox, oy)
        assets["subject.png"] = workdir / "subject.png"
        sub.save(assets["subject.png"])
        sub_alpha = np.asarray(sub)[..., 3].astype(np.float32) / 255.0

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
            win = (int(cw / (s * z)), int(chh / (s * z)))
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

    tb = dict(L.get("text") or {"x": 0.05, "y": 0.06, "w": 0.6, "h": 0.4, "max_size": 0.14, "lines": 2})
    lines_w, size = fit_text(text, font, tb["w"] * W, tb["h"] * H, float(tb.get("max_size", 0.14)) * H, int(tb.get("lines", 2)))
    tb0, lines_w0, size0 = dict(tb), lines_w, size  # the template's own box: text-behind tucks this one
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
        "text_box": tb,
        "panel": panel,
        "lines": lines,
        "colors": colors,
        "stroke": float(L.get("stroke", STROKE_EM)),
        "face_box": face_out,
        "depth": "flat",
        "layout": "subject" if use_subject else "text",
    }
    occ = {"max_letter_hidden": 0.0, "first_letter_hidden": 0.0}
    if use_subject and L.get("depth") == "behind" and lines:
        # tuck the last line behind the top of the head, then move up until the occlusion rules hold
        cols = sub_alpha[:, int(max(0, face_out[0])) : int(min(W, face_out[0] + face_out[2]))] if face_out else sub_alpha
        rows = np.nonzero((cols > 0.5).any(axis=1))[0]
        head = float(rows[0]) if len(rows) else H * 0.5
        lh = line_height(load_font(font, size0))
        y = head + float(L.get("tuck", 0.35)) * size0 - lh * len(lines_w0)
        top = float(tb0.get("y", 0.03)) * H * 0.5
        while y >= top:
            scene["lines"] = place_text(lines_w0, size0, font, tb0, W, H, y=y)
            words = decode_words(draw_mask(scene, font), scene)
            occ = occlusion(words, sub_alpha)
            if occ["max_letter_hidden"] <= MAX_HIDDEN and occ["first_letter_hidden"] == 0.0:
                scene["depth"] = "behind"
                scene["text_box"] = tb0
                break
            y -= 0.02 * H
        if scene["depth"] != "behind":
            scene["lines"] = lines
            occ = {"max_letter_hidden": 0.0, "first_letter_hidden": 0.0}
        else:
            scene["panel"] = L.get("panel")  # tucked behind the head: the template's own scrim
    scene["occlusion"] = occ
    return scene, assets
