"""A brief chapter-start label, registered as an output-time picture overlay.

Consecutive duplicate chapter titles merge. Designed cards and base-layer overlays suppress the label; screen layouts
prefer the lower third above captions instead of browser/application chrome. Vertical masters never draw it.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .. import overlays
from ..artifacts import read_artifact, write_artifact
from ..pipeline import Ctx, StageFailed, stage
from ..util import log

DIR = "chapterstrip"
FADE_S = 0.2
Z = 25
FONTS = Path(__file__).resolve().parents[1] / "data" / "fonts"
FONT = FONTS / "Inter-400.woff2"
CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")
STYLES = ("pill", "plain")
_PRIOR_OVERLAY_OWNERS = frozenset({"broll", "cards", "camoverlay", "graphics"})


def _empty(ctx: Ctx, reason: str) -> None:
    shutil.rmtree(ctx.w(DIR), ignore_errors=True)
    write_artifact(ctx.w("overlays") / "chapterstrip.json", "overlays", {"owner": "chapterstrip", "overlays": []})
    log(f"chapterstrip: {reason}")


def _vertical_master(ctx: Ctx) -> bool:
    return int(ctx.p("render.height")) > int(ctx.p("render.width"))


def _covered(o: dict) -> bool:
    """Whether an existing overlay should replace the quiet always-on label."""
    if o.get("layer") == "base":
        return True
    if o.get("owner") in ("cards", "graphics"):
        return True
    if str(o.get("kind", "")).endswith("-card"):
        return True
    b = o.get("box") or {}
    return float(b.get("w", 0)) >= 0.8 and float(b.get("h", 0)) >= 0.8


def _subtract(a: float, b: float, hidden: list[tuple[float, float]]) -> list[tuple[float, float]]:
    spans = [(a, b)]
    for h0, h1 in hidden:
        out = []
        for x0, x1 in spans:
            if h1 <= x0 or x1 <= h0:
                out.append((x0, x1))
            else:
                out += [(x0, min(x1, h0)), (max(x0, h1), x1)]
        spans = [(x0, x1) for x0, x1 in out if x1 - x0 > 1e-6]
    return spans


def spans(chapters: list[dict], runtime: float, blockers: list[dict], duration: float = 3.5) -> list[dict]:
    """Short visible chapter-label spans in output time; duplicate consecutive titles are one chapter."""
    ordered = sorted(
        ({"t": max(0.0, float(c["t"])), "title": " ".join(str(c["title"]).split())} for c in chapters if float(c["t"]) < runtime),
        key=lambda c: c["t"],
    )
    chs = []
    for ch in ordered:
        if chs and ch["title"].casefold() == chs[-1]["title"].casefold():
            continue
        chs.append(ch)
    hidden = sorted((max(0.0, float(o["out0"])), min(runtime, float(o["out1"]))) for o in blockers if _covered(o))
    out = []
    for i, ch in enumerate(chs):
        a = ch["t"]
        b = min(a + duration, chs[i + 1]["t"] if i + 1 < len(chs) else runtime)
        for x0, x1 in _subtract(a, b, hidden):
            if x1 - x0 >= 0.05:
                out.append({"out0": x0, "out1": x1, "title": ch["title"]})
    return out


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT), size)


def _draw(title: str, style: str, width: int, height: int, dst: Path) -> tuple[int, int]:
    size = max(16, round(height * 0.026))
    font = _font(size)
    probe = Image.new("L", (1, 1))
    measure = ImageDraw.Draw(probe)
    limit = width * 0.42
    if measure.textlength(title, font=font) > limit:
        lo, hi = 0, len(title)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if measure.textlength(title[:mid].rstrip() + "…", font=font) <= limit:
                lo = mid
            else:
                hi = mid - 1
        title = title[:lo].rstrip() + "…"
    box = measure.textbbox((0, 0), title, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    px, py = round(size * 0.7), round(size * 0.4)
    shadow = max(2, round(size * 0.12))
    w, h = tw + 2 * px + 2 * shadow, th + 2 * py + 2 * shadow
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if style == "pill":
        surface = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(surface).rounded_rectangle(
            (shadow, shadow, w - shadow - 1, h - shadow - 1), radius=(h - 2 * shadow) // 2, fill=(12, 15, 20, 172)
        )
        im.alpha_composite(surface)
    else:
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).text((px + shadow, py + shadow - box[1]), title, font=font, fill=190)
        blurred = mask.filter(ImageFilter.GaussianBlur(shadow))
        shade = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        shade.putalpha(blurred)
        im.alpha_composite(shade, (-shadow // 2, shadow // 2))
    ImageDraw.Draw(im).text((px + shadow, py + shadow - box[1]), title, font=font, fill=(245, 245, 245, 238))
    im.save(dst)
    return w, h


def _position(corner: str, w: int, h: int, W: int, H: int) -> tuple[float, float, float, float]:
    mx, my = 0.035, 0.035
    x = mx if corner.endswith("left") else 1.0 - mx - w / W
    y = my if corner.startswith("top") else 1.0 - my - h / H
    return x, y, w / W, h / H


def _overlaps(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def label_position(
    preferred: str,
    screen: bool,
    w: int,
    h: int,
    W: int,
    H: int,
    item: dict,
    blockers: list[dict],
    caption_position: float,
    caption_size: float,
) -> tuple[tuple[float, float, float, float], str]:
    """Pick a lower safe area on screen layouts and keep it clear of active picture overlays."""
    if screen:
        order = [preferred, "bottom-right" if preferred == "bottom-left" else "bottom-left"]
    else:
        order = [preferred, *[c for c in CORNERS if c != preferred]]
    order += [c for c in CORNERS if c not in order]
    active = [
        tuple(float(o["box"][k]) for k in ("x", "y", "w", "h"))
        for o in blockers
        if o.get("box") and float(item["out0"]) < float(o["out1"]) and float(o["out0"]) < float(item["out1"])
    ]
    fallback = None
    for corner in order:
        box = _position(corner, w, h, W, H)
        if corner.startswith("bottom"):
            y = min(box[1], caption_position - 2.2 * caption_size - box[3])
            box = (box[0], max(0.035, y), box[2], box[3])
        fallback = fallback or (box, corner)
        if not any(_overlaps(box, other) for other in active):
            return box, corner
    assert fallback is not None
    return fallback


def _inputs(ctx: Ctx) -> list[Path]:
    prior = [f for f in overlays.files(ctx) if f.stem in _PRIOR_OVERLAY_OWNERS]
    return [ctx.w("edl.json"), FONT, *prior]


@stage(
    "chapterstrip",
    reads=[
        "chapters",
        "picture.layout",
        "layout.enabled",
        "captions.position",
        "captions.size",
        "render.width",
        "render.height",
    ],
    inputs=_inputs,
    outputs=["work/overlays/chapterstrip.json"],
    needs=["work/edl.json", *(f"work/overlays/{o}.json" for o in sorted(_PRIOR_OVERLAY_OWNERS))],
    writes=[f"work/{DIR}/**", "work/overlays/chapterstrip.json"],
)
def chapterstrip(ctx: Ctx) -> None:
    """Draw the current chapter as a quiet corner label and register it for captions and the render."""
    stage_state = ctx.state.setdefault("stages", {}).setdefault("chapterstrip", {})
    stage_state["made"] = []
    if not ctx.p("chapters.strip", False):
        _empty(ctx, "chapters.strip = false")
        return
    if _vertical_master(ctx):
        _empty(ctx, "hidden in a vertical master")
        return
    screen = str(ctx.p("picture.layout", "single")) in {"pip", "screen"} or bool(ctx.p("layout.enabled", False))
    corner = str(ctx.p("chapters.strip_screen_corner", "bottom-left") if screen else ctx.p("chapters.strip_corner"))
    style = str(ctx.p("chapters.strip_style"))
    if corner not in CORNERS:
        raise StageFailed(f"chapters.strip_corner {corner!r} is unknown", fix=f"use one of {', '.join(CORNERS)}")
    if style not in STYLES:
        raise StageFailed(f"chapters.strip_style {style!r} is unknown", fix=f"use one of {', '.join(STYLES)}")
    edl = read_artifact(ctx.w("edl.json"), "edl")
    W, H = int(ctx.p("render.width")), int(ctx.p("render.height"))
    blockers = overlays.load(ctx, owners=_PRIOR_OVERLAY_OWNERS)
    planned = spans(
        edl.get("chapters") or [],
        float(edl["runtime"]),
        blockers,
        float(ctx.p("chapters.strip_duration", 3.5)),
    )
    out = ctx.w(DIR)
    if not planned:
        _empty(ctx, "no chapters")
        return
    shutil.rmtree(out, ignore_errors=True)
    write_artifact(ctx.w("overlays") / "chapterstrip.json", "overlays", {"owner": "chapterstrip", "overlays": []})
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for i, item in enumerate(planned):
        clip = out / f"strip-{i:04d}.png"
        w, h = _draw(item["title"], style, W, H, clip)
        made.append(clip.relative_to(ctx.outdir).as_posix())
        fade = min(FADE_S, (item["out1"] - item["out0"]) / 3)
        box, used_corner = label_position(
            corner,
            screen,
            w,
            h,
            W,
            H,
            item,
            blockers,
            float(ctx.p("captions.position", 0.915)),
            float(ctx.p("captions.size", 0.05)),
        )
        overlays.register(
            ctx,
            f"chapter-strip-{i:04d}",
            "chapter-strip",
            item["out0"],
            item["out1"],
            box,
            clip,
            Z,
            style=style,
            fade=(fade, fade),
            corner=used_corner,
            ease="smooth",
        )
    stage_state["made"] = made
    log(f"chapterstrip: {len(planned)} visible span(s)")
