"""thumbnails: real frames from the kept footage, picked by sharpness and exposure, with optional text, plus a
deterministic scorecard (word count, WCAG contrast, legibility at feed size). No generated faces, ever.

v0.1: frame picker + text layout + scorecard. Roadmap: subject cut-out (BiRefNet via rembg, explicit model) and HTML
templates rendered headless; see docs/stages/thumbnails.md.
"""

from __future__ import annotations

import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..artifacts import read_artifact, write_artifact
from ..pipeline import TAKE_EDITS, Ctx, stage
from ..util import log, run, which


def frame_scores(src: str, times: list[float], w: int = 320) -> list[dict]:
    out = []
    for t in times:
        raw = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{t:.2f}",
                "-i",
                src,
                "-frames:v",
                "1",
                "-vf",
                f"scale={w}:-2,format=gray",
                "-f",
                "rawvideo",
                "-",
            ],
            capture_output=True,
        ).stdout
        if not raw:
            continue
        h = len(raw) // w
        g = np.frombuffer(raw[: h * w], np.uint8).reshape(h, w).astype(np.float32)
        lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
        sharp = float(lap.var())
        mean = float(g.mean())
        expo = 1.0 - abs(mean - 120) / 120
        out.append(
            {
                "t": round(t, 2),
                "sharpness": round(sharp, 1),
                "exposure": round(expo, 3),
                "score": round(np.log1p(sharp) * max(expo, 0.05), 3),
            }
        )
    return out


def font_path(name: str | None, font_dir: str | None) -> str | None:
    from pathlib import Path  # noqa: PLC0415

    if font_dir and Path(font_dir).is_dir():
        fs = sorted(Path(font_dir).glob("*.[ot]tf"))
        bold = [f for f in fs if "bold" in f.name.lower()]
        if bold or fs:
            return str((bold or fs)[0])
    if which("fc-match"):
        p = subprocess.run(
            ["fc-match", "-f", "%{file}", f"{name or 'DejaVu Sans'}:bold"], capture_output=True, text=True
        ).stdout.strip()
        if p:
            return p
    return None


def luminance(rgb: tuple) -> float:
    c = [x / 255 for x in rgb[:3]]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(a: tuple, b: tuple) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return round((la + 0.05) / (lb + 0.05), 2)


def compose(frame: Image.Image, text: str, fpath: str | None, accent: str) -> tuple[Image.Image, dict]:
    W, H = frame.size
    im = frame.convert("RGB")
    card: dict = {"words": len(text.split()) if text else 0}
    if not text:
        return im, card
    d = ImageDraw.Draw(im)
    size = int(H * 0.16)
    font = ImageFont.truetype(fpath, size) if fpath else ImageFont.load_default(size=size)
    while d.textlength(text.upper(), font=font) > W * 0.9 and size > 20:
        size = int(size * 0.92)
        font = ImageFont.truetype(fpath, size) if fpath else ImageFont.load_default(size=size)
    txt = text.upper()
    tw = d.textlength(txt, font=font)
    x, y = int(W * 0.05), int(H * 0.08)
    region = np.asarray(im.crop((x, y, int(x + tw), y + size)).convert("RGB")).reshape(-1, 3).mean(0)
    fill = (255, 255, 255)
    stroke = (0, 0, 0)
    d.text((x, y), txt, font=font, fill=fill, stroke_width=max(2, size // 14), stroke_fill=stroke)
    a = accent.lstrip("#")
    d.rectangle(
        (x, y + size + int(size * 0.12), x + int(tw * 0.35), y + size + int(size * 0.2)),
        fill=tuple(int(a[i : i + 2], 16) for i in (0, 2, 4)),
    )
    card.update(
        {
            "contrast_vs_background": contrast(fill, tuple(region)),
            "text_px_at_168x94": round(size * 94 / H, 1),
            "text_width_share": round(tw / W, 2),
        }
    )
    return im, card


@stage(
    "thumbnails",
    reads=["thumbnails", "brand_values"],
    inputs=["work/edl.json", "work/ingest.json", "out/meta.json", TAKE_EDITS],
    outputs=["out/thumbnails.json"],
    tool="ffmpeg",
)
def thumbnails(ctx: Ctx) -> None:
    """Pick the sharpest, best-exposed real frames from the kept footage, add text, score each against fixed rules."""
    T = ctx.profile.section("thumbnails")
    n = int(T["count"])
    if n <= 0:
        write_artifact(ctx.o("thumbnails.json"), "thumbnails", [])
        return
    edl, ing = read_artifact(ctx.w("edl.json"), "edl"), read_artifact(ctx.w("ingest.json"), "ingest")
    off = float(ing.get("offsets", {}).get("main", 0.0))  # master-audio time -> main video file time
    times = []
    for p in edl["pieces"]:
        t = p["src0"] + off + 0.4
        while t < p["src1"] + off - 0.2:
            times.append(t)
            t += max(1.5, edl["runtime"] / 60)
    sc = sorted(frame_scores(ing["main"], times[:200]), key=lambda s: -s["score"])
    picks: list[dict] = []
    for s in sc:
        if all(abs(s["t"] - q["t"]) >= 5 for q in picks):
            picks.append(s)
        if len(picks) == n:
            break
    text = T["text"]
    if text == "auto":
        tt = read_artifact(ctx.w("thumb_text.json"), "thumb_text") if ctx.w("thumb_text.json").exists() else []
        if tt:
            text = tt[0]
        else:  # no model copy: the title, if short enough to read at feed size
            title = (read_artifact(ctx.o("meta.json"), "meta").get("snippet") or {}).get("title", "")
            text = title if len(title.split()) <= int(T["max_words"]) else ""
    words = text.split()[: int(T["max_words"])]
    text = " ".join(words)
    B = ctx.profile.section("brand_values")
    fp = font_path(B.get("font"), B.get("font_dir"))
    cards = []
    for i, s in enumerate(picks, 1):
        raw = ctx.w(f"thumb_src_{i}.png")
        run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                f"{s['t']:.2f}",
                "-i",
                ing["main"],
                "-frames:v",
                "1",
                "-vf",
                f"scale={T['width']}:{T['height']}:force_original_aspect_ratio=increase,crop={T['width']}:{T['height']}",
                raw,
            ]
        )
        im, card = compose(Image.open(raw), text, fp, B.get("accent_color") or "#FFD400")
        dst = ctx.o(f"thumbnail_{i}.jpg")
        im.save(dst, quality=92)
        card.update(file=str(dst), source_t=s["t"], sharpness=s["sharpness"], exposure=s["exposure"])
        card["pass"] = (
            card["words"] <= int(T["max_words"])
            and card.get("contrast_vs_background", 21) >= 3.0
            and card.get("text_px_at_168x94", 99) >= 9
        )
        cards.append(card)
    write_artifact(ctx.o("thumbnails.json"), "thumbnails", cards)
    log(f"thumbnails: {len(cards)} candidates" + (f", text '{text}'" if text else ""))
