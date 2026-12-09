"""The ``thumbnails`` port (DESIGN 8.6 ``thumbnail_render``, ADR 0008, 0010): a template and a scene in, a still out.

``ThumbReq(template, scene, assets, width, height)`` -> ``ThumbRes(png, mask)``. ``scene`` comes from
`rushes.thumbs.layout.build` (where the real frame, the cut-out, the callout card and every word go); ``assets`` maps
the scene's file names (``bg.png``, ``subject.png``, ``callout.png``) to files. ``png`` is the RGB candidate at
``width x height``; ``mask`` the mask pass (each letter of the headline in its code colour, see
`rushes.thumbs.layout`), which `decode_words` turns into word boxes and glyph masks for the scorecard.

The port family is ``thumbnails`` so the profile picks the engine with ``thumbnails.engine``. Engines, in ``auto``
order:

- ``thumbnails/hyperframes-still`` (Apache-2.0): the template's HTML rendered by the pinned, telemetry-free
  HyperFrames install (`rushes.tools`) as a two-frame PNG sequence: frame 1 the candidate, frame 2 the mask pass.
- ``thumbnails/pillow`` (HPND): the same scene drawn with Pillow (no browser): always available, the fallback.
- ``thumbnails/playwright``: registered as **not implemented**. HyperFrames already drives its own pinned
  headless Chrome offline with network access blocked; a second browser stack would add nothing for still frames.
  Selecting it reports ``unavailable`` and says so.

``fake_engine()`` (not registered) fills flat colours and draws the mask, for tests. No engine generates, restores,
relights or upscales anything: they composite the files they are given.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .. import tools
from ..templates import FONTS_DIR, RUNTIME_DIR
from ..thumbs.layout import decode_words, draw_mask, draw_text, hex_rgba
from ..thumbs.score import plain
from .graphics import _font_css
from .ports import EngineCtx, EngineError, FnEngine, Manifest, Port

THUMB_RUNTIME = "rushes-thumb.js"
THUMB_ENGINE_FILES = ("fonts.css", "vars.js", THUMB_RUNTIME)
BUNDLED_BOLD = FONTS_DIR / "Inter-700.woff2"

__all__ = ["THUMBS", "ThumbReq", "ThumbRes", "decode_words", "fake_engine", "font_file"]


@dataclass(frozen=True)
class ThumbReq:
    template: Path
    scene: dict = field(hash=False)
    assets: dict = field(hash=False)
    width: int
    height: int
    font_family: str = ""
    font_dir: str = ""


@dataclass(frozen=True)
class ThumbRes:
    png: Path
    mask: Path


THUMBS: Port[ThumbReq, ThumbRes] = Port("thumbnails")


def font_file(family: str = "", font_dir: str = "") -> str:
    """The bold font file both engines use: the brand's (``font_dir``, a bold face first) when a family is given, else
    the bundled OFL Inter Bold."""
    fd = Path(font_dir) if font_dir else None
    if family and fd and fd.is_dir():
        fs = sorted(p for p in fd.iterdir() if p.suffix.lower() in (".ttf", ".otf", ".woff2", ".woff"))
        bold = [p for p in fs if re.search(r"bold|black|heavy|700|800|900", p.stem, re.I)]
        if bold or fs:
            return str((bold or fs)[0])
    return str(BUNDLED_BOLD)


# ------------------------------------------------------------------------------------------------- pillow
def _panel(img: Image.Image, panel: dict | None, color: str) -> None:
    if not panel:
        return
    W, H = img.size
    r, g, b, a = hex_rgba(color)
    side = panel.get("side", "left")
    n = W if side in ("left", "right") else H
    t = np.arange(n) / n
    if side in ("right", "bottom"):
        t = t[::-1]
    p0, p1 = float(panel.get("from", 0.4)), float(panel.get("to", 0.65))
    ramp = np.clip((p1 - t) / max(1e-6, p1 - p0), 0.0, 1.0) * a
    al = np.tile(ramp, (H, 1)) if side in ("left", "right") else np.tile(ramp[:, None], (1, W))
    over = Image.new("RGBA", (W, H), (r, g, b, 0))
    over.putalpha(Image.fromarray(al.astype(np.uint8), "L"))
    img.alpha_composite(over)


def _callout(img: Image.Image, c: dict | None, assets: dict, accent: str) -> None:
    if not c:
        return
    W, H = img.size
    x, y, w, h = c["x"], c["y"], c["w"], c["h"]
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    k = max(2, round(H / 90))
    ImageDraw.Draw(shadow).rectangle((x + k, y + 2 * k, x + w + k, y + h + 2 * k), fill=(0, 0, 0, 150))
    img.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(2 * k)))
    bw = max(2, round(H / 160))
    ImageDraw.Draw(img).rectangle((x - bw, y - bw, x + w + bw - 1, y + h + bw - 1), fill=hex_rgba(accent))
    img.paste(Image.open(assets[c["src"]]).convert("RGBA").resize((w, h)), (x, y))


def render_pillow(req: ThumbReq, out: Path) -> Path:
    sc = req.scene
    font = font_file(req.font_family, req.font_dir)
    img = Image.open(req.assets[sc["background"]]).convert("RGBA").resize((req.width, req.height))
    _panel(img, sc.get("panel"), sc["colors"]["surface"])
    _callout(img, sc.get("callout"), req.assets, sc["colors"]["accent"])
    sub = Image.open(req.assets[sc["subject"]]).convert("RGBA") if sc.get("subject") else None
    if sub is not None and sc.get("depth") != "behind":
        img.alpha_composite(sub)
    draw_text(img, sc, font)
    if sub is not None and sc.get("depth") == "behind":
        img.alpha_composite(sub)
    img.convert("RGB").save(out)
    return out


@THUMBS.engine("thumbnails/hyperframes-still", licence="Apache-2.0", backends=("cpu",), params={}, mem_gb=1.0,
               version=f"hyperframes-{tools.HYPERFRAMES_PIN}+chrome-{tools.CHROME_PIN}")  # fmt: skip
def hyperframes_still(req: ThumbReq, ctx: EngineCtx) -> ThumbRes:
    st = tools.hyperframes_status()
    if not st["ok"]:
        raise EngineError("unavailable", f"HyperFrames: {st['reason']}", fix="rushes tools install hyperframes")
    d = Path(st["dir"])
    project = ctx.scratch / "project"
    prepare_project(req, project)
    frames = ctx.scratch / "frames"
    cmd = [str(st["node"]), str(tools.hyperframes_bin(d)), "render", str(project), "--format", "png-sequence"]
    cmd += ["--fps", "1", "--output", str(frames), "--workers", "1", "--quiet", "--no-browser-gpu"]
    bad = [a for a in cmd if "@latest" in a or a in tools.FORBIDDEN]
    if bad:
        raise EngineError("failed", f"refusing an unpinned or uploading HyperFrames command: {bad}")
    try:
        r = subprocess.run(cmd, cwd=str(project), env=tools.hyperframes_env(d), capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired as e:
        raise EngineError("failed", f"HyperFrames still timed out after {e.timeout:.0f} s") from e
    pngs = sorted(frames.glob("*.png")) if frames.is_dir() else []
    if r.returncode != 0 or len(pngs) < 2:
        tail = (r.stderr or r.stdout or "").strip()[-1200:]
        raise EngineError("failed", f"HyperFrames still failed (exit {r.returncode}, {len(pngs)} frames): {tail}")
    out, mask = ctx.scratch / "thumb.png", ctx.scratch / "mask.png"
    im = Image.open(pngs[0]).convert("RGBA")
    if im.size != (req.width, req.height):
        raise EngineError("failed", f"HyperFrames still is {im.size[0]}x{im.size[1]}, expected {req.width}x{req.height}")
    flat = Image.new("RGBA", im.size, (0, 0, 0, 255))
    flat.alpha_composite(im)
    flat.convert("RGB").save(out)
    shutil.copyfile(pngs[1], mask)
    return ThumbRes(out, mask)


@hyperframes_still.prober
def _hf_probe(backend: str) -> bool:
    return backend == "cpu" and bool(tools.hyperframes_status()["ok"])


def prepare_project(req: ThumbReq, dst: Path) -> None:
    """The template folder plus fonts.css, vars.js (the scene), the still runtime and the canvas files."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(req.template, dst)
    (dst / "fonts.css").write_text(_font_css({"font_family": req.font_family, "font_dir": req.font_dir}, dst))
    js = json.dumps(plain(req.scene), ensure_ascii=True).replace("</", "<\\/")
    (dst / "vars.js").write_text(f"window.RUSHES_VARS = {js};\n")
    shutil.copyfile(RUNTIME_DIR / THUMB_RUNTIME, dst / THUMB_RUNTIME)
    for name, src in req.assets.items():
        shutil.copyfile(src, dst / name)
    html = (dst / "index.html").read_text()
    m = re.search(r"<[^>]*\bdata-composition-id\s*=[^>]*>", html)
    if not m:
        raise EngineError("bad_input", f"{req.template}: no composition root", fix="run the template lint")
    root = m.group(0)
    for attr, val in (("data-width", req.width), ("data-height", req.height), ("data-duration", "2")):
        root = re.sub(rf'{attr}\s*=\s*"[^"]*"', f'{attr}="{val}"', root)
    (dst / "index.html").write_text(html[: m.start()] + root + html[m.end() :])


@THUMBS.engine("thumbnails/pillow", licence="HPND", backends=("cpu",), params={}, mem_gb=0.3)
def pillow(req: ThumbReq, ctx: EngineCtx) -> ThumbRes:
    out = render_pillow(req, ctx.scratch / "thumb.png")
    mask = ctx.scratch / "mask.png"
    draw_mask(req.scene, font_file(req.font_family, req.font_dir)).save(mask)
    return ThumbRes(out, mask)


@THUMBS.engine("thumbnails/playwright", licence="Apache-2.0", backends=("cpu",), params={}, mem_gb=1.0)
def playwright(req: ThumbReq, ctx: EngineCtx) -> ThumbRes:
    raise EngineError(
        "unavailable",
        "thumbnails/playwright is not implemented: HyperFrames' pinned headless Chrome renders the same HTML offline",
        fix="use thumbnails.engine = auto (hyperframes-still, else pillow)",
    )


@playwright.prober
def _pw_probe(backend: str) -> bool:
    return False


# ------------------------------------------------------------------------------------------------- fake
def fake_engine(id: str = "thumbnails/fake") -> FnEngine:  # noqa: A002
    """A weightless engine for tests: the background, the subject on top, the mask pass. Not registered."""

    def run(req: ThumbReq, ctx: EngineCtx) -> ThumbRes:
        img = Image.open(req.assets[req.scene["background"]]).convert("RGBA")
        if req.scene.get("subject"):
            img.alpha_composite(Image.open(req.assets[req.scene["subject"]]).convert("RGBA"))
        out, mask = ctx.scratch / "thumb.png", ctx.scratch / "mask.png"
        img.convert("RGB").save(out)
        draw_mask(req.scene, font_file(req.font_family, req.font_dir)).save(mask)
        return ThumbRes(out, mask)

    m = Manifest(id=id, family="thumbnails", version="1", licence="MIT", isolation="inproc", backends=("cpu",),
                 params_schema={"type": "object", "additionalProperties": False, "properties": {}}, mem_gb=0.1)  # fmt: skip
    return FnEngine(m, run)
