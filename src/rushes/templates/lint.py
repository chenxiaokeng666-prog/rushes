"""Template lint (DESIGN 10.13 gates, ADR 0008): a template must render offline and move by the cut-the-curve rules.

``lint_template(dir) -> list[str]`` (empty = clean). It fails on:

- any ``http(s)://`` or protocol-relative (``//host``) reference in any text file of the template: templates never
  load from the network (fonts come from the brand folder or the bundled OFL fonts);
- a local reference (``src``, ``href``, ``url()``) that is absolute, climbs out of the folder or names a missing file
  (the engine's ``fonts.css``, ``vars.js`` and ``rushes-motion.js`` are always present);
- a ``font-family`` that is neither ``var(--font...)`` nor a family the template declares with ``@font-face``;
- a missing composition root (``data-composition-id`` with ``data-width``, ``data-height``, ``data-duration``) or a
  missing engine file include;
- eases: arrivals ``power4.out`` (or ``expo.out``), exits ``power4.in``; ``linear``/``none`` anywhere (params.json,
  CSS timing functions, ``ease:``/``easing:`` in scripts, ``cubic-bezier(0,0,1,1)``);
- durations and distances out of bounds: per-part arrival 0.08-0.30 s, exit 0.15-0.45 s, overlap 1-2 frames, travel at
  most 12 % of the frame, blur at most 10 px on text and 20 px on surfaces (18-20 px on a full-frame surface);
- a hold window outside 0 < min <= max <= 60 s, a box outside the frame, an unknown anchor;
- text contrast under 4.5 between ``colors.text`` and ``colors.surface`` (composited over black and over white).

Still templates (``kind = "thumbnail"``, `rushes.thumbs`) have no motion, hold, anchors or exit wrapper: they need
``rushes-thumb.js`` instead of ``rushes-motion.js`` and a ``layout`` block (text box and face target inside the canvas,
``depth`` flat or behind, scrim side left/right/top/bottom); the network, reference, font and contrast rules are the same.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import ENGINE_FILES

ARRIVE_EASES = ("power4.out", "expo.out")
EXIT_EASES = ("power4.in",)
ANCHORS = ("top-left", "top-right", "bottom-left", "bottom-right", "top-center", "bottom-center", "center")
TEXT_SUFFIXES = {".html", ".htm", ".css", ".js", ".mjs", ".json", ".svg", ".txt"}
ARRIVE_S = (0.08, 0.30)
EXIT_S = (0.15, 0.45)
MAX_TRAVEL = 0.12
BLUR_TEXT_MAX = 10.0
BLUR_SURFACE_MAX = 20.0
BLUR_FULL_FRAME = (18.0, 20.0)
MIN_CONTRAST = 4.5
GENERIC_FONTS = {"serif", "sans-serif", "monospace", "cursive", "fantasy", "system-ui"}
STILL_KIND = "thumbnail"  # still templates (rushes.thumbs): no motion, no exit, the still runtime
STILL_ENGINE_FILES = ("fonts.css", "vars.js", "rushes-thumb.js")

_REMOTE = re.compile(r"https?://[^\s\"'<>)]+", re.I)
_NAMESPACE_OK = ("http://www.w3.org/",)  # XML namespaces are identifiers, not fetched
_PROTO_REL = re.compile(r"""(?:\b(?:src|href)\s*=\s*["']|url\(\s*["']?)\s*//[^\s"')]+""", re.I)
_REFS = re.compile(r"""\b(?:src|href)\s*=\s*["']([^"']*)["']|url\(\s*["']?([^"')]+)["']?\s*\)""", re.I)
_LINEAR = [
    (re.compile(r"\b(?:transition|animation)(?:-timing-function)?\s*:[^;{}\"]*?\blinear\b(?!-)", re.I), "CSS timing function"),
    (re.compile(r"\b(?:ease|easing)\s*:\s*[\"'](?:linear|none)[\"']", re.I), "script ease"),
    (re.compile(r"cubic-bezier\(\s*0\s*,\s*0\s*,\s*1\s*,\s*1\s*\)", re.I), "linear cubic-bezier"),
]
_FONT_FAMILY = re.compile(r"font-family\s*:\s*([^;}\"]+)", re.I)
_FONT_FACE = re.compile(r"@font-face\s*{[^}]*?font-family\s*:\s*[\"']?([^;\"'}]+)", re.I)


def lint_template(d: Path) -> list[str]:
    d = Path(d)
    errs: list[str] = []
    html_p, spec_p = d / "index.html", d / "params.json"
    for p in (html_p, spec_p):
        if not p.is_file():
            errs.append(f"{p.name}: missing")
    if errs:
        return errs
    files = sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES)
    texts = {p: p.read_text(errors="replace") for p in files}
    for p, txt in texts.items():
        errs += _remote(p.relative_to(d).as_posix(), txt)
    html = texts[html_p]
    try:
        spec = json.loads(texts[spec_p])
    except ValueError as e:
        spec = e
    still = isinstance(spec, dict) and spec.get("kind") == STILL_KIND
    runtime_assets = tuple(spec.get("runtime_assets") or ()) if isinstance(spec, dict) else ()
    errs += _refs(d, html_p, html, (*STILL_ENGINE_FILES, *runtime_assets) if still else (*ENGINE_FILES, *runtime_assets))
    errs += _fonts(html)
    errs += _root(html, still)
    for p, txt in texts.items():
        if p.suffix.lower() in (".html", ".htm", ".css", ".js", ".mjs"):
            for rx, what in _LINEAR:
                for m in rx.finditer(txt):
                    errs.append(
                        f"{p.name}: linear ease ({what}: {m.group(0).strip()!r}); use power4.out arrivals and power4.in exits"
                    )
    if isinstance(spec, ValueError):
        return [*errs, f"params.json: not valid JSON: {spec}"]
    if still:
        return errs + _still_spec(spec, accent_text=accent_is_text(html))
    errs += _spec(spec if isinstance(spec, dict) else {}, accent_text=accent_is_text(html))
    return errs


_ACCENT_TEXT = re.compile(r"(?<![\w-])color\s*:\s*var\(--accent\b", re.I)


def accent_is_text(html: str) -> bool:
    """True when the template paints text in the accent colour (``color: var(--accent)``)."""
    return bool(_ACCENT_TEXT.search(html))


def _remote(name: str, txt: str) -> list[str]:
    out = []
    for m in _REMOTE.finditer(txt):
        if not m.group(0).lower().startswith(_NAMESPACE_OK):
            out.append(
                f"{name}: remote URL {m.group(0)} (templates never load from the network; bundle the file or use the brand folder)"
            )
    for m in _PROTO_REL.finditer(txt):
        out.append(f"{name}: remote URL {m.group(0).strip()} (protocol-relative)")
    return out


def _refs(d: Path, html_p: Path, html: str, engine_files: tuple[str, ...] = ENGINE_FILES) -> list[str]:
    out = []
    for m in _REFS.finditer(html):
        ref = (m.group(1) if m.group(1) is not None else m.group(2) or "").strip()
        if not ref or ref.startswith(("data:", "#")) or _REMOTE.match(ref) or ref.startswith("//"):
            continue  # remote ones are reported by _remote
        path = ref.split("#")[0].split("?")[0]
        if path.startswith("/") or re.match(r"^[a-z]:", path, re.I) or ".." in Path(path).parts:
            out.append(f"{html_p.name}: reference {ref!r} must stay inside the template folder")
        elif path not in engine_files and not path.startswith("fonts/") and not (d / path).is_file():
            out.append(f"{html_p.name}: reference {ref!r} names a missing file")
    for f in engine_files:
        if f not in html:
            out.append(f"{html_p.name}: must include {f} (written by the engine)")
    return out


def _fonts(html: str) -> list[str]:
    declared = {m.group(1).strip().lower() for m in _FONT_FACE.finditer(html)}
    out = []
    for m in _FONT_FAMILY.finditer(html):
        first = m.group(1).split(",")[0].strip().strip("\"'")
        if first.lower().startswith("var(--font") or first.lower() in declared or first.lower() in GENERIC_FONTS:
            continue
        out.append(f"index.html: font-family {first!r} is not loaded (use var(--font) or declare it with @font-face)")
    return out


def _root(html: str, still: bool = False) -> list[str]:
    m = re.search(r"<[^>]*\bdata-composition-id\s*=\s*[\"'][^\"']+[\"'][^>]*>", html)
    if not m:
        return ["index.html: no composition root (an element with data-composition-id)"]
    errs = [
        f"index.html: composition root lacks {a}" for a in ("data-width", "data-height", "data-duration") if a not in m.group(0)
    ]
    if not still and not re.search(r"<[^>]*\bdata-exit\b[^>]*>", html):  # a still has no exit
        errs.append("index.html: no exit wrapper (data-exit): the parts must leave as one group")
    return errs


def _still_spec(spec: dict, accent_text: bool = False) -> list[str]:
    """A still (thumbnail) template: no motion, hold or anchors; a ``layout`` of shares of the canvas instead."""
    errs = [f"params.json: missing {k!r}" for k in ("kind", "params", "layout", "colors") if k not in spec]
    if errs:
        return errs
    for name, sch in (spec.get("params") or {}).items():
        dv = sch.get("default") if isinstance(sch, dict) else None
        if not isinstance(dv, str):
            errs.append(f"params.json: params.{name} needs a string default")
        elif "://" in dv:
            errs.append(f"params.json: params.{name} default {dv!r} must not carry a URL scheme")
    lay = spec.get("layout") or {}
    tb = lay.get("text")
    if not isinstance(tb, dict):
        errs.append("params.json: layout.text (the headline box) is missing")
    else:
        for k in ("x", "y", "w", "h"):
            _within(errs, f"layout.text.{k}", tb.get(k), 0.0, 1.0)
        _within(errs, "layout.text.max_size", tb.get("max_size", 0.14), 0.02, 0.4)
        if isinstance(tb.get("x"), (int, float)) and isinstance(tb.get("w"), (int, float)) and tb["x"] + tb["w"] > 1.0001:
            errs.append("params.json: layout.text runs off the canvas")
    for k in ("cx", "cy", "h"):
        _within(errs, f"layout.face.{k}", (lay.get("face") or {}).get(k, 0.5), 0.0, 1.0)
    if lay.get("depth", "flat") not in ("flat", "behind"):
        errs.append(f"params.json: layout.depth {lay.get('depth')!r} must be flat or behind")
    if lay.get("panel"):
        if lay["panel"].get("side") not in ("left", "right", "top", "bottom"):
            errs.append("params.json: layout.panel.side must be left, right, top or bottom")
    errs += _contrast(spec.get("colors") or {}, accent_text)
    return errs


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _within(errs: list[str], where: str, v: Any, lo: float, hi: float, unit: str = "") -> None:
    x = _num(v)
    if x is None or not lo <= x <= hi:
        errs.append(f"params.json: {where} = {v!r} is outside {lo}..{hi}{unit}")


def _spec(spec: dict, accent_text: bool = False) -> list[str]:
    errs: list[str] = []
    for k in ("kind", "params", "box", "anchors", "hold", "colors", "motion"):
        if k not in spec:
            errs.append(f"params.json: missing {k!r}")
    if errs:
        return errs
    for name, sch in (spec.get("params") or {}).items():
        dv = sch.get("default") if isinstance(sch, dict) else None
        if not isinstance(dv, str):
            errs.append(f"params.json: params.{name} needs a string default")
        elif "://" in dv:
            errs.append(f"params.json: params.{name} default {dv!r} must not carry a URL scheme")
    box = spec.get("box") or {}
    for k in ("w", "h"):
        _within(errs, f"box.{k}", box.get(k), 0.01, 1.0)
    for a in spec.get("anchors") or []:
        if a not in ANCHORS:
            errs.append(f"params.json: unknown anchor {a!r} (known: {', '.join(ANCHORS)})")
    if not spec.get("anchors"):
        errs.append("params.json: anchors must list at least one placement")
    hold = spec.get("hold") or {}
    lo, hi = _num(hold.get("min")), _num(hold.get("max"))
    if lo is None or hi is None or not 0 < lo <= hi <= 60:
        errs.append(f"params.json: hold {hold!r} must satisfy 0 < min <= max <= 60 s")
    errs += _motion(spec.get("motion") or {}, box)
    errs += _contrast(spec.get("colors") or {}, accent_text)
    return errs


def _motion(m: dict, box: dict) -> list[str]:
    errs: list[str] = []
    arrive, exit_, weights, blur = (m.get(k) or {} for k in ("arrive", "exit", "weights", "blur"))
    ea, ee = str(arrive.get("ease", "")), str(exit_.get("ease", ""))
    if ea not in ARRIVE_EASES:
        errs.append(f"params.json: motion.arrive.ease {ea!r}: arrivals use power4.out (or expo.out); never linear or .inOut")
    if ee not in EXIT_EASES:
        errs.append(f"params.json: motion.exit.ease {ee!r}: exits mirror the arrival with power4.in; never linear")
    if arrive.get("from", "below") not in ("below", "above"):
        errs.append(f"params.json: motion.arrive.from {arrive.get('from')!r} must be below or above (one direction)")
    ov = arrive.get("overlap_frames", 1)
    if not (isinstance(ov, int) and not isinstance(ov, bool) and 1 <= ov <= 2):
        errs.append(f"params.json: motion.arrive.overlap_frames = {ov!r} must be 1 or 2 (overlap, don't queue)")
    _within(errs, "motion.arrive.delay", arrive.get("delay", 0.0), 0.0, 1.0, " s")
    _within(errs, "motion.exit.duration", exit_.get("duration"), *EXIT_S, " s")
    if not weights:
        errs.append("params.json: motion.weights is empty")
    for name, w in weights.items():
        if name not in ("heavy", "normal", "light"):
            errs.append(f"params.json: motion.weights.{name}: weights are heavy, normal and light")
            continue
        _within(errs, f"motion.weights.{name}.duration", (w or {}).get("duration"), *ARRIVE_S, " s")
        t = _num((w or {}).get("travel"))
        if t is None or not 0 < t <= MAX_TRAVEL:
            errs.append(
                f"params.json: motion.weights.{name}.travel = {(w or {}).get('travel')!r}: partial travel, at most 12 % of the frame"
            )
    _within(errs, "motion.blur.text", blur.get("text"), 0.0, BLUR_TEXT_MAX, " px")
    full = (_num(box.get("w")) or 0) >= 0.95 and (_num(box.get("h")) or 0) >= 0.95
    _within(errs, "motion.blur.surface", blur.get("surface"), *(BLUR_FULL_FRAME if full else (0.0, BLUR_SURFACE_MAX)), " px")
    return errs


def _rgba(s: str) -> tuple[float, float, float, float] | None:
    m = re.fullmatch(r"#([0-9a-fA-F]{6})([0-9a-fA-F]{2})?", str(s or ""))
    if not m:
        return None
    h = m.group(1)
    a = int(m.group(2), 16) / 255 if m.group(2) else 1.0
    return int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255, a


def _lum(rgb: tuple[float, float, float]) -> float:
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast_ratio(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def surface_contrast(fg: str, surface: str) -> float | None:
    """Worst contrast of colour ``fg`` on ``surface`` composited over black and over white (None if unparsable)."""
    a, surf = _rgba(fg), _rgba(surface)
    if a is None or surf is None:
        return None
    return min(
        contrast_ratio(a[:3], tuple(surf[3] * s + (1 - surf[3]) * bg for s in surf[:3]))  # type: ignore[arg-type]
        for bg in (0.0, 1.0)
    )


def _contrast(colors: dict, accent_text: bool = False) -> list[str]:
    if any(_rgba(colors.get(k, "")) is None for k in ("text", "surface", "accent")):
        return ["params.json: colors.text, colors.surface and colors.accent must be #rrggbb (the surface may add an alpha byte)"]
    errs = []
    for k in ("text", "accent") if accent_text else ("text",):
        worst = surface_contrast(colors[k], colors["surface"]) or 0.0
        if worst < MIN_CONTRAST:
            errs.append(f"params.json: {k} contrast {worst:.2f} against the surface is under {MIN_CONTRAST}")
    return errs
