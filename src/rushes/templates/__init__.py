"""Graphics templates (DESIGN 10.13, ADR 0008): Rushes-owned HTML files with a small parameter schema.

A template is a folder ``<kind>/<style>`` holding ``index.html`` and ``params.json``. Built-ins live in
``rushes/data/templates`` (``lower-third/clean``, ``link-card/clean``, ``chapter-card/clean``, ``end-card/clean``); a
folder given in ``extra`` (a brand's own templates) shadows a built-in of the same name.

``params.json``:

- ``kind``, ``name``, ``licence``, ``description``;
- ``params``: name -> JSON Schema (with a neutral ``default``): the text the template shows;
- ``box``: ``{w, h}``, the clip's size as a share of the frame; ``anchors``: preferred corners, best first
  (``top-left``, ``top-right``, ``bottom-left``, ``bottom-right``, ``top-center``, ``bottom-center``, ``center``);
- ``hold``: ``{min, max}`` seconds a cue of this template may last;
- ``colors``: ``text``, ``surface``, ``accent`` (CSS hex, the surface may carry an alpha byte);
- ``motion``: the cut-the-curve block the motion runtime reads (``_runtime/rushes-motion.js``) and the lint checks:
  ``arrive`` (``ease``, ``from``, ``overlap_frames``, ``delay``), ``exit`` (``ease``, ``duration``), ``weights``
  (``heavy`` / ``normal`` / ``light``: ``travel`` as a share of the frame height, ``duration`` s) and ``blur``
  (peak px at 1080 lines: ``text``, ``surface``).

``index.html`` loads three files the engine writes next to it: ``fonts.css`` (bundled OFL fonts or the brand's),
``vars.js`` (``window.RUSHES_VARS``) and ``rushes-motion.js``; elements with ``data-var`` show a parameter and
elements with ``data-part="heavy|normal|light"`` arrive in document order.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import jsonschema

from ..contract import RushesError

DATA = Path(__file__).resolve().parent.parent / "data"
BUILTIN_DIR = DATA / "templates"
RUNTIME_DIR = BUILTIN_DIR / "_runtime"
FONTS_DIR = DATA / "fonts"  # bundled OFL fonts (Inter 400/700, OFL-inter.txt)
ENGINE_FILES = ("fonts.css", "vars.js", "rushes-motion.js")  # written next to index.html by the engine
KINDS = ("lower-third", "link-card", "chapter-card", "end-card", "source-card", "subscribe")


def resolve(name: str, extra: Iterable[Path | str] = ()) -> Path:
    """The folder of template ``name`` (``<kind>/<style>``): the first of ``extra`` that has it, else the built-in."""
    parts = name.strip("/").split("/")
    if len(parts) != 2 or not all(parts) or parts[0].startswith("_") or ".." in parts:
        raise RushesError("profile_invalid", f"template {name!r} is not <kind>/<style>", fix="e.g. lower-third/clean")
    for base in [*(Path(e) for e in extra if e), BUILTIN_DIR]:
        d = base / parts[0] / parts[1]
        if (d / "index.html").is_file() and (d / "params.json").is_file():
            return d
    known = sorted(
        f"{k.name}/{s.name}" for k in BUILTIN_DIR.iterdir() if k.is_dir() and not k.name.startswith("_") for s in k.iterdir()
    )
    raise RushesError("profile_invalid", f"no graphics template {name!r}", fix=f"built-in templates: {', '.join(known)}")


def load_spec(d: Path) -> dict[str, Any]:
    """The template's ``params.json``."""
    try:
        spec = json.loads((Path(d) / "params.json").read_text())
    except (OSError, ValueError) as e:
        raise RushesError("stage_failed", f"{d}: params.json unreadable: {e}", fix="run the template lint") from e
    if not isinstance(spec, dict):
        raise RushesError("stage_failed", f"{d}: params.json must be a JSON object", fix="run the template lint")
    return spec


def param_schema(spec: dict) -> dict:
    return {"type": "object", "properties": dict(spec.get("params") or {}), "additionalProperties": True}


def fill_params(spec: dict, given: dict) -> dict[str, Any]:
    """The template's defaults overlaid with ``given``, checked against its parameter schema."""
    props = spec.get("params") or {}
    out = {k: v.get("default", "") for k, v in props.items() if isinstance(v, dict)}
    out.update({k: v for k, v in given.items() if v is not None})
    errs = sorted(jsonschema.Draft202012Validator(param_schema(spec)).iter_errors(out), key=str)
    if errs:
        e = errs[0]
        where = ".".join(str(x) for x in e.absolute_path)
        raise RushesError("stage_failed", f"{spec.get('name')}: parameter {where}: {e.message}", fix="shorten or fix the text")
    return out
