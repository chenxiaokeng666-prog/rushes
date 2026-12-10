"""Versioned JSON artifacts: every decision and deliverable a run writes carries ``"schema": "rushes.<name>/<n>"``
and has a JSON Schema in ``data/schema/artifacts/`` (DESIGN 8.3).

``write_artifact`` stamps the schema and writes atomically; with ``RUSHES_VALIDATE_ARTIFACTS=1`` (set by CI) it also
validates before anything touches the disk. ``read_artifact`` validates and migrates. A run folder is a cache, so an
old artifact without ``schema`` is returned as it is; user-authored files (``edits.json`` v1) are migrated forever
(DESIGN 19).
"""

from __future__ import annotations

import difflib
import functools
import json
import os
from pathlib import Path
from typing import Any

import jsonschema

from .contract import RushesError
from .util import jsave, log

SCHEMA_DIR = Path(__file__).parent / "data" / "schema" / "artifacts"

# Artifacts whose payload is not a JSON object are stored as {"schema": ..., <key>: payload}; reads unwrap them.
WRAP: dict[str, str] = {
    "words": "words",
    "sentences": "sentences",
    "flags": "flags",
    "words_out": "words",
    "titles": "items",
    "thumb_text": "items",
    "thumbnails": "items",
    "shorts": "items",
}
USER_FILES = {
    "edits",
    "signoff",
    "feedback",
}  # authored by people or agents (signoff, feedback: their review): errors are usage errors


def validation_on() -> bool:
    return os.environ.get("RUSHES_VALIDATE_ARTIFACTS") == "1"


def artifact_names() -> list[str]:
    return sorted(p.stem for p in SCHEMA_DIR.glob("*.json"))


@functools.lru_cache(maxsize=None)
def _schema(name: str) -> dict:
    p = SCHEMA_DIR / f"{name}.json"
    if not p.exists():
        raise RushesError("internal", f"unknown artifact {name!r}", fix=f"known artifacts: {', '.join(artifact_names())}")
    return json.loads(p.read_text())


@functools.lru_cache(maxsize=None)
def _validator(name: str) -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator(_schema(name))


def current_version(name: str) -> int:
    return int(_schema(name)["properties"]["schema"]["const"].rpartition("/")[2])


def schema_id(name: str) -> str:
    return _schema(name)["properties"]["schema"]["const"]


def _check(name: str, doc: dict, where: str) -> None:
    errs = sorted(_validator(name).iter_errors(doc), key=lambda e: list(e.absolute_path))
    if errs:
        e = errs[0]
        loc = "/".join(str(x) for x in e.absolute_path) or "(top level)"
        kind = "usage" if name in USER_FILES else "internal"
        fix = (
            f"fix {where} so it matches the rushes.{name} schema"
            if kind == "usage"
            else "report a bug: a stage wrote an artifact that breaks its own schema"
        )
        raise RushesError(kind, f"{where}: {loc}: {e.message} ({len(errs)} problem(s))", fix=fix, file=where)


def _edits_unknown_fields(doc: dict, where: str) -> None:
    """Unknown top-level field names in an edits file are usage errors with a did-you-mean."""
    known = list(_schema("edits")["properties"])
    bad = [k for k in doc if k not in known]
    if not bad:
        return
    hints = []
    for k in bad:
        near = difflib.get_close_matches(k, known, n=1)
        hints.append(f"did you mean '{near[0]}'?" if near else f"known fields: {', '.join(known[1:])}")
    raise RushesError(
        "usage",
        f"{where}: unknown field(s) {', '.join(repr(k) for k in bad)}",
        fix=f"in {where}: " + "; ".join(f"{k!r}: {h}" for k, h in zip(bad, hints)),
        file=where,
    )


def _edits_ranges(doc: dict, where: str) -> None:
    """What a JSON Schema cannot say: ranges that run backwards (types are already checked)."""
    for i, r in enumerate(doc.get("redact") or []):
        if r["t1"] <= r["t0"]:
            raise RushesError("usage", f"{where}: redact/{i}: t1 must be after t0", fix=f"fix {where} so t0 < t1", file=where)
    for i, r in enumerate(doc.get("shorts") or []):
        if r["to"] < r["from"]:
            raise RushesError(
                "usage", f"{where}: shorts/{i}: 'to' is before 'from'", fix=f"fix {where} so from <= to", file=where
            )


def write_artifact(path: Path, name: str, data: Any) -> None:
    """Stamp ``schema``, validate when RUSHES_VALIDATE_ARTIFACTS=1, write atomically."""
    sid = schema_id(name)
    if name in WRAP:
        doc: dict = {"schema": sid, WRAP[name]: data}
    else:
        if not isinstance(data, dict):
            raise RushesError(
                "internal", f"{Path(path).name}: artifact {name!r} must be a JSON object, got {type(data).__name__}"
            )
        doc = {"schema": sid, **{k: v for k, v in data.items() if k != "schema"}}
    if validation_on():
        _check(name, doc, Path(path).name)
    jsave(path, doc)


def _migrate(name: str, doc: dict, ver: int) -> dict:
    """Bring an older version of ``name`` to the current in-memory shape. No artifact has an older version yet."""
    return doc


def _migrate_edits_v1(doc: dict) -> dict:
    out = {"schema": schema_id("edits"), "cut": [], "keep": [], "chapters": [], "redact": [], "overlays": [], "shorts": []}
    out.update({k: v for k, v in doc.items() if k != "schema"})
    return out


def read_artifact(path: Path, name: str) -> Any:
    """Load, check the schema id, migrate older versions, validate. Raises FileNotFoundError when missing."""
    path = Path(path)
    user = name in USER_FILES
    try:
        doc = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise RushesError(
            "usage" if user else "internal",
            f"{path.name}: not valid JSON (line {e.lineno}, column {e.colno}): {e.msg}",
            fix=f"fix the JSON in {path.name}" if user else "delete the run folder file; a re-run rebuilds it",
            file=f"{path.name}:{e.lineno}",
        ) from e
    if name == "edits":
        if not isinstance(doc, dict):
            raise RushesError("usage", f"{path.name}: must be a JSON object", fix="see docs: edits file", file=path.name)
        if "schema" not in doc:
            known = list(_schema("edits")["properties"])
            for k in [k for k in doc if k not in known]:  # v1 files keep loading: warn, then ignore the key
                near = difflib.get_close_matches(k, known, n=1)
                log(f"warning: {path.name}: ignoring unknown field {k!r}" + (f"; did you mean '{near[0]}'?" if near else ""))
                doc = {a: b for a, b in doc.items() if a != k}
            doc = _migrate_edits_v1(doc)  # v0.1 file: cut, keep, chapters only; accepted forever
    elif not (isinstance(doc, dict) and "schema" in doc):
        log(f"note: {path.name} has no schema (written by an older rushes); read as is, a re-run rewrites it")
        return doc
    want = schema_id(name)
    got = str(doc.get("schema"))
    gname, _, gver = got.removeprefix("rushes.").partition("/")
    if gname != name or not gver.isdigit():
        raise RushesError(
            "usage" if user else "internal",
            f"{path.name}: schema {got!r} is not a rushes.{name} artifact",
            fix=f'set "schema" to {want} or remove it',
            file=path.name,
        )
    if int(gver) > current_version(name):
        raise RushesError(
            "usage" if user else "internal",
            f"{path.name}: {got} is newer than this rushes understands ({want})",
            fix="upgrade rushes" if user else "upgrade rushes, or delete the run folder to rebuild it",
            file=path.name,
        )
    if int(gver) < current_version(name):
        doc = _migrate(name, doc, int(gver))
    if name == "edits":
        _edits_unknown_fields(doc, path.name)
    _check(name, doc, path.name)
    if name == "edits":
        _edits_ranges(doc, path.name)
    return doc[WRAP[name]] if name in WRAP else doc


def stale_reason(path: Path) -> str | None:
    """Why a stage output cannot be trusted (unreadable, wrong schema, failed validation), or None. Unknown files pass."""
    path = Path(path)
    if path.suffix != ".json" or path.stem not in artifact_names() or path.stem in USER_FILES:
        return None
    try:
        read_artifact(path, path.stem)
    except RushesError as e:
        return e.message
    except (OSError, ValueError) as e:
        return f"{path.name}: {e}"
    return None
