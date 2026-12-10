"""The take-level stage store (ADR 0020, addendum to ADR 0005; clean-install finding 28).

Stages whose result depends only on the take and their own key (``@stage(share=True)``: ingest, analyze, transcribe)
keep a copy of what they produced in ``<take>/_rushes/stages/<stage>/<key>/`` (next to the take's rush hash memo), with
a ``manifest.json`` naming the files and the stage record. Another profile of the same take whose stage key is the same
copies them in instead of re-running: switching profile never re-runs analyze or transcribe unless a key they read
changed. Files are copied, never linked: some writers truncate in place. The newest ``KEEP`` keys per stage stay.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .cache import atomic_write
from .util import log

if TYPE_CHECKING:
    from .pipeline import Ctx

SCHEMA = "rushes.stage_store/1"
KEEP = 3
MANIFEST = "manifest.json"
_RECORD_SKIP = ("status", "at", "key", "secs", "inputs", "error", "kind", "fix", "note", "planned_key")


def root(ctx: Ctx) -> Path:
    return Path(ctx.outdir).parent / "stages"


def entry(ctx: Ctx, name: str, key: str) -> Path:
    return root(ctx) / name / key


def save(ctx: Ctx, name: str, key: str, produced: list[str], record: dict[str, Any]) -> None:
    """Keep ``produced`` (run-folder relative files the stage wrote under ``key``) and the stage record."""
    d = entry(ctx, name, key)
    try:
        if (d / MANIFEST).exists():
            return
        tmp = d.with_name(d.name + ".part")
        shutil.rmtree(tmp, ignore_errors=True)
        for rel in produced:
            src = ctx.outdir / rel
            dst = tmp / "files" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        tmp.mkdir(parents=True, exist_ok=True)
        rec = {k: v for k, v in record.items() if k not in _RECORD_SKIP}
        (tmp / MANIFEST).write_text(json.dumps({"schema": SCHEMA, "stage": name, "key": key, "files": produced, "record": rec}))
        shutil.rmtree(d, ignore_errors=True)
        tmp.replace(d)
        _prune(root(ctx) / name)
    except OSError as e:  # the store saves time; it never fails a run
        log(f"{name}: not kept in the take store ({e})")


def restore(ctx: Ctx, name: str, key: str) -> dict | None:
    """Copy a stored result for ``key`` into the run folder; its stage record, or None when there is none."""
    d = entry(ctx, name, key)
    try:
        man = json.loads((d / MANIFEST).read_text())
        if man.get("schema") != SCHEMA or man.get("key") != key:
            return None
        files = list(man.get("files") or [])
        if not all((d / "files" / rel).is_file() for rel in files):
            return None
        for rel in files:
            dst = ctx.outdir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            with atomic_write(dst) as tmp:
                shutil.copy2(d / "files" / rel, tmp)
        (d / MANIFEST).touch()  # most recently used
        return dict(man.get("record") or {})
    except (OSError, ValueError):
        return None


def _prune(stage_dir: Path) -> None:
    keys = sorted(
        (p for p in stage_dir.iterdir() if (p / MANIFEST).exists()), key=lambda p: (p / MANIFEST).stat().st_mtime, reverse=True
    )
    for old in keys[KEEP:]:
        shutil.rmtree(old, ignore_errors=True)
