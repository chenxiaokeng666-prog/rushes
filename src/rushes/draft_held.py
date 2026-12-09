"""Files a draft held back from ``out/`` (v0.3 R1, ``rushes.draft``), published by the next full-tier run.

A separate small module on purpose: ``pipeline.run`` calls ``promote_held``, and a stage's code fingerprint follows
every module ``pipeline`` imports, so this file keeps the draft renderer out of every stage key.
"""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

from .artifacts import write_artifact
from .util import log

if TYPE_CHECKING:
    from pathlib import Path

    from .pipeline import Ctx

DIR = "draft"  # <run>/work/draft/: the draft sub-run folder
HELD = "held"  # work/draft/held/: out/ files of shared stages, published by the next full-tier run


def draft_dir(ctx: "Ctx") -> "Path":
    return ctx.outdir / "work" / DIR


def promote_held(ctx: "Ctx") -> list[str]:
    """Publish what the draft held back: each file in ``work/draft/held/`` whose producing stage is still current
    (``state.json``: same key, file unchanged) moves to the same place under ``out/`` with its record; anything stale is
    dropped (its stage re-runs and writes ``out/`` itself). Called by the full tier (``pipeline.run``) under its lock."""
    from .pipeline import _file_id, load_state, state_path  # noqa: PLC0415 - pipeline imports this module

    held = draft_dir(ctx) / HELD
    if not held.is_dir():
        return []
    st = load_state(ctx)
    files, stages = st.setdefault("files", {}), st.get("stages") or {}
    moved = []
    for f in sorted(p for p in held.rglob("*") if p.is_file()):
        rel = f.relative_to(ctx.outdir).as_posix()
        rec = files.pop(rel, None)
        cur = stages.get(rec.get("stage")) if rec else None
        if rec and cur and cur.get("status") == "done" and cur.get("key") == rec.get("key") and rec.get("id") == _file_id(f):
            dst = ctx.outdir / "out" / f.relative_to(held)
            dst.parent.mkdir(parents=True, exist_ok=True)
            f.replace(dst)
            out_rel = dst.relative_to(ctx.outdir).as_posix()
            files[out_rel] = {**rec, "id": _file_id(dst)}
            moved.append(out_rel)
    shutil.rmtree(held, ignore_errors=True)
    write_artifact(state_path(ctx), "state", st)
    if moved:
        log(f"draft: published {', '.join(moved)} (held back by a draft)")
    return moved
