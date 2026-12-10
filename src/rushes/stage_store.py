"""The take-level stage store (ADR 0020, addendum to ADR 0005; clean-install finding 28).

Stages whose result depends only on the take and their own key (``@stage(share=True)``: ingest, analyze, transcribe)
keep a copy of what they produced in ``<take>/_rushes/.stages/<stage>/<key>/`` (anchored to the take whatever
``--out`` says; a dot name no profile can take and the GUI never lists), with a ``manifest.json`` naming each file with
its size and SHA-256 and the stage record. A save writes a private temporary folder under a per-stage lock and renames
it into place; a restore checks every file against the manifest. Another profile of the same take whose stage key is the same
copies them in instead of re-running: switching profile never re-runs analyze or transcribe unless a key they read
changed. Files are copied, never linked: some writers truncate in place. The newest ``KEEP`` keys per stage stay.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .cache import atomic_write
from .util import log

if TYPE_CHECKING:
    from .pipeline import Ctx

SCHEMA = "rushes.stage_store/2"
KEEP = 3
MANIFEST = "manifest.json"
_RECORD_SKIP = ("status", "at", "key", "secs", "inputs", "error", "kind", "fix", "note", "planned_key")


def root(ctx: Ctx) -> Path:
    return Path(ctx.take) / "_rushes" / ".stages"


def entry(ctx: Ctx, name: str, key: str) -> Path:
    return root(ctx) / name / key


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def _locked(stage_dir: Path) -> Iterator[None]:
    """One writer per stage folder across threads and processes (two profiles of one take may run at once)."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    with (stage_dir / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def save(ctx: Ctx, name: str, key: str, produced: list[str], record: dict[str, Any]) -> bool:
    """Keep ``produced`` (run-folder relative files the stage wrote under ``key``) and the stage record. True when the
    store holds the key afterwards (saved now, or already there); False when it could not (never fails a run)."""
    d = entry(ctx, name, key)
    try:
        with _locked(d.parent):
            if (d / MANIFEST).exists():
                return True
            tmp = Path(tempfile.mkdtemp(prefix=f".{key}.part-", dir=d.parent))
            try:
                files = []
                for rel in produced:
                    src, dst = ctx.outdir / rel, tmp / "files" / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    files.append({"path": rel, "size": dst.stat().st_size, "sha256": _sha(dst)})
                rec = {k: v for k, v in record.items() if k not in _RECORD_SKIP}
                man = {"schema": SCHEMA, "stage": name, "key": key, "files": files, "record": rec}
                (tmp / MANIFEST).write_text(json.dumps(man))
                tmp.replace(d)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            _prune(d.parent)
        return True
    except OSError as e:
        log(f"{name}: not kept in the take store ({e})")
        return False


def restore(ctx: Ctx, name: str, key: str) -> dict | None:
    """Copy a stored result for ``key`` into the run folder; its stage record, or None when there is none or a stored
    file is not the one the manifest names (size and SHA-256)."""
    d = entry(ctx, name, key)
    try:
        man = json.loads((d / MANIFEST).read_text())
        if man.get("schema") != SCHEMA or man.get("key") != key:
            return None
        files = list(man.get("files") or [])
        for f in files:
            src = d / "files" / f["path"]
            if not src.is_file() or src.stat().st_size != f["size"] or _sha(src) != f["sha256"]:
                log(f"{name}: the take store's copy of {f['path']} changed since it was kept; running the stage")
                return None
        for f in files:
            dst = ctx.outdir / f["path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            with atomic_write(dst) as tmp:
                shutil.copy2(d / "files" / f["path"], tmp)
        (d / MANIFEST).touch()  # most recently used
        return dict(man.get("record") or {})
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _prune(stage_dir: Path) -> None:
    keys = sorted(
        (p for p in stage_dir.iterdir() if (p / MANIFEST).exists()), key=lambda p: (p / MANIFEST).stat().st_mtime, reverse=True
    )
    for old in keys[KEEP:]:
        shutil.rmtree(old, ignore_errors=True)
