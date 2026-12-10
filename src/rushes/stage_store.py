"""The take-level stage store (ADR 0020, addendum to ADR 0005; clean-install finding 28).

Stages whose result depends only on the take and their own key (``@stage(share=True)``: ingest, analyze, transcribe)
keep a copy of what they produced in ``<take>/_rushes/.stages/<stage>/<key>/`` (anchored to the take whatever
``--out`` says; a dot name no profile can take and the GUI never lists), with a ``manifest.json`` naming each file with
its size and SHA-256 and the stage record. A save writes a private temporary folder under a per-stage lock and renames
it into place. A restore, under the same lock (a prune never removes what it copies), accepts only strictly relative
paths that stay inside the run folder and regular files (no links), hashes each file as it copies it into a private
temporary tree and moves the tree into place only when every file matches. Another profile of the same take whose stage key is the same
copies them in instead of re-running: switching profile never re-runs analyze or transcribe unless a key they read
changed. Files are copied, never linked: some writers truncate in place. The newest ``KEEP`` keys per stage stay.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .cache import file_lock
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


class _Hashing:
    """A writable file that hashes what goes through it (one read per file, checked as it is copied)."""

    def __init__(self, f):  # noqa: ANN001
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def write(self, b: bytes) -> int:
        self.h.update(b)
        self.n += len(b)
        return self.f.write(b)


def _copy(src: Path, dst: Path) -> tuple[int, str]:
    """Copy ``src`` to ``dst`` (a new file), returning the size and SHA-256 of what was written."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fi, dst.open("xb") as fo:
        w = _Hashing(fo)
        shutil.copyfileobj(fi, w, 1 << 20)
    shutil.copystat(src, dst)
    return w.n, w.h.hexdigest()


def _safe_rel(rel: object) -> str | None:
    """``rel`` when it is a strictly relative POSIX path with no empty, ``.`` or ``..`` part (else None)."""
    if not isinstance(rel, str) or not rel or "\\" in rel or "\0" in rel or rel.startswith("/"):
        return None
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return None
    return rel


def _inside(base: Path, p: Path) -> bool:
    try:
        return Path(os.path.realpath(p)).is_relative_to(os.path.realpath(base))
    except OSError:
        return False


@contextlib.contextmanager
def _locked(stage_dir: Path) -> Iterator[None]:
    """One holder per stage folder across threads and processes (two profiles of one take may run at once)."""
    with file_lock(stage_dir / ".lock"):
        yield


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
                    if _safe_rel(rel) is None:
                        raise OSError(f"not a run-folder path: {rel!r}")
                    size, sha = _copy(ctx.outdir / rel, tmp / "files" / rel)
                    files.append({"path": rel, "size": size, "sha256": sha})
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
    """Copy a stored result for ``key`` into the run folder; its stage record, or None when there is none or it is not
    exactly what its manifest says (paths, links, sizes, SHA-256). Nothing is written to the run folder unless every
    file checks out."""
    d = entry(ctx, name, key)
    out = Path(ctx.outdir)
    try:
        with _locked(d.parent):
            man = json.loads((d / MANIFEST).read_text())
            if man.get("schema") != SCHEMA or man.get("key") != key or man.get("stage") != name:
                return None
            files = list(man.get("files") or [])
            plan = []
            for f in files:
                rel = _safe_rel(f.get("path"))
                if rel is None or not _inside(out, out / rel):
                    log(f"{name}: the take store's manifest names {f.get('path')!r}, outside the run folder; ignored")
                    return None
                src = d / "files" / rel
                st = os.lstat(src)
                if not stat.S_ISREG(st.st_mode) or not _inside(d / "files", src) or st.st_size != f.get("size"):
                    return None
                plan.append((src, rel, f))
            out.mkdir(parents=True, exist_ok=True)
            tmp = Path(tempfile.mkdtemp(prefix=".store-", dir=out))
            try:
                for src, rel, f in plan:
                    size, sha = _copy(src, tmp / rel)
                    if size != f["size"] or sha != f["sha256"]:
                        log(f"{name}: the take store's copy of {rel} is not the one it kept; running the stage")
                        return None
                for _src, rel, _f in plan:  # every file checked: move them in
                    (out / rel).parent.mkdir(parents=True, exist_ok=True)
                    os.replace(tmp / rel, out / rel)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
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
