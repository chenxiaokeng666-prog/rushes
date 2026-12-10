"""Record which run-folder files each stage reads and writes (ADR 0017, the declaration check).

``sys.addaudithook`` sees every ``open`` (Python file access), ``os.rename`` (also ``os.replace``: atomic writes) and
``subprocess.Popen`` (ffmpeg and other programs: the paths in their arguments). Each access is attributed to the stage
the calling thread runs (``rushes.pipeline.running_stage``). Audit hooks cannot be removed, so the hook is installed
once per process and records only while a ``recording`` block is open.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

_lock = threading.Lock()
_active: dict | None = None  # {"root": str, "acc": {stage: {"read": set, "write": set}}}
_installed = False


def _rel(path: object) -> str | None:
    if _active is None or not isinstance(path, (str, bytes, os.PathLike)):
        return None
    try:
        p = os.path.abspath(os.fsdecode(path))
    except (TypeError, ValueError):
        return None
    root = _active["root"]
    return p[len(root) + 1 :] if p.startswith(root + os.sep) else None


def _note(kind: str, path: object) -> None:
    running_stage = getattr(sys.modules.get("rushes.pipeline"), "running_stage", None)  # never import from a hook
    rel = _rel(path)
    if (
        rel is None
        or running_stage is None
        or (stage := running_stage()) is None
        or ".tmp" in Path(rel).name
        or os.path.isdir(path)
    ):
        return
    with _lock:
        if _active is not None:
            _active["acc"].setdefault(stage, {"read": set(), "write": set()})[kind].add(rel)


def _hook(event: str, args: tuple) -> None:
    if _active is None:
        return
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        if isinstance(path, int):
            return
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)
        )
        _note("write" if writing else "read", path)
    elif event == "os.rename":
        _note("write", args[1])
    elif event == "subprocess.Popen":
        argv = list(args[1] or []) if len(args) > 1 and isinstance(args[1], (list, tuple)) else []
        prev = None
        for a in argv:
            if isinstance(a, (str, os.PathLike)) and _rel(a) is not None:
                # ffmpeg: a path after -i (or an existing file) is read; anything else it is given is written
                _note("read" if prev == "-i" or Path(a).exists() else "write", a)
            prev = a


@contextlib.contextmanager
def recording(root: Path) -> Iterator[dict]:
    """Record accesses under ``root`` while the block runs; yields ``{stage: {"read": [...], "write": [...]}}``."""
    global _active, _installed
    if not _installed:
        sys.addaudithook(_hook)
        _installed = True
    acc: dict = {}
    _active = {"root": os.path.abspath(root), "acc": acc}
    out: dict = {}
    try:
        yield out
    finally:
        _active = None
        out.update({s: {"read": sorted(v["read"]), "write": sorted(v["write"])} for s, v in acc.items()})
