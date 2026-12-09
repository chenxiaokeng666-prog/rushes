"""Cache keys v2, full rush hashing, atomic writes and the run lock (ADR 0005)."""

from __future__ import annotations

import ast
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .contract import RushesError

_CHUNK = 1 << 20
_SRC: dict[tuple[str, int, int], tuple[str, list[str]]] = {}  # (file, size, mtime_ns) -> (sha, imported modules)


def _origin(module: str) -> Path | None:
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return None
    return Path(spec.origin) if spec and spec.origin and spec.origin.endswith(".py") else None


def _read_source(path: Path, module: str) -> tuple[str, list[str]]:
    st = path.stat()
    k = (str(path), st.st_size, st.st_mtime_ns)
    if k not in _SRC:
        data = path.read_bytes()
        pkg = module if path.name == "__init__.py" else module.rpartition(".")[0]
        names: list[str] = []
        try:
            tree = ast.parse(data)
        except SyntaxError:
            tree = ast.Module(body=[], type_ignores=[])
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = pkg.split(".")
                    parts = parts[: len(parts) - node.level + 1]
                    base = ".".join(parts + ([node.module] if node.module else []))
                names.append(base)
                names += [f"{base}.{a.name}" for a in node.names]
        _SRC[k] = (hashlib.sha256(data).hexdigest(), names)
    return _SRC[k]


def code_fingerprint(module: str) -> str:
    """sha of the module and every module of the same top-level package it imports, transitively."""
    root = module.split(".")[0]
    seen: dict[str, str] = {}
    todo = [module]
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        path = _origin(m)
        if path is None:
            continue
        sha, imports = _read_source(path, m)
        seen[m] = sha
        todo += [n for n in imports if n == root or n.startswith(root + ".")]
        parent = m.rpartition(".")[0]
        if parent:  # importing a.b.c runs a/__init__ and a/b/__init__
            todo.append(parent)
    return hashlib.sha256(json.dumps(sorted(seen.items())).encode()).hexdigest()[:16]


def _blake_file(path: Path) -> str:
    h = hashlib.blake2b(digest_size=32)
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def rush_hash(path: Path, memo: Path) -> str:
    """blake2b-256 of the whole file, memoised in ``memo`` by (path, size, mtime_ns, inode)."""
    path, memo = Path(path), Path(memo)
    st = path.stat()
    ident = [st.st_size, st.st_mtime_ns, st.st_ino]
    table: dict[str, Any] = {}
    if memo.exists():
        try:
            table = json.loads(memo.read_text())
        except (OSError, ValueError):
            table = {}
    hit = table.get(str(path.resolve()))
    if hit and hit.get("id") == ident:
        return hit["hash"]
    digest = _blake_file(path)
    table[str(path.resolve())] = {"id": ident, "hash": digest}
    memo.parent.mkdir(parents=True, exist_ok=True)
    with atomic_write(memo) as tmp:
        tmp.write_text(json.dumps(table, indent=1))
    return digest


def stage_key(
    name: str,
    version: int,
    module: str,
    engine_fp: str | None,
    tool_fp: str | None,
    profile_subset: dict,
    input_fps: list[str],
) -> str:
    blob = {
        "stage": name,
        "version": version,
        "code": code_fingerprint(module),
        "engine": engine_fp,
        "tool": tool_fp,
        "profile": profile_subset,
        "inputs": list(input_fps),
    }
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()[:16]


@contextmanager
def atomic_write(path: Path) -> Iterator[Path]:
    """Yield a temp path next to ``path``; rename it into place only if the block finishes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        if tmp.is_file():
            with open(tmp, "rb") as f:
                os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.is_dir():
            import shutil  # noqa: PLC0415

            shutil.rmtree(tmp, ignore_errors=True)
        else:
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise


class RunLock:
    """Exclusive lock on ``<outdir>/.lock``; a second holder gets ``RushesError("locked")``."""

    def __init__(self, outdir: Path):
        self.path = Path(outdir) / ".lock"
        self._fd: int | None = None

    def __enter__(self) -> RunLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise RushesError(
                "locked",
                f"another rushes run holds {self.path}",
                fix="wait for it to finish; if none is running, delete the .lock file in the run folder",
            ) from None
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode())
        self._fd = fd
        return self

    def __exit__(self, *exc: object) -> None:
        if self._fd is not None:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = None
