"""Cache keys v2, full rush hashing, atomic writes and the run lock (ADR 0005)."""

from __future__ import annotations

import ast
import contextlib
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

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
    import msvcrt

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


def fingerprint_modules(module: str) -> dict[str, str]:
    """module name -> source sha for ``module`` and every same-package module it imports, transitively."""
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
    return seen


def code_fingerprint(module: str) -> str:
    """sha of the module and every module of the same top-level package it imports, transitively."""
    return hashlib.sha256(json.dumps(sorted(fingerprint_modules(module).items())).encode()).hexdigest()[:16]


def _blake_file(path: Path) -> str:
    h = hashlib.blake2b(digest_size=32)
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def hashes_memo(outdir: Path) -> Path:
    """Where full rush hashes are memoised for a run folder: ``<take>/_rushes/hashes.json``, shared by its profiles."""
    return Path(outdir).parent / "hashes.json"


def rush_hashes(paths: list[Path], memo: Path) -> list[str]:
    """Full-file hashes for ``paths``; the memo is read once and rewritten once, only if something changed."""
    memo = Path(memo)
    table: dict[str, Any] = {}
    if memo.exists():
        try:
            table = json.loads(memo.read_text())
        except (OSError, ValueError):
            table = {}
    out, dirty = [], False
    for path in map(Path, paths):
        st = path.stat()
        ident = [st.st_size, st.st_mtime_ns, st.st_ino]
        k = str(path.resolve())
        hit = table.get(k)
        if hit and hit.get("id") == ident:
            out.append(hit["hash"])
            continue
        digest = _blake_file(path)
        table[k] = {"id": ident, "hash": digest}
        out.append(digest)
        dirty = True
    if dirty:
        with atomic_write(memo) as tmp:
            tmp.write_text(json.dumps(table, indent=1))
    return out


def rush_hash(path: Path, memo: Path) -> str:
    """blake2b-256 of the whole file, memoised in ``memo`` by (path, size, mtime_ns, inode)."""
    return rush_hashes([Path(path)], memo)[0]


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


def _fsync_dir(d: Path) -> None:
    if os.name != "posix":
        return
    with contextlib.suppress(OSError):
        fd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@contextmanager
def atomic_write(path: Path) -> Iterator[Path]:
    """Yield a temp path next to ``path``; rename it into place only if the block finishes.

    The result keeps the existing file's mode, or 0o666 & ~umask for a new one (mkstemp alone would make it 0600).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        if path.exists():
            mode = path.stat().st_mode & 0o7777
        else:
            umask = os.umask(0)
            os.umask(umask)
            mode = 0o666 & ~umask
        if tmp.is_file():
            os.chmod(tmp, mode)
            with open(tmp, "r+b") as f:
                os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        if tmp.is_dir():
            import shutil  # noqa: PLC0415

            shutil.rmtree(tmp, ignore_errors=True)
        else:
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise


class RunLock:
    """Advisory exclusive lock on ``<outdir>/.lock``; a second holder gets ``RushesError("locked")``."""

    def __init__(self, outdir: Path):
        self.path = Path(outdir) / ".lock"
        self._fd: int | None = None

    def _holder(self) -> str:
        try:
            with open(self.path, "rb") as f:
                f.seek(1)  # byte 0 is the Windows lock region
                return f.read().decode(errors="replace").strip() or "unknown"
        except OSError:
            return "unknown"

    def __enter__(self) -> RunLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            os.close(fd)
            raise RushesError(
                "locked",
                f"another rushes run (pid {self._holder()}) holds {self.path.parent}",
                fix="wait for that run to finish; the lock frees itself when the process exits",
            ) from None
        os.ftruncate(fd, 1)
        os.lseek(fd, 1, 0)
        os.write(fd, str(os.getpid()).encode())
        self._fd = fd
        return self

    def __exit__(self, *exc: object) -> None:
        if self._fd is not None:
            if fcntl is not None:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            else:
                os.lseek(self._fd, 0, 0)
                msvcrt.locking(self._fd, msvcrt.LK_UNLCK, 1)
            os.close(self._fd)
            self._fd = None


class EditsLock:
    """The take's ``edits.json`` is shared by every profile (each with its own run folder and ``RunLock``), so it has
    its own lock, ``<take>/.edits.lock``: a run of any profile holds it shared for as long as it runs, and
    ``rushes feedback apply`` holds it exclusively while it reads and rewrites edits.json. Two applies cannot
    interleave, and apply never rewrites edits.json under a running stage; runs of several profiles still run
    together. Non-blocking: a conflict is ``RushesError("locked")``. A take folder where the lock file cannot be
    created (read-only) is not locked (edits.json cannot be written there either). On Windows only the exclusive
    side locks (msvcrt has no shared locks)."""

    def __init__(self, take: Path, *, shared: bool):
        self.path = Path(take) / ".edits.lock"
        self.shared = shared
        self._fd: int | None = None

    def __enter__(self) -> EditsLock:
        if fcntl is None and self.shared:
            return self
        try:
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        except OSError:
            return self
        try:
            if fcntl is not None:
                fcntl.flock(fd, (fcntl.LOCK_SH if self.shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            else:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            os.close(fd)
            doing = "feedback is being applied to" if self.shared else "a run of this take is using"
            raise RushesError(
                "locked",
                f"{doing} {self.path.parent / 'edits.json'}",
                fix="wait for it to finish (any profile of the take), then try again",
            ) from None
        self._fd = fd
        return self

    def __exit__(self, *exc: object) -> None:
        if self._fd is not None:
            if fcntl is not None:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            else:
                os.lseek(self._fd, 0, 0)
                msvcrt.locking(self._fd, msvcrt.LK_UNLCK, 1)
            os.close(self._fd)
            self._fd = None
