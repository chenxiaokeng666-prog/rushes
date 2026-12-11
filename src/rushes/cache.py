"""Cache keys v2, full rush hashing, atomic writes and the run lock (ADR 0005)."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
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
# These modules control runtime resource use and diagnostics only. Their callers are still fingerprinted, but changing
# pool sizing or sampling must not invalidate cached media whose bytes are independent of those choices.
_CODE_FINGERPRINT_EXCLUDE = frozenset({"rushes.compute", "rushes.utilization"})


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
        todo += [n for n in imports if (n == root or n.startswith(root + ".")) and n not in _CODE_FINGERPRINT_EXCLUDE]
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


_MEMO_LOCK = threading.Lock()  # stages running at once (ADR 0020) share the take's memo: one reader-writer at a time


def rush_hashes(paths: list[Path], memo: Path) -> list[str]:
    """Full-file hashes for ``paths``; the memo is read once and rewritten once, only if something changed."""
    with _MEMO_LOCK:
        return _rush_hashes(paths, Path(memo))


def _rush_hashes(paths: list[Path], memo: Path) -> list[str]:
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


_UMASK_LOCK = threading.Lock()


def _replace(tmp: Path, path: Path, *, attempts: int = 12) -> None:
    """``os.replace`` that rides out a reader holding ``path`` open on Windows.

    Windows refuses to replace a file another handle has open ("Access is denied") until that handle closes; readers
    of state and progress files hold them only for a moment, so retry with a short backoff (about 2 s in all).
    Elsewhere, and for any other error, this is ``os.replace``.
    """
    delay = 0.005
    for i in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if sys.platform != "win32" or i == attempts - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.4)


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
            with _UMASK_LOCK:  # os.umask is process-wide: read it while no other thread can see the 0 (ADR 0020)
                umask = os.umask(0)
                os.umask(umask)
            mode = 0o666 & ~umask
        if tmp.is_file():
            os.chmod(tmp, mode)
            with open(tmp, "r+b") as f:
                os.fsync(f.fileno())
        _replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        if tmp.is_dir():
            import shutil  # noqa: PLC0415

            shutil.rmtree(tmp, ignore_errors=True)
        else:
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise


@contextlib.contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """A blocking exclusive lock on ``path`` (created), across threads and processes; fcntl on POSIX, msvcrt on
    Windows (byte 0, retried: msvcrt's blocking mode gives up after ten seconds)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        else:
            while True:
                try:
                    msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    continue
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
            else:
                os.lseek(fd, 0, 0)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    finally:
        os.close(fd)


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


def _try_lock(fd: int) -> bool:
    """An exclusive, non-blocking lock on the open file ``fd`` (flock, or msvcrt on byte 0). False when held."""
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            os.lseek(fd, 0, 0)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    except OSError:
        return False
    return True


def _unlock(fd: int) -> None:
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)
    else:
        os.lseek(fd, 0, 0)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_AT = bool(_NOFOLLOW and _DIRECTORY and os.open in os.supports_dir_fd and os.unlink in os.supports_dir_fd)


class EditsLock:
    """The take's ``edits.json`` is shared by every profile (each with its own run folder and ``RunLock``), so it has
    its own lock: a run of any profile holds it shared for as long as it runs, and ``rushes feedback apply`` holds it
    exclusively while it reads and rewrites edits.json. Two applies cannot interleave, and apply never rewrites
    edits.json under a running stage; runs of several profiles still run together. Non-blocking: a conflict is
    ``RushesError("locked")``.

    Built from exclusive locks only, so it works the same where the OS has no shared locks (Windows): the gate
    ``<take>/.edits.lock``, and one reader file per run in ``<take>/.edits.lock.d/``, locked by that run. A run takes
    the gate (refused while an apply holds it), makes and locks its reader file, and lets the gate go. Apply holds the
    gate and is refused while any reader file is locked; a reader file nobody holds (a run that died) is removed.

    Neither the gate nor the reader folder is ever followed through a link (a link there is refused as ``locked``):
    the folder is opened once with O_NOFOLLOW and every reader file is listed, opened and removed relative to that
    descriptor. Where that is not possible (Windows) a linked folder is refused by lstat and stale reader files are
    left in place, never deleted. A take folder where the lock files cannot be made (read-only) is not locked:
    edits.json cannot be written there either."""

    def __init__(self, take: Path, *, shared: bool):
        self.path = Path(take) / ".edits.lock"
        self.readers = Path(take) / ".edits.lock.d"
        self.shared = shared
        self._fd: int | None = None
        self._dir: int | None = None  # the reader folder's descriptor (openat platforms)
        self._reader: str | None = None

    def _locked(self, doing: str) -> RushesError:
        return RushesError(
            "locked",
            f"{doing} {self.path.parent / 'edits.json'}",
            fix="wait for it to finish (any profile of the take), then try again",
        )

    def _link(self, p: Path) -> RushesError:
        return RushesError(
            "locked",
            f"{p} is a link: the edits lock is never taken through one",
            fix=f"remove {p} (the take's own lock files are plain files and a plain folder)",
        )

    def _open_readers(self) -> int | None:
        """The reader folder, made when missing and never followed through a link: a descriptor (openat platforms),
        else None after an lstat check."""
        if os.path.islink(self.readers):
            raise self._link(self.readers)
        with contextlib.suppress(FileExistsError):
            self.readers.mkdir()
        if not _AT:
            if os.path.islink(self.readers) or not self.readers.is_dir():
                raise self._link(self.readers)
            return None
        try:
            return os.open(self.readers, os.O_RDONLY | _DIRECTORY | _NOFOLLOW)
        except OSError:
            raise self._link(self.readers) from None

    def __enter__(self) -> EditsLock:
        if os.path.islink(self.path):
            raise self._link(self.path)
        try:
            gate = os.open(self.path, os.O_RDWR | os.O_CREAT | _NOFOLLOW, 0o644)
        except OSError:
            if os.path.islink(self.path):
                raise self._link(self.path) from None
            return self  # a read-only take: nothing can write edits.json there either
        if not _try_lock(gate):
            os.close(gate)
            raise self._locked("feedback is being applied to" if self.shared else "another feedback apply is writing")
        try:
            self._dir = self._open_readers()
            if self.shared:
                self._reader = f"{os.getpid()}-{os.urandom(6).hex()}.lock"
                flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | _NOFOLLOW
                fd = (
                    os.open(self._reader, flags, 0o644, dir_fd=self._dir)
                    if self._dir is not None
                    else os.open(self.readers / self._reader, flags, 0o644)
                )
                _try_lock(fd)  # a new file of ours: always free
                self._fd = fd
            else:
                self._check_readers()
                self._fd, gate = gate, -1
        except BaseException:
            self._release()
            raise
        finally:
            if gate != -1:
                _unlock(gate)
                os.close(gate)
        return self

    def _check_readers(self) -> None:
        """Apply's check: refuse while a reader file is locked; remove one nobody holds (openat platforms only)."""
        names = os.listdir(self._dir) if self._dir is not None else os.listdir(self.readers)
        for name in sorted(n for n in names if n.endswith(".lock")):
            try:
                if self._dir is not None:
                    rfd = os.open(name, os.O_RDWR | _NOFOLLOW, dir_fd=self._dir)
                else:
                    rfd = os.open(self.readers / name, os.O_RDWR)
            except OSError:
                continue  # gone, or a link: neither is a run's reader file
            try:
                if not _try_lock(rfd):
                    raise self._locked("a run of this take is using")
                _unlock(rfd)
            finally:
                os.close(rfd)
            if self._dir is not None:
                with contextlib.suppress(OSError):
                    os.unlink(name, dir_fd=self._dir)  # nobody held it: a run that died

    def _release(self) -> None:
        if self._fd is not None:
            _unlock(self._fd)
            os.close(self._fd)
            self._fd = None
        if self._reader is not None:
            with contextlib.suppress(OSError):
                if self._dir is not None:
                    os.unlink(self._reader, dir_fd=self._dir)
                else:
                    (self.readers / self._reader).unlink()
            self._reader = None
        if self._dir is not None:
            os.close(self._dir)
            self._dir = None

    def __exit__(self, *exc: object) -> None:
        self._release()
