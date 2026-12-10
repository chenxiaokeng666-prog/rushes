"""Private token-file operations for ``rushes serve`` (kept out of the stage cache dependency graph)."""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from .guard import TOKEN_BYTES

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
    import msvcrt


def _valid(value: str) -> bool:
    return len(value) >= TOKEN_BYTES and value.isascii() and all(c.isalnum() or c in "_-" for c in value)


def read_token(path: Path) -> str:
    """Read a valid token from a regular file; invalid, missing and symlink paths yield no token."""
    if path.is_symlink():
        return ""
    try:
        value = path.read_text().strip()
    except OSError:
        return ""
    return value if _valid(value) else ""


def _fsync_dir(path: Path) -> None:
    if os.name != "posix":
        return
    with contextlib.suppress(OSError):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _write_private(path: Path, value: str) -> None:
    """Atomically replace ``path`` with a 0600 file containing ``value``."""
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(value + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


@contextmanager
def _transaction_lock(path: Path) -> Iterator[None]:
    """Block on the per-token interprocess lock, using the same portable scheme as the run lock."""
    lock = path.with_name(path.name + ".lock")
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        else:
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        yield
    finally:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
        else:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        os.close(fd)


def load_or_create(path: Path, *, new: bool, generate: Callable[[], str]) -> str:
    """Load, create or rotate a token while serialising all transactions for this root."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    with _transaction_lock(path):
        if not new and (value := read_token(path)):
            os.chmod(path, 0o600)
            return value
        value = generate()
        _write_private(path, value)
        return value


class TokenReader:
    """Return the stored token, re-reading it only after its file identity or mtime changes."""

    def __init__(self, value: str, path: Path | None):
        self._value = value
        self._path = path
        self._stamp: tuple[int, int, int] | None | object = object() if path is not None else None

    def _stat(self) -> tuple[int, int, int] | None:
        if self._path is None:
            return None
        try:
            st = self._path.stat()
        except OSError:
            return None
        return st.st_mtime_ns, st.st_ino, st.st_size

    def current(self) -> str:
        stamp = self._stat()
        if self._path is not None and stamp != self._stamp:
            self._value = read_token(self._path)
            self._stamp = stamp
        return self._value
