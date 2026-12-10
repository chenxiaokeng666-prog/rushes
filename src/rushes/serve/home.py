"""Filesystem helpers of the home page's "New project" flow: a new take folder under the root, new files in it
(uploads, the bundled sample take), never overwriting and never following a link. Standard library only.

Every write is relative to a descriptor of the take folder opened without following a link (openat-style, POSIX).
Without openat (Windows) the same steps go by path after an lstat check: best effort, racy, documented as such.
"""

from __future__ import annotations

import ctypes
import errno
import os
import secrets
import stat
from pathlib import Path

from ..contract import RushesError
from . import guard
from .guard import Refused, safe_name

# Device names Windows reserves in any folder, with or without an extension (CON.mp4 is the console there).
_WINDOWS_DEVICES = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
_BINARY = getattr(os, "O_BINARY", 0)
_LINK_AT = os.link in os.supports_dir_fd and os.unlink in os.supports_dir_fd


_RENAME_NOREPLACE = 1  # renameat2 flag (Linux 3.15+)
_UNSUPPORTED = {errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP}


def _renameat2() -> object | None:
    """libc's ``renameat2`` (Linux), or None."""
    try:
        fn = ctypes.CDLL(None, use_errno=True).renameat2
    except (OSError, AttributeError):
        return None
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    fn.restype = ctypes.c_int
    return fn


def rename_noreplace(dfd: int, old: str, new: str) -> bool:
    """Rename ``old`` to ``new`` in the folder ``dfd`` atomically, failing when ``new`` exists (renameat2 with
    RENAME_NOREPLACE). True when done; False when this system or file system cannot do that (nothing was renamed);
    ``FileExistsError`` when the name is taken."""
    fn = _renameat2()
    if fn is None:
        return False
    if fn(dfd, os.fsencode(old), dfd, os.fsencode(new), _RENAME_NOREPLACE) == 0:  # type: ignore[operator]
        return True
    err = ctypes.get_errno()
    if err == errno.EEXIST:
        raise FileExistsError(new)
    if err in _UNSUPPORTED:
        return False
    raise OSError(err, os.strerror(err), new)


class Exists(Exception):
    """The name is already taken (a file, a folder or a link): nothing was written."""


def new_name_ok(name: object) -> bool:
    """A name a new take folder or file may have: a safe single segment (spaces allowed), not ending in a dot or a
    space (Windows drops those), not a Windows device name."""
    if not isinstance(name, str) or not safe_name(name, spaces=True) or name[-1] in ". ":
        return False
    return name.split(".", 1)[0].strip().lower() not in _WINDOWS_DEVICES


def mkdir_beneath(root: Path, name: str) -> bool:
    """Create the folder ``root/name`` with one mkdir relative to the resolved root. True when made; False when a real
    folder (not a link) of that name is already there; ``Exists`` when anything else holds the name."""
    real = os.path.realpath(root)
    if guard._AT and os.mkdir in os.supports_dir_fd:  # noqa: SLF001
        rfd = os.open(real, os.O_RDONLY | guard._DIRECTORY)  # noqa: SLF001
        try:
            try:
                os.mkdir(name, 0o755, dir_fd=rfd)
                return True
            except FileExistsError:
                st = os.stat(name, dir_fd=rfd, follow_symlinks=False)
        finally:
            os.close(rfd)
    else:  # Windows: by path
        p = os.path.join(real, name)
        try:
            os.mkdir(p, 0o755)
            return True
        except FileExistsError:
            st = os.lstat(p)
    if stat.S_ISDIR(st.st_mode):
        return False
    raise Exists(name)


def is_link(root: Path, name: str) -> bool:
    return os.path.islink(os.path.join(os.path.realpath(root), name))


class Folder:
    """A take folder ``root/name`` held open without following a link (a descriptor on POSIX, a checked path
    elsewhere). Use as a context manager; ``Refused`` when it is a link, missing or not a folder."""

    def __init__(self, root: Path, name: str):
        self.fd: int | None = None
        self.path = Path(os.path.realpath(root)) / name
        try:
            if guard._AT:  # noqa: SLF001
                self.fd = guard._open_dir_beneath(root, [name])  # noqa: SLF001
            else:
                self.path = guard._no_links(root, [name])  # noqa: SLF001
                if not self.path.is_dir():
                    raise Refused(name)
        except OSError:
            raise Refused(name) from None

    def __enter__(self) -> Folder:
        return self

    def __exit__(self, *exc: object) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def lexists(self, name: str) -> bool:
        try:
            if self.fd is not None:
                os.stat(name, dir_fd=self.fd, follow_symlinks=False)
            else:
                os.lstat(self.path / name)
        except FileNotFoundError:
            return False
        return True

    def regular(self, name: str) -> bool:
        try:
            st = os.stat(name, dir_fd=self.fd, follow_symlinks=False) if self.fd is not None else os.lstat(self.path / name)
        except OSError:
            return False
        return stat.S_ISREG(st.st_mode)

    def create_temp(self, name: str) -> tuple[str, int]:
        """A new hidden ``.<name>.<hex>.part`` opened for writing (O_CREAT | O_EXCL | O_NOFOLLOW, mode 0644)."""
        temp = f".{name}.{secrets.token_hex(8)}.part"
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | guard._NOFOLLOW | _BINARY  # noqa: SLF001
        if self.fd is not None:
            fd = os.open(temp, flags, 0o644, dir_fd=self.fd)
        else:
            fd = os.open(self.path / temp, flags, 0o644)
        return temp, fd

    def remove(self, name: str) -> None:
        try:
            if self.fd is not None:
                os.unlink(name, dir_fd=self.fd)
            else:
                os.unlink(self.path / name)
        except FileNotFoundError:
            pass

    def publish(self, temp: str, name: str) -> None:
        """Give the finished ``temp`` its final ``name`` without ever replacing a file: a hard link (fails when the name
        is taken), then the temp name is removed. Where hard links are not available (some network or FAT file
        systems) the temp is renamed with renameat2 RENAME_NOREPLACE (Linux), which is atomic and refuses a taken name.
        Elsewhere on POSIX there is no such rename, so the upload is refused (``RushesError``) rather than risk
        replacing a file made in between. Windows: ``os.rename`` there refuses an existing name. ``Exists`` when the
        name is taken; the temp is removed in every case."""
        try:
            if self.fd is not None:
                if _LINK_AT:
                    try:
                        os.link(temp, name, src_dir_fd=self.fd, dst_dir_fd=self.fd, follow_symlinks=False)
                        return
                    except FileExistsError:
                        raise Exists(name) from None
                    except OSError:
                        pass  # no hard links on this file system: the atomic no-replace rename below
                try:
                    if rename_noreplace(self.fd, temp, name):
                        return
                except FileExistsError:
                    raise Exists(name) from None
                raise RushesError(
                    "stage_failed",
                    "this file system cannot publish a file safely (no hard links and no atomic no-replace rename)",
                    fix="use a take folder on a local file system (ext4, xfs, btrfs, APFS, NTFS), or copy the file into the folder yourself",
                )
            if os.name != "nt":
                raise RushesError(
                    "stage_failed",
                    "this system cannot publish a file safely without openat",
                    fix="copy the file into the take folder yourself",
                )
            if self.lexists(name):
                raise Exists(name)
            try:
                os.rename(self.path / temp, self.path / name)  # Windows refuses to replace an existing file
            except FileExistsError:
                raise Exists(name) from None
        finally:
            self.remove(temp)


def write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        view = view[n:]


def copy_new(folder: Folder, src: Path, name: str) -> None:
    """Copy ``src`` into ``folder`` as ``name`` through a temp file and ``publish`` (never overwrites)."""
    temp, fd = folder.create_temp(name)
    try:
        try:
            with open(src, "rb") as f:
                while chunk := f.read(1 << 20):
                    write_all(fd, chunk)
            os.fsync(fd)
        finally:
            os.close(fd)
    except BaseException:
        folder.remove(temp)
        raise
    folder.publish(temp, name)
