"""Linux subreaper supervising the isolated source-card browser worker."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

_CLONE_NEWUSER = 0x10000000
_CLONE_NEWNET = 0x40000000
_NETWORK_NAMESPACE_WARNING = "network namespace unavailable; using the closed-loopback proxy fallback"


def _become_child_subreaper() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _isolate_browser_network() -> None:
    """Enter a fresh user-owned network namespace containing only loopback."""
    flags = _CLONE_NEWUSER | _CLONE_NEWNET
    unshare = getattr(os, "unshare", None)
    if callable(unshare):
        unshare(flags)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        libc_unshare = libc.unshare
    except AttributeError:
        raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS)) from None
    libc_unshare.argtypes = [ctypes.c_int]
    libc_unshare.restype = ctypes.c_int
    if libc_unshare(flags) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _write_namespace_failure(path: Path) -> None:
    from .cards import NETWORK_CAPTURE_NAMESPACE_ERROR

    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(
            {
                "ok": False,
                "error_kind": "runtime",
                "error": NETWORK_CAPTURE_NAMESPACE_ERROR,
                "playwright_error": False,
            }
        )
    )
    temporary.replace(path)


def _descendants() -> set[int]:
    root = os.getpid()
    found: set[int] = set()
    pending = [root]
    while pending:
        parent = pending.pop()
        try:
            child_files = (Path("/proc") / str(parent) / "task").glob("*/children")
            children = {int(pid) for child_file in child_files for pid in child_file.read_text().split() if pid.isdigit()}
        except OSError:
            continue
        new = children - found - {root}
        found.update(new)
        pending.extend(new)
    return found


def _kill_and_reap_descendants() -> None:
    while True:
        for pid in _descendants():
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        while True:
            try:
                pid, _status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if pid == 0:
                break
        time.sleep(0.01)


def main() -> int:
    _become_child_subreaper()
    try:
        request = json.loads(Path(sys.argv[1]).read_text())
    except (OSError, ValueError):
        request = {}
    local_operation = request.get("operation") in ("info", "capture_local")
    isolated = False
    try:
        _isolate_browser_network()
        isolated = True
    except OSError:
        if not local_operation:
            _write_namespace_failure(Path(sys.argv[2]))
            return 0
    worker_env = os.environ.copy()
    if isolated:
        worker_env["_RUSHES_CARDS_NETWORK_NAMESPACE"] = "1"
        worker_env.pop("_RUSHES_CARDS_NETWORK_WARNING", None)
    else:
        worker_env.pop("_RUSHES_CARDS_NETWORK_NAMESPACE", None)
        worker_env["_RUSHES_CARDS_NETWORK_WARNING"] = _NETWORK_NAMESPACE_WARNING
    stopping = False

    def stop(_signum, _frame) -> None:  # noqa: ANN001
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    worker = subprocess.Popen(  # noqa: S603 - fixed interpreter and package-owned worker module
        [sys.executable, "-m", "rushes.cards_browser", *sys.argv[1:]],
        stdin=None,
        stdout=None,
        stderr=None,
        env=worker_env,
    )
    returncode = 128 + signal.SIGTERM
    try:
        while not stopping:
            try:
                returncode = worker.wait(timeout=0.05)
                break
            except subprocess.TimeoutExpired:
                pass
    finally:
        _kill_and_reap_descendants()
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
