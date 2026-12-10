"""Linux subreaper supervising the isolated source-card browser worker."""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def _become_child_subreaper() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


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
