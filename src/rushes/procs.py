"""The child processes of one run's stage threads, so an interrupted run can stop them (ADR 0020).

Ctrl-C (or SIGTERM) reaches only the main thread; the stages run in their own threads and start ffmpeg, plugins and
other programs wherever they need them. A run binds its stage and placement threads to a ``Children`` registry; every
``subprocess.Popen`` started from a bound thread (``subprocess.run`` included) is recorded there. ``cancel()`` refuses
new processes from those threads and kills every recorded one that is still running (its whole process group when it
leads one, as plugins do), so the stage threads end promptly and can be joined before the run lock is released.

``subprocess.Popen`` is replaced once, process-wide, by a subclass that records itself only when its creating thread is
bound: every other caller (``rushes serve``, tests, an embedding application) sees the plain class behaviour.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
from typing import Any

_local = threading.local()
_install_lock = threading.Lock()
_BasePopen = subprocess.Popen


class Children:
    """The processes one run's threads started."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started: list[subprocess.Popen] = []
        self.cancelled = False

    def bind(self) -> None:
        """Record the processes the calling thread starts from now on (a stage or placement thread)."""
        install()
        _local.children = self

    def _add(self, proc: subprocess.Popen) -> None:
        with self._lock:
            self.started.append(proc)
            late = self.cancelled
        if late:  # started while the run was being cancelled: it goes at once
            _kill(proc)

    def cancel(self) -> None:
        """Refuse new processes from bound threads and kill every recorded one still running."""
        with self._lock:
            self.cancelled = True
            procs = list(self.started)
        for p in procs:
            _kill(p)


def unbind() -> None:
    _local.children = None


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix" and os.getpgid(proc.pid) == proc.pid:
            os.killpg(proc.pid, signal.SIGKILL)  # a group leader (a plugin): it and what it started
        else:
            proc.kill()
    except OSError:
        pass


class _TrackedPopen(_BasePopen):  # type: ignore[misc, valid-type]
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        reg: Children | None = getattr(_local, "children", None)
        if reg is not None and reg.cancelled:
            raise OSError("the run was cancelled: no new process starts")
        super().__init__(*args, **kwargs)
        if reg is not None:
            reg._add(self)


def install() -> None:
    """Replace ``subprocess.Popen`` with the recording subclass (once; idempotent)."""
    with _install_lock:
        if subprocess.Popen is not _TrackedPopen:
            subprocess.Popen = _TrackedPopen  # type: ignore[misc]
