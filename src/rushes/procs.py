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
    job = getattr(proc, "_rushes_job", None)
    if job is not None:  # Windows: the plugin's Job Object, with everything it started
        terminate_job(job)
        return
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


# ------------------------------------------------------------------------------------------------ Windows Job Objects
# Windows has no process groups to kill: a plugin is put in its own Job Object with KILL_ON_JOB_CLOSE, so terminating
# the job (or the parent process ending, which closes the handle) ends the plugin and every process it started. A
# grandchild started in the instant between the plugin's start and its assignment is not covered (Popen cannot start
# a process suspended); plugins start helpers only once they serve requests.
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JobObjectExtendedLimitInformation = 9


def put_in_job(proc: subprocess.Popen) -> None:
    """Windows only: give ``proc`` a kill-on-close Job Object (``proc._rushes_job``). A failure leaves it without one
    (killed as a single process, as before)."""
    if os.name != "nt":
        return
    import ctypes  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    class _Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _Io(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]

    class _Extended(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _Basic),
            ("IoInfo", _Io),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    job = k32.CreateJobObjectW(None, None)
    if not job:
        return
    info = _Extended()
    info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = k32.SetInformationJobObject(
        wintypes.HANDLE(job), _JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
    ) and k32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(int(proc._handle)))  # type: ignore[attr-defined]
    if not ok:
        k32.CloseHandle(wintypes.HANDLE(job))
        return
    proc._rushes_job = job  # type: ignore[attr-defined]  # closed (killing the job) when this process ends


def terminate_job(job: Any) -> None:
    """End every process in a Job Object (Windows)."""
    import ctypes  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    try:
        ctypes.WinDLL("kernel32").TerminateJobObject(wintypes.HANDLE(job), 137)  # type: ignore[attr-defined]
    except (OSError, AttributeError):
        pass
