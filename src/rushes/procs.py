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
# Windows has no process groups to kill: a plugin is created suspended (``start_flags``), put in its own Job Object
# with KILL_ON_JOB_CLOSE, and only then resumed, so nothing it starts can escape the job. Terminating the job (or
# closing its last handle: ``close_job`` after the plugin was waited for, or this process ending) ends the plugin and
# every process it started. If the job cannot be set up the plugin never runs.
WINDOWS = os.name == "nt"
_CREATE_SUSPENDED = 0x4
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JobObjectExtendedLimitInformation = 9


def start_flags() -> int:
    """``creationflags`` for a plugin's Popen: suspended on Windows (``put_in_job`` resumes it), 0 elsewhere."""
    return _CREATE_SUSPENDED if WINDOWS else 0


def put_in_job(proc: subprocess.Popen) -> None:
    """Windows: put the suspended ``proc`` in a new kill-on-close Job Object (``proc._rushes_job``) and resume it.
    On any failure the process is killed (it never ran) and OSError is raised. A no-op elsewhere."""
    if not WINDOWS:
        return
    api = _api()
    job = api.create_job()
    if not job:
        proc.kill()
        raise OSError("cannot create a Job Object for the plugin")
    handle = int(proc._handle)  # type: ignore[attr-defined]
    if not api.assign(job, handle):
        proc.kill()
        api.close(job)
        raise OSError("cannot put the plugin in its Job Object")
    proc._rushes_job = job  # type: ignore[attr-defined]
    if not api.resume(handle):
        api.terminate(job)
        close_job(proc)
        raise OSError("cannot resume the plugin")


def close_job(proc: subprocess.Popen) -> None:
    """Release the plugin's Job Object handle (once; anything still in the job ends with it)."""
    job = getattr(proc, "_rushes_job", None)
    if job is not None:
        proc._rushes_job = None  # type: ignore[attr-defined]
        _api().close(job)


def terminate_job(job: Any) -> None:
    """End every process in a Job Object (Windows)."""
    try:
        _api().terminate(job)
    except (OSError, AttributeError):
        pass


class _Win:
    """The kernel32 / ntdll calls, with explicit handle types (never truncated to a C int)."""

    def __init__(self) -> None:
        import ctypes  # noqa: PLC0415
        from ctypes import wintypes  # noqa: PLC0415

        self.ct, self.wt = ctypes, wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        k.CreateJobObjectW.restype = wintypes.HANDLE
        k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k.SetInformationJobObject.restype = wintypes.BOOL
        k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k.AssignProcessToJobObject.restype = wintypes.BOOL
        k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k.TerminateJobObject.restype = wintypes.BOOL
        k.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k.CloseHandle.restype = wintypes.BOOL
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        nt = ctypes.WinDLL("ntdll")  # type: ignore[attr-defined]
        nt.NtResumeProcess.restype = ctypes.c_long
        nt.NtResumeProcess.argtypes = [wintypes.HANDLE]
        self.k, self.nt = k, nt

    def create_job(self) -> Any:
        ct, wt = self.ct, self.wt

        class Basic(ct.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ct.c_int64), ("PerJobUserTimeLimit", ct.c_int64),
                        ("LimitFlags", wt.DWORD), ("MinimumWorkingSetSize", ct.c_size_t),
                        ("MaximumWorkingSetSize", ct.c_size_t), ("ActiveProcessLimit", wt.DWORD),
                        ("Affinity", ct.c_size_t), ("PriorityClass", wt.DWORD), ("SchedulingClass", wt.DWORD)]  # fmt: skip

        class Extended(ct.Structure):
            _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ct.c_uint64 * 6),
                        ("ProcessMemoryLimit", ct.c_size_t), ("JobMemoryLimit", ct.c_size_t),
                        ("PeakProcessMemoryUsed", ct.c_size_t), ("PeakJobMemoryUsed", ct.c_size_t)]  # fmt: skip

        job = self.k.CreateJobObjectW(None, None)
        if not job:
            return None
        info = Extended()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.k.SetInformationJobObject(job, _JobObjectExtendedLimitInformation, ct.byref(info), ct.sizeof(info)):
            self.k.CloseHandle(job)
            return None
        return job

    def assign(self, job: Any, handle: int) -> bool:
        return bool(self.k.AssignProcessToJobObject(job, handle))

    def resume(self, handle: int) -> bool:
        return self.nt.NtResumeProcess(handle) >= 0  # an NTSTATUS: negative is failure

    def terminate(self, job: Any) -> None:
        self.k.TerminateJobObject(job, 137)

    def close(self, job: Any) -> None:
        self.k.CloseHandle(job)


_WIN: _Win | None = None


def _api() -> _Win:
    global _WIN
    if _WIN is None:
        _WIN = _Win()
    return _WIN
