"""Run control for ``rushes serve``: each run is ``rushes run ... --json --events fd:N`` in its own process group.

The server reads the event pipe and stdout continuously (a pipe that is not read blocks the run), keeps the last event
and the final envelope, and pauses (SIGSTOP), resumes (SIGCONT) or cancels (SIGTERM, then SIGKILL) the whole group.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from ..cache import RunLock
from ..contract import RushesError

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
    import msvcrt

KILL_GRACE_S = 5.0
KEEP_ENDED = 50  # ended runs kept for GET /api/runs; older ones are dropped and their logs closed
LIVE = ("running", "paused")


@dataclass
class Run:
    run_id: str
    take: str
    profile: str
    outdir: Path
    argv: list[str]
    proc: subprocess.Popen | None = None
    state: str = "running"
    started: float = field(default_factory=time.time)
    ended: float | None = None
    exit_code: int | None = None
    events_run: str | None = None
    last_event: dict | None = None
    envelope: dict | None = None
    log: Any = None  # the run's stderr: an unnamed temporary file (a pipe nobody reads could stall the run)
    cancelled: bool = False
    done: threading.Event = field(default_factory=threading.Event)
    # Signals and state changes happen under ``lock``. ``exited`` is set (under the lock) once the process has exited
    # but before it is reaped, so its pid and process group cannot have been reused while ``exited`` is false.
    lock: threading.Lock = field(default_factory=threading.Lock)
    exited: bool = False
    # ``reaped`` is set (under the lock) just before the leader is reaped. Until then the zombie leader keeps its process
    # group id reserved, so the group may still be signalled: children that outlive the leader are killed on cancel.
    reaped: bool = False
    tail: str = ""  # the stderr tail kept when the log is closed (an ended run pruned from the list)

    def view(self) -> dict:
        return {
            "run_id": self.run_id,
            "state": self.state,
            "take": self.take,
            "profile": self.profile,
            "outdir": str(self.outdir),
            "argv": self.argv,
            "pid": self.proc.pid if self.proc else None,
            "started": round(self.started, 3),
            "ended": None if self.ended is None else round(self.ended, 3),
            "exit_code": self.exit_code,
            "events_run": self.events_run,
            "last_event": self.last_event,
            "envelope": self.envelope,
            "stderr_tail": self.stderr_tail(),
        }

    def stderr_tail(self, n: int = 4000) -> str:
        if self.log is None or self.log.closed:
            return self.tail
        fd = self.log.fileno()
        size = os.fstat(fd).st_size
        return os.pread(fd, n, max(0, size - n)).decode(errors="replace")


def _locked(outdir: Path) -> RushesError | None:
    try:
        with RunLock(outdir):
            return None
    except RushesError as e:
        return e


def _lock_held(outdir: Path) -> bool:
    """Whether an existing run lock is owned; an unlocked stale ``.lock`` is not live."""
    try:
        fd = os.open(Path(outdir) / ".lock", os.O_RDWR)
    except OSError:
        return False
    try:
        if fcntl is None and os.fstat(fd).st_size == 0:
            return False
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return True
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
        else:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        return False
    finally:
        os.close(fd)


class Runs:
    def __init__(self, cwd: Path):
        self.cwd = cwd
        self._runs: dict[str, Run] = {}
        self._lock = threading.Lock()
        self._held: dict[str, int] = {}  # takes a server-side writer (feedback apply) holds: no run of them starts
        self.prefix = [sys.executable, "-m", "rushes"]  # the CLI (tests put a stand-in here)

    def list(self) -> list[Run]:
        with self._lock:
            return sorted(self._runs.values(), key=lambda r: r.started, reverse=True)

    def get(self, run_id: str) -> Run | None:
        return self._runs.get(run_id)

    def live_for(self, outdir: Path) -> Run | None:
        return next((r for r in self.list() if r.outdir == outdir and r.state in LIVE), None)

    def live_for_take(self, take: str) -> Run | None:
        """Newest live run of ``take``, across profiles."""
        return next((r for r in self.list() if r.take == take and r.state in LIVE and not r.exited), None)

    def lock_held(self, profile: str, take: str) -> bool:
        return _lock_held(self.cwd / take / "_rushes" / profile)

    @contextlib.contextmanager
    def hold(self, take: str) -> Iterator[None]:
        """Hold the take for a writer in this server (feedback apply: ``<take>/edits.json`` is shared by every
        profile): ``locked`` when a run this server accepted is live for any profile of the take (registered under
        the same lock as ``start``, so also before its process has taken its locks), and no run of the take starts
        until the block ends."""
        with self._lock:
            mine = next((r for r in self._runs.values() if r.take == take and r.state in LIVE and not r.exited), None)
            if mine:
                raise RushesError(
                    "locked",
                    f"run {mine.run_id} of this server ({take}, {mine.profile}) is using the take's edits.json",
                    fix=f"wait, or POST /api/runs/{mine.run_id}/cancel",
                )
            self._held[take] = self._held.get(take, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                self._held[take] -= 1
                if not self._held[take]:
                    del self._held[take]

    def start(self, take: str, profile: str, outdir: Path, argv: list[str], events: bool = True) -> Run:
        """Start ``rushes <argv> --json --events fd:N``. ``locked`` when this server or any process holds the folder."""
        with self._lock:
            mine = next((r for r in self._runs.values() if r.outdir == outdir and r.state in LIVE), None)
            if mine:
                raise RushesError(
                    "locked",
                    f"run {mine.run_id} of this server holds {outdir}",
                    fix=f"wait, or POST /api/runs/{mine.run_id}/cancel",
                )
            if take in self._held:
                raise RushesError("locked", f"feedback is being applied to {take}", fix="wait a moment and start the run again")
            err = _locked(outdir)
            if err:
                raise err
            run = Run(uuid.uuid4().hex[:12], take, profile, outdir, list(argv))
            run.log = tempfile.TemporaryFile()  # noqa: SIM115 (lives as long as the run record)
            cmd = [*self.prefix, *argv, "--json"]
            r_fd = w_fd = None
            if os.name == "posix" and events:
                r_fd, w_fd = os.pipe()
                cmd += ["--events", f"fd:{w_fd}"]
            run.proc = subprocess.Popen(  # noqa: S603 (our own CLI, argv built from validated fields)
                cmd,
                cwd=self.cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=run.log,
                pass_fds=(w_fd,) if w_fd is not None else (),
                start_new_session=os.name == "posix",
            )
            if w_fd is not None:
                os.close(w_fd)
            self._runs[run.run_id] = run
            self._prune()
        out: list[bytes] = []
        readers = [threading.Thread(target=lambda: out.append(run.proc.stdout.read()), daemon=True)]
        if r_fd is not None:
            readers.append(threading.Thread(target=self._events, args=(run, r_fd), daemon=True))
        for t in readers:
            t.start()
        threading.Thread(target=self._wait, args=(run, readers, out), daemon=True).start()
        return run

    def _prune(self) -> None:
        ended = sorted((r for r in self._runs.values() if r.done.is_set()), key=lambda r: r.started)
        for r in ended[: max(0, len(ended) - KEEP_ENDED)]:
            del self._runs[r.run_id]
            if r.log is not None:
                r.tail = r.stderr_tail()
                r.log.close()

    def _events(self, run: Run, fd: int) -> None:
        with open(fd, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") == "run_start":
                    run.events_run = ev.get("run")
                run.last_event = ev

    def _wait(self, run: Run, readers: list[threading.Thread], out: list[bytes]) -> None:
        if hasattr(os, "waitid"):  # wait for the exit without reaping: the pid stays ours until `exited` is set
            try:
                os.waitid(os.P_PID, run.proc.pid, os.WEXITED | os.WNOWAIT)
            except ChildProcessError:
                pass
        with run.lock:
            run.exited = True
            if run.cancelled and os.name == "posix":  # children that ignored SIGTERM die with the run
                self._signal(run, signal.SIGKILL)
            run.reaped = True
        rc = run.proc.wait()
        for t in readers:
            t.join(timeout=10)
        try:
            run.envelope = json.loads((out[0] if out else b"").decode() or "null")
        except ValueError:
            run.envelope = None
        with run.lock:
            run.exit_code, run.ended = rc, time.time()
            run.state = "cancelled" if run.cancelled else ("done" if rc == 0 else "failed")
            run.done.set()

    def _signal(self, run: Run, sig: int) -> None:
        """Signal the run's process group; the caller holds ``run.lock``. Never once the leader is reaped (the group id
        could then be reused)."""
        if run.reaped:
            return
        try:
            os.killpg(run.proc.pid, sig)
        except ProcessLookupError:
            pass

    def _need_live(self, run: Run, action: str) -> None:
        if run.state not in LIVE or run.exited:
            raise RushesError("locked", f"run {run.run_id} already ended ({run.state}); cannot {action}", fix="start a new run")

    def cancel(self, run: Run, grace_s: float = KILL_GRACE_S) -> Run:
        with run.lock:
            self._need_live(run, "cancel")
            run.cancelled = True
            if os.name != "posix":
                run.proc.terminate()
            else:
                self._signal(run, signal.SIGTERM)
                if run.state == "paused":
                    self._signal(run, signal.SIGCONT)  # a stopped process cannot handle SIGTERM

                def kill() -> None:
                    if not run.done.wait(grace_s):
                        with run.lock:
                            self._signal(run, signal.SIGKILL)

                threading.Thread(target=kill, daemon=True).start()
            run.state = "cancelled"
        return run

    def pause(self, run: Run) -> Run:
        self._posix("pause")
        with run.lock:
            self._need_live(run, "pause")
            self._signal(run, signal.SIGSTOP)
            run.state = "paused"
        return run

    def resume(self, run: Run) -> Run:
        self._posix("resume")
        with run.lock:
            self._need_live(run, "resume")
            self._signal(run, signal.SIGCONT)
            run.state = "running"
        return run

    @staticmethod
    def _posix(action: str) -> None:
        if not hasattr(signal, "SIGSTOP"):
            raise NotImplementedError(f"{action} needs POSIX signals (SIGSTOP / SIGCONT)")

    def shutdown(self) -> None:
        """Server exit: cancel every live run so no orphan keeps the folder locked."""
        for r in self.list():
            if r.state in LIVE:
                try:
                    self.cancel(r, grace_s=2.0)
                except Exception as e:  # noqa: BLE001 (one run that cannot be cancelled must not keep others alive)
                    print(f"rushes serve: could not cancel run {r.run_id}: {e}", file=sys.stderr)
