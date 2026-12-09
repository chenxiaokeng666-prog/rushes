"""Run control for ``rushes serve``: each run is ``rushes run ... --json --events fd:N`` in its own process group.

The server reads the event pipe and stdout continuously (a pipe that is not read blocks the run), keeps the last event
and the final envelope, and pauses (SIGSTOP), resumes (SIGCONT) or cancels (SIGTERM, then SIGKILL) the whole group.
"""

from __future__ import annotations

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
from typing import Any

from ..cache import RunLock
from ..contract import RushesError

KILL_GRACE_S = 5.0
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
        if self.log is None:
            return ""
        fd = self.log.fileno()
        size = os.fstat(fd).st_size
        return os.pread(fd, n, max(0, size - n)).decode(errors="replace")


def _locked(outdir: Path) -> RushesError | None:
    try:
        with RunLock(outdir):
            return None
    except RushesError as e:
        return e


class Runs:
    def __init__(self, cwd: Path):
        self.cwd = cwd
        self._runs: dict[str, Run] = {}
        self._lock = threading.Lock()
        self.prefix = [sys.executable, "-m", "rushes"]  # the CLI (tests put a stand-in here)

    def list(self) -> list[Run]:
        with self._lock:
            return sorted(self._runs.values(), key=lambda r: r.started, reverse=True)

    def get(self, run_id: str) -> Run | None:
        return self._runs.get(run_id)

    def live_for(self, outdir: Path) -> Run | None:
        return next((r for r in self.list() if r.outdir == outdir and r.state in LIVE), None)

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
        out: list[bytes] = []
        readers = [threading.Thread(target=lambda: out.append(run.proc.stdout.read()), daemon=True)]
        if r_fd is not None:
            readers.append(threading.Thread(target=self._events, args=(run, r_fd), daemon=True))
        for t in readers:
            t.start()
        threading.Thread(target=self._wait, args=(run, readers, out), daemon=True).start()
        return run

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
        rc = run.proc.wait()
        for t in readers:
            t.join(timeout=10)
        try:
            run.envelope = json.loads((out[0] if out else b"").decode() or "null")
        except ValueError:
            run.envelope = None
        run.exit_code, run.ended = rc, time.time()
        run.state = "cancelled" if run.cancelled else ("done" if rc == 0 else "failed")
        run.done.set()

    def _signal(self, run: Run, sig: int) -> None:
        try:
            os.killpg(run.proc.pid, sig)
        except ProcessLookupError:
            pass

    def _need_live(self, run: Run, action: str) -> None:
        if run.state not in LIVE:
            raise RushesError("locked", f"run {run.run_id} already ended ({run.state}); cannot {action}", fix="start a new run")

    def cancel(self, run: Run, grace_s: float = KILL_GRACE_S) -> Run:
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
                    self._signal(run, signal.SIGKILL)

            threading.Thread(target=kill, daemon=True).start()
        run.state = "cancelled"
        return run

    def pause(self, run: Run) -> Run:
        self._need_live(run, "pause")
        self._posix("pause")
        self._signal(run, signal.SIGSTOP)
        run.state = "paused"
        return run

    def resume(self, run: Run) -> Run:
        self._need_live(run, "resume")
        self._posix("resume")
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
                self.cancel(r, grace_s=2.0)
