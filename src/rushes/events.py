"""The progress event stream (``rushes.event/1``): what a run is doing, as one JSON object per line.

A run is ``run_start``, then per stage ``start``, any number of ``progress`` / ``preview`` / ``gate`` (and the agent-mind
``considering`` / ``decided`` pairs a stage reports about its choices), exactly one
terminal event (``done`` with the cache outcome, or ``error`` with the kind and fix), and finally ``run_end``. The
schema is ``data/schema/event.schema.json``, also served by ``rushes contract --json`` under ``events``.

Stages run concurrently in a ``dag`` run (ADR 0020): their events interleave, each stage's events still lie between
its ``start`` and its terminal event, and a stage may announce ``waiting`` (``waits_on``: the missing inputs, or the
``slot:<lane>`` / ``memory`` it waits for) before it starts. The stage an in-stage call belongs to is the one the
calling thread started; a piece (``Events.piece``) and a call with ``stage=`` carry it to the stage's worker threads.

Stages never see the transport: they call ``ctx.events.progress(...)``, ``ctx.events.preview(path)`` and
``ctx.events.gate(name, ok)``; the runner (``rushes.pipeline``) emits the stage and run events. An ``Events`` writes to
``work/events.ndjson`` of the run (truncated when a run starts, so a late reader gets the whole current run) and to any
extra sinks (``rushes run --events -|fd:N|PATH``). A sink that fails (a reader that went away) is dropped with a log
line; it never fails the run. Outside a run every call is a no-op, so stages can report unconditionally.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import io
import json
import os
import stat
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, TextIO

import jsonschema

from .contract import ERROR_KINDS, RushesError
from .util import log

SCHEMA_ID = "rushes.event/1"
SCHEMA_FILE = Path(__file__).parent / "data" / "schema" / "event.schema.json"
WORK_FILE = "events.ndjson"  # work/events.ndjson
TERMINAL = ("done", "error")
IN_STAGE = ("progress", "preview", "gate", "frame", "device", "notice", "considering", "decided")
NOTICE_KINDS = ("warning", "notice")
MODES = ("serial", "dag")
LIVE_DIR = "live"  # work/live/<stage>.jpg: the latest live frame of each stage
LIVE_WIDTH = 480
LIVE_QUALITY = 70
KEEP_MAX = 600  # live frames kept per stage and run (work/live/<stage>/<k>.jpg, about 30 KB each) for the studio's scrub
FRAME_EVERY_S = 1.5  # at most one live frame per stage in this many seconds
PIECE_EVERY_S = 0.75  # inside a long piece: at most one progress event (or worker frame count) in this many seconds
_IMAGE = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
_VIDEO = {".mp4", ".mkv", ".mov", ".webm"}

_wall = time.time  # the event time ``t`` (tests replace it)
_clock = time.monotonic  # durations, fps, ETA and the throttle (tests replace it)


def _plain(v: Any) -> Any:
    """numpy scalars -> Python numbers / bools, paths -> strings, recursively in lists and dicts."""
    if isinstance(v, Path):
        return v.as_posix()
    if hasattr(v, "item") and not isinstance(v, (str, bytes)) and getattr(v, "shape", None) == ():
        return v.item()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


@functools.lru_cache(maxsize=1)
def load_schema() -> dict:
    return json.loads(SCHEMA_FILE.read_text())


@functools.lru_cache(maxsize=1)
def _validator() -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator(load_schema())


def validate(event: dict) -> None:
    """Raise ``RushesError("internal")`` when ``event`` breaks the ``rushes.event/1`` schema."""
    errs = sorted(_validator().iter_errors(event), key=lambda e: list(e.absolute_path))
    if errs:
        e = errs[0]
        loc = "/".join(str(x) for x in e.absolute_path) or "(top level)"
        raise RushesError(
            "internal", f"event {event.get('type')!r}: {loc}: {e.message}", fix="report a bug: an event breaks rushes.event/1"
        )


def _validation_on() -> bool:
    return os.environ.get("RUSHES_VALIDATE_ARTIFACTS") == "1"


def open_target(spec: str) -> TextIO:
    """``--events`` target: ``-`` is stdout, ``fd:N`` an inherited file descriptor (left open on close; never 1 or 2:
    stdout is ``-``), anything else a file path, appended to (never truncated: opened before the run lock, and a
    reader tells runs apart by ``run``). Bad specs are usage errors."""
    if spec == "-":
        return sys.stdout
    fix = "use --events - (stdout), --events fd:N or --events <path>"
    if spec.startswith("fd:"):
        try:
            fd = int(spec[3:])
            if fd < 0:
                raise ValueError(fd)
            if fd in (1, 2):
                raise RushesError("usage", f"--events {spec}: stdout and stderr are not event targets", fix=fix)
            return os.fdopen(fd, "w", buffering=1, encoding="utf-8", closefd=False)
        except (ValueError, OSError) as e:
            raise RushesError("usage", f"--events {spec}: not an open file descriptor ({e})", fix=fix) from None
    try:
        return open(spec, "a", buffering=1, encoding="utf-8")  # noqa: SIM115 (closed by Events.close)
    except OSError as e:
        raise RushesError("usage", f"--events {spec}: cannot write ({e.strerror})", fix=fix) from None


_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
# Live frames are written only where folders can be walked without following links (openat-style, POSIX). Elsewhere
# (Windows) there are no live frames: writing or clearing them by path could be sent outside the run by a link.
LIVE_SAFE = bool(_NOFOLLOW and _DIRECTORY and os.open in os.supports_dir_fd and os.mkdir in os.supports_dir_fd)


def _own_dir(parent: int, name: str, *, replace_link: bool) -> int:
    """A descriptor of the folder ``name`` in the folder ``parent``, never following a link: made when missing; a
    link (or a file) there is removed and replaced by a real folder when ``replace_link``, else ``OSError``."""
    try:
        st = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        st = None
    if st is not None and not stat.S_ISDIR(st.st_mode):
        if not replace_link:
            raise OSError(f"{name} is not a folder of the run (a link?)")
        os.unlink(name, dir_fd=parent)  # the link itself, never what it points to
        st = None
    if st is None:
        with contextlib.suppress(FileExistsError):
            os.mkdir(name, dir_fd=parent)
    return os.open(name, os.O_RDONLY | _DIRECTORY | _NOFOLLOW, dir_fd=parent)


def _live_fd(outdir: Path) -> int:
    """A descriptor of ``<outdir>/work/live``, walked from the run folder without following a link: a linked
    ``work/`` is refused (``OSError``: no live frames for that run), a linked ``work/live`` is replaced (the live
    folder is the engine's own)."""
    run = os.open(outdir, os.O_RDONLY | _DIRECTORY)
    try:
        work = _own_dir(run, "work", replace_link=False)
    finally:
        os.close(run)
    try:
        return _own_dir(work, LIVE_DIR, replace_link=True)
    finally:
        os.close(work)


def _write_at(dfd: int, name: str, data: bytes) -> None:
    """Write ``data`` as ``name`` in the folder ``dfd``: a temporary file then a rename over it (a link named
    ``name`` is replaced, never written through)."""
    tmp = f".{name}.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _NOFOLLOW, 0o644, dir_fd=dfd)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view) :]
    finally:
        os.close(fd)
    os.replace(tmp, name, src_dir_fd=dfd, dst_dir_fd=dfd)


def _keep_copy(live: int, stage: str, data: bytes, k: int) -> None:
    """``data`` as ``live/<stage>/<k>.jpg`` (k 0 first clears the folder's older ``*.jpg``), all through descriptors
    that follow no link: a ``<stage>`` link is replaced by a real folder."""
    dfd = _own_dir(live, stage, replace_link=True)
    try:
        if k == 0:
            for old in os.listdir(dfd):
                if old.endswith(".jpg"):
                    os.unlink(old, dir_fd=dfd)  # unlinks a link itself; never follows it
        _write_at(dfd, f"{k}.jpg", data)
    finally:
        os.close(dfd)


class Events:
    """The emitter a run's ``Ctx`` carries. Thread-safe; every method is a no-op outside a run."""

    def __init__(self, sinks: Iterable[TextIO] = (), throttle_s: float = 0.2, work_file: bool = True):
        self.sinks: list[TextIO] = list(sinks)
        self.throttle_s = throttle_s
        self.work_file = work_file
        self._lock = threading.RLock()
        self._work: TextIO | None = None
        self._run: str | None = None
        self._outdir: Path | None = None
        self._stages: list[str] = []
        self._seq = 0
        self._t_run = 0.0
        self._open: dict[str, float] = {}  # open stages (start emitted, no terminal yet) -> their start clock
        self._lane: dict[str, str] = {}  # open stage -> its lane
        self._mine = threading.local()  # .stage: the stage the calling thread started
        self._mode: str | None = None  # run_start's mode: "dag" lets stages overlap
        self._started = 0
        self._last_progress: dict[str, float] = {}
        self._high: dict[str, float] = {}  # per stage, its highest fraction so far: progress never runs backwards
        self._last_frame: dict[str, float] = {}
        self._live_busy = False  # a live frame is being read back from a video in the background
        self._live_thread: threading.Thread | None = None
        self._kept: dict[str, int] = {}  # frames kept so far per stage in this run (the frame history)
        self._devices: set[tuple] = set()

    # ------------------------------------------------------------------------------------------------ transport

    @property
    def active(self) -> bool:
        return self._run is not None

    @property
    def open_stage(self) -> str | None:
        """The stage this thread's in-stage calls go to: the one it started, else the only open one."""
        with self._lock:
            return self._current()

    @property
    def open_stages(self) -> list[str]:
        with self._lock:
            return list(self._open)

    @contextlib.contextmanager
    def stage_thread(self, stage: str | None) -> Iterator[None]:
        """Bind a thread started by ``stage`` so its normal in-stage calls are attributed to that open stage."""
        old = getattr(self._mine, "stage", None)
        self._mine.stage = stage
        try:
            yield
        finally:
            self._mine.stage = old

    def _current(self, stage: str | None = None) -> str | None:
        if stage is not None:
            return stage if stage in self._open else None
        mine = getattr(self._mine, "stage", None)
        if mine is not None and mine in self._open:
            return mine
        if self._mode == "dag":  # stages overlap: only a thread that started a stage speaks for it
            return None
        return next(iter(self._open)) if len(self._open) == 1 else None

    def _write(self, line: str) -> None:
        for s in [*([self._work] if self._work else []), *self.sinks]:
            try:
                s.write(line)
                s.flush()
            except (OSError, ValueError) as e:  # closed pipe or file: drop the sink, keep the run going
                log(f"events: dropping a sink ({type(e).__name__}: {e})")
                if s is self._work:
                    self._work = None
                else:
                    self.sinks.remove(s)

    def emit(self, type_: str, stage: str | None, **fields: Any) -> dict | None:
        with self._lock:
            if self._run is None:
                return None
            ev = {"schema": SCHEMA_ID, "type": type_, "seq": self._seq, "t": round(_wall(), 3), "run": self._run}
            ev["stage"] = stage
            ev.update({k: _plain(v) for k, v in fields.items() if v is not None or k == "failed"})
            if _validation_on():
                validate(ev)
            self._seq += 1
            self._write(json.dumps(ev, separators=(",", ":"), default=str) + "\n")
            return ev

    def close(self) -> None:
        """Close the work file and every sink this emitter opened from a path or fd (never stdout / stderr)."""
        with self._lock:
            if self._work:
                self._work.close()
                self._work = None
            for s in self.sinks:
                if s not in (sys.stdout, sys.stderr):
                    try:
                        s.close()
                    except OSError:
                        pass
            self.sinks = []

    # ------------------------------------------------------------------------------------------------ the runner's calls

    def start_run(
        self,
        outdir: Path,
        stages: list[str],
        *,
        take: str,
        profile: str,
        mode: str | None = None,
        deps: dict[str, list[str]] | None = None,
        stage_plan: dict[str, dict] | None = None,
    ) -> None:
        with self._lock:
            self._outdir = Path(outdir)
            if self.work_file:
                if self._work:
                    self._work.close()
                try:
                    w = self._outdir / "work"
                    w.mkdir(parents=True, exist_ok=True)
                    self._work = open(w / WORK_FILE, "w", buffering=1, encoding="utf-8")  # noqa: SIM115
                except OSError as e:  # the stream is a convenience: never fail the run over it
                    log(f"events: cannot write work/{WORK_FILE} ({e}); continuing without it")
                    self._work = None
            self._run = f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
            self._seq, self._t_run, self._stages, self._started = 0, _clock(), list(stages), 0
            self._open, self._lane, self._last_progress, self._high = {}, {}, {}, {}
            self._last_frame, self._devices, self._kept = {}, set(), {}
            self._mode = mode
            graph = {k: list(v) for k, v in deps.items()} if deps is not None else None
            self.emit(
                "run_start",
                None,
                stages=list(stages),
                take=take,
                outdir=str(outdir),
                profile=profile,
                mode=mode,
                deps=graph,
                stage_plan=stage_plan or {},
            )

    def refused(self, outdir: Path, stages: list[str], err: RushesError, *, take: str, profile: str) -> None:
        """The run could not start (``locked``: another run holds the folder): ``run_start`` + ``run_end`` with the
        error's kind, message and fix, on the extra sinks only. work/events.ndjson belongs to the run holding the lock."""
        with self._lock:
            keep_work, self.work_file = self.work_file, False
            try:
                self.start_run(outdir, stages, take=take, profile=profile)
                self.emit(
                    "run_end", None, ok=False, failed=None, secs=0.0, kind=err.envelope_kind, message=err.message, fix=err.fix
                )
                self._run = None
            finally:
                self.work_file = keep_work

    def stage_start(self, name: str, layer: str | None = None, lane: str | None = None) -> None:
        """``name`` starts in the calling thread (its in-stage calls are this stage's). In a serial run a stage still
        open gets an ``internal`` error first; in a ``dag`` run stages overlap."""
        with self._lock:
            if self._run is None:
                return
            if self._mode != "dag":
                for other in list(self._open):
                    self.error("internal", f"{other} never finished before {name} started", stage=other)
            index = self._stages.index(name) if name in self._stages else self._started
            self.emit("start", name, layer=layer, index=index, of=max(len(self._stages), index + 1), lane=lane)
            self._open[name] = _clock()
            if lane:
                self._lane[name] = lane
            self._started += 1
            self._last_progress[name] = float("-inf")
            self._high[name] = 0.0
            self._mine.stage = name

    def waiting(self, name: str, waits_on: list[str], lane: str | None = None) -> None:
        """``name`` has not started: it waits for ``waits_on`` (missing inputs, ``slot:<lane>`` or ``memory``)."""
        with self._lock:
            if self._run is None or name in self._open:
                return
            self.emit("waiting", name, waits_on=list(waits_on), lane=lane)

    def _close(self, stage: str) -> float:
        t0 = self._open.pop(stage)
        self._lane.pop(stage, None)
        if getattr(self._mine, "stage", None) == stage:
            self._mine.stage = None
        return self._secs(t0)

    def done(self, cache: str, note: str | None = None, *, stage: str | None = None) -> None:
        with self._lock:
            s = self._current(stage)
            if s is None:
                return
            lane = self._lane.get(s)
            self.emit("done", s, secs=self._close(s), cache=cache, note=note, lane=lane)

    def error(self, kind: str, message: str, fix: str = "", *, stage: str | None = None) -> None:
        with self._lock:
            s = self._current(stage)
            if s is None:
                return
            kind = kind if kind in ERROR_KINDS else "internal"
            lane = self._lane.get(s)
            self.emit("error", s, kind=kind, message=(message or kind)[:2000], fix=fix, secs=self._close(s), lane=lane)

    def abort(self, exc: BaseException) -> None:
        """An exception left the runner while stages were open: give every open stage its ``error`` event."""
        if isinstance(exc, RushesError):
            kind, message, fix = exc.envelope_kind, exc.message, exc.fix
        elif isinstance(exc, KeyboardInterrupt):
            kind, message, fix = "interrupted", "interrupted (Ctrl-C)", "re-run; finished stages stay cached"
        else:
            kind, message, fix = "internal", f"{type(exc).__name__}: {exc}", "read the traceback in state.json, then report a bug"
        with self._lock:
            for s in list(self._open):
                self.error(kind, message, fix, stage=s)

    def end_run(self, ok: bool, failed: str | None) -> None:
        with self._lock:
            if self._run is None:
                return
            for s in list(self._open):
                self.error("internal", f"{s} never finished", stage=s)
            self.emit("run_end", None, ok=ok, failed=None if ok else failed, secs=self._secs(self._t_run))
            self._run = None
            if self._work:
                self._work.close()
                self._work = None

    def _secs(self, t0: float) -> float:
        return round(max(0.0, _clock() - t0), 2)

    # ------------------------------------------------------------------------------------------------ the stages' calls

    def progress(
        self,
        *,
        fraction: float | None = None,
        piece: int | None = None,
        pieces: int | None = None,
        frames: int | None = None,
        fps: float | None = None,
        eta_s: float | None = None,
        message: str | None = None,
        force: bool = False,
        stage: str | None = None,
    ) -> None:
        """Report progress of the running stage. Without ``fraction``, ``piece`` of ``pieces`` (0-based, the piece just
        finished) gives it; without ``fps`` / ``eta_s``, frames and the stage's elapsed time give them. Throttled to
        one event per ``throttle_s``; every piece's end and fraction 1 always pass. ``stage`` names the stage when the
        caller is a thread the stage started (a pool worker), which does not speak for it on its own in a dag run."""
        with self._lock:
            stage = self._current(stage)
            if stage is None:
                return
            now = _clock()
            if fraction is None and piece is not None and pieces:
                fraction = (piece + 1) / pieces
            final = (fraction is not None and fraction >= 1) or piece is not None  # every piece's end gets through
            if not force and not final and now - self._last_progress.get(stage, float("-inf")) < self.throttle_s:
                return
            self._last_progress[stage] = now
            elapsed = now - self._open[stage]
            if fraction is not None:
                fraction = max(self._high.get(stage, 0.0), min(1.0, max(0.0, float(fraction))))  # never below an earlier one
                self._high[stage] = fraction
            if fps is None and frames and elapsed > 0:
                fps = round(frames / elapsed, 2)
            if eta_s is None and fraction and elapsed > 0:
                eta_s = round(elapsed * (1 - fraction) / fraction, 1)
            fields = {"fraction": None if fraction is None else round(fraction, 4), "piece": piece, "pieces": pieces}
            lane = self._lane.get(stage)
            self.emit("progress", stage, **fields, frames=frames, fps=fps, eta_s=eta_s, message=message, lane=lane)

    def preview(self, path: str | Path, kind: str | None = None, piece: int | None = None) -> None:
        """A file the running stage wrote for people to look at (a still, a contact sheet, a short clip)."""
        with self._lock:
            stage = self._current()
            if stage is None:
                return
            p = Path(path)
            if self._outdir is not None and p.is_absolute() and p.is_relative_to(self._outdir):
                p = p.relative_to(self._outdir)
            suf = p.suffix.lower()
            kind = kind or ("image" if suf in _IMAGE else "video" if suf in _VIDEO else None)
            self.emit("preview", stage, path=p.as_posix(), kind=kind, piece=piece)

    def gate(self, name: str, ok: bool, *, warn_only: bool = False) -> None:
        """One quality gate's result in the running stage."""
        with self._lock:
            stage = self._current()
            if stage is None:
                return
            self.emit("gate", stage, gate=name, ok=bool(ok), warn_only=bool(warn_only))

    def notice(
        self, kind: str, message: str, *, fix: str = "", models: list[str] | None = None, stage: str | None = None
    ) -> None:
        """Something the user should know or fix while the running stage goes on in a degraded way (a missing model):
        ``kind`` warning or notice, ``message``, ``fix`` (one command, for the GUI to offer), ``models`` it names.
        ``stage`` names the stage when the caller is a thread it started (a remote worker's warning, relayed)."""
        with self._lock:
            stage = self._current(stage)
            if stage is None:
                return
            extra = {"models": list(models)} if models else {}
            self.emit("notice", stage, kind=kind, message=message[:2000], fix=fix, **extra)

    def device(self, backend: str, engine: str | None = None) -> None:
        """Where the running stage's engine runs (``cpu``, ``gpu:<backend>``, ``remote:<machine>``); once per engine
        and backend within the stage. Called by the engine layer when an engine runs (``BoundEngine.note_engine``)."""
        with self._lock:
            stage = self._current()
            if stage is None or (stage, engine, backend) in self._devices:
                return
            self._devices.add((stage, engine, backend))
            self.emit("device", stage, backend=backend, engine=engine)

    @contextlib.contextmanager
    def piece(
        self,
        *,
        piece: int | None,
        pieces: int | None,
        before: int,
        frames: int,
        total: int,
        span: tuple[float, float] = (0.0, 1.0),
        t_out0: float | None = None,
        fps: float | None = None,
        kind: str = "frame",
        source: Path | None = None,
        src_t0: float = 0.0,
    ) -> Iterator[None]:
        """Open a piece for `tick`: code inside it (an engine's frame loop, an ffmpeg call of render) reports frames
        done in the piece with ``tick(n, image=...)``, and the stage gets ``progress`` (fraction and frames, no
        ``piece``: that field means a piece just finished) at most every ``PIECE_EVERY_S`` and a live ``frame`` at
        most every ``FRAME_EVERY_S``. ``before`` frames of ``total`` were done before the piece; the stage's fraction
        runs over ``span``. Without an image a tick's frame comes from ``source`` at ``src_t0 + n / fps`` (a remote
        engine's piece), else none. Never changes what the stage computes: reporting only."""
        tok = _PIECE.set(_Piece(self, piece, pieces, before, frames, total, span, t_out0, fps, kind, source, src_t0))
        try:
            yield
        finally:
            _PIECE.reset(tok)

    def frame(
        self,
        source: Any,
        *,
        t: float = 0.0,
        kind: str = "frame",
        t_out: float | None = None,
        piece: int | None = None,
        alpha: Path | None = None,
        alpha_t: float | None = None,
        stage: str | None = None,
    ) -> None:
        """A live frame of the running stage: written as work/live/<stage>.jpg (about 480 px wide, atomically) and
        announced with a ``frame`` event. At most one per ``FRAME_EVERY_S`` per stage: when throttled nothing is
        decoded, so stages call it after every piece. ``source`` is a video or image path (read at ``t`` seconds), a
        PIL image or an RGB array; ``alpha`` (a matte video, at ``alpha_t``) is laid over it (kind ``matte``). A
        frame that cannot be made is logged and skipped: it never fails the run."""
        with self._lock:
            stage, outdir = self._current(stage), self._outdir
            if stage is None or outdir is None:
                return
            now = _clock()
            if now - self._last_frame.get(stage, float("-inf")) < FRAME_EVERY_S:
                return
            self._last_frame[stage] = now
        dst = outdir / "work" / LIVE_DIR / f"{stage}.jpg"
        if not LIVE_SAFE:
            return
        args = (source, t, kind, t_out, piece, alpha, alpha_t, stage, outdir, dst)
        if isinstance(source, (str, Path)) or isinstance(alpha, (str, Path)):
            # Reading a frame back from a video seeks and decodes it (seconds on a long 4K recording): never in the
            # caller's thread, which is often a stage's data path (a remote worker's stream). One grab at a time;
            # a frame due while one is being made is skipped.
            with self._lock:
                if self._live_busy:
                    return
                self._live_busy = True

            def grab() -> None:
                try:
                    self._make_frame(*args)
                finally:
                    with self._lock:
                        self._live_busy = False

            self._live_thread = threading.Thread(target=grab, name="rushes-live-frame", daemon=True)
            self._live_thread.start()
            return
        self._make_frame(*args)

    def wait_live(self, timeout: float = 30.0) -> None:
        """Wait for a live frame being read back from a video in the background (tests, and before a run ends)."""
        th = getattr(self, "_live_thread", None)
        if th is not None:
            th.join(timeout)

    def _make_frame(
        self,
        source: Any,
        t: float,
        kind: str,
        t_out: float | None,
        piece: int | None,
        alpha: Any,
        alpha_t: float | None,
        stage: str,
        outdir: Path,
        dst: Path,
    ) -> None:
        try:
            img = _live_image(source, t, alpha, t if alpha_t is None else alpha_t)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=LIVE_QUALITY)
            data = buf.getvalue()
            live = _live_fd(outdir)
        except Exception as e:  # noqa: BLE001 (a live frame is a convenience)
            log(f"events: no live frame for {stage} ({type(e).__name__}: {e})")
            return
        try:
            try:
                _write_at(live, f"{stage}.jpg", data)
            except OSError as e:
                log(f"events: no live frame for {stage} ({e})")
                return
            kept = self._keep(live, stage, data)
        finally:
            os.close(live)
        with self._lock:
            if stage in self._open:
                extra = {"kept": kept} if kept is not None else {}
                self.emit("frame", stage, path=dst.relative_to(outdir).as_posix(), kind=kind, t_out=t_out, piece=piece, **extra)

    def _keep(self, live: int, stage: str, data: bytes) -> int | None:
        """Keep a copy of a live frame as work/live/<stage>/<k>.jpg (k from 0 per stage and run; the first frame of a
        stage in a run clears the stage's older copies), at most ``KEEP_MAX`` per stage. Returns k, or None."""
        k = self._kept.get(stage, 0)
        if k >= KEEP_MAX:
            return None
        try:
            _keep_copy(live, stage, data, k)
        except OSError as e:
            log(f"events: live frame of {stage} not kept ({e})")
            return None
        self._kept[stage] = k + 1
        return k

    def considering(self, message: str, candidates: list, criteria: list[str] | None = None, scores: list | None = None) -> None:
        """Agent mind (DESIGN North Star): options the running stage is weighing, the criteria and a score per option."""
        with self._lock:
            stage = self._current()
            if stage is None:
                return
            self.emit("considering", stage, message=message, candidates=list(candidates), criteria=criteria, scores=scores)

    def decided(
        self,
        message: str,
        reason: str,
        *,
        chosen: Any = None,
        decision_id: str | None = None,
        candidates: list | None = None,
        criteria: list[str] | None = None,
        scores: list | None = None,
        rejected: list | None = None,
        confidence: float | None = None,
    ) -> None:
        """Agent mind: what the running stage chose, why, the rejected options, confidence and the R2 decision id."""
        with self._lock:
            stage = self._current()
            if stage is None:
                return
            fields = {"candidates": candidates, "criteria": criteria, "scores": scores, "rejected": rejected}
            ev = {"message": message, "reason": reason, "confidence": confidence, **fields}
            self.emit("decided", stage, chosen=chosen, decision_id=decision_id, **ev)


class _Piece:
    """The open piece of `Events.piece`: turns frame counts into throttled progress and live frames."""

    def __init__(self, ev, piece, pieces, before, frames, total, span, t_out0, fps, kind, source, src_t0):  # noqa: ANN001
        self.ev, self.piece, self.pieces, self.before, self.frames, self.total = ev, piece, pieces, before, frames, total
        self.span, self.t_out0, self.fps, self.kind, self.source, self.src_t0 = span, t_out0, fps, kind, source, src_t0
        self.stage = ev.open_stage  # the stage that opened the piece: a tick from its worker threads still counts for it
        self.last = float("-inf")
        self.last_n = 0

    def tick(self, n: float, image: Any = None, alpha: Any = None, at: int | None = None, *, force: bool = False) -> None:
        n = min(int(n), self.frames)
        now = _clock()
        if n < self.last_n or (not force and (n <= self.last_n or now - self.last < PIECE_EVERY_S)):
            return
        self.last, self.last_n = now, n
        done = self.before + n
        lo, hi = self.span
        self.ev.progress(fraction=lo + (hi - lo) * done / max(1, self.total), frames=done, stage=self.stage)
        t = (n if at is None else at) / self.fps if self.fps else None
        t_out = None if self.t_out0 is None or t is None else round(self.t_out0 + t, 3)
        if image is not None:
            self.ev.frame(_Lazy(image), kind=self.kind if alpha is not None else "frame", t_out=t_out, piece=self.piece,
                          alpha=_Lazy(alpha) if alpha is not None else None, stage=self.stage)  # fmt: skip
        elif self.source is not None and t is not None:
            self.ev.frame(self.source, t=self.src_t0 + t, t_out=t_out, piece=self.piece, stage=self.stage)


class _Relay:
    """`relay`: a worker's piece. Counts go back to the client as ``{"frames": n}`` lines (throttled), no images."""

    def __init__(self, send: Callable[[dict], None]):
        self.send, self.last, self.last_n = send, float("-inf"), 0

    def tick(self, n: float, image: Any = None, alpha: Any = None, at: int | None = None, *, force: bool = False) -> None:
        n = int(n)
        now = _clock()
        if n < self.last_n or (not force and (n <= self.last_n or now - self.last < PIECE_EVERY_S)):
            return
        self.last, self.last_n = now, n
        try:
            self.send({"frames": n})
        except Exception:  # noqa: BLE001 (reporting never fails the engine)
            pass


class _Lazy:
    """An image (array, PIL image) or a zero-argument function making one: made only when a frame is written."""

    def __init__(self, v: Any):
        self.v = v

    def get(self) -> Any:
        return self.v() if callable(self.v) else self.v


_PIECE: contextvars.ContextVar[_Piece | _Relay | None] = contextvars.ContextVar("rushes_piece", default=None)


def tick(n: float, image: Any = None, alpha: Any = None, at: int | None = None, *, force: bool = False) -> None:
    """``n`` frames of the open piece are done (`Events.piece`, or `relay` on a worker); a no-op outside one, so engine
    and stage loops call it unconditionally on every frame. ``image`` (an RGB array or PIL image, or a function making
    one) is the frame just made; ``alpha`` (a 0-1 array, or a function) is laid over it as a matte. Both are made
    only when a live frame is due. ``at`` is the frame's index in the piece when ``n`` counts something else (bokeh's
    two passes count frame-equivalents): it places the live frame's ``t_out``."""
    p = _PIECE.get()
    if p is not None:
        p.tick(n, image, alpha, at, force=force)


@contextlib.contextmanager
def relay(send: Callable[[dict], None]) -> Iterator[None]:
    """On a remote worker: ticks inside go to ``send`` as ``{"frames": n}`` (the client turns them into progress)."""
    tok = _PIECE.set(_Relay(send))
    try:
        yield
    finally:
        _PIECE.reset(tok)


def piece_open() -> bool:
    """Whether a tick would be reported (render's ffmpeg asks before adding -progress)."""
    return _PIECE.get() is not None


def piece_scratch() -> Path | None:
    """The open piece's run scratch folder (``work/scratch``), for files that only serve reporting; None outside a run."""
    p = _PIECE.get()
    out = getattr(getattr(p, "ev", None), "_outdir", None)
    return None if out is None else Path(out) / "work" / "scratch"


def check_sequence(events: list[dict]) -> list[str]:
    """Problems with one run's events (empty: well formed). Every event validates; ``run_start`` first, ``run_end``
    last, one run id, ``seq`` 0, 1, 2 ...; each stage starts at most once and has exactly one terminal event;
    ``progress`` / ``preview`` / ``gate`` only inside their open stage, ``waiting`` only before it starts; ``run_end.ok``
    is false exactly when a stage errored, and then names one that did.

    Serial runs (``mode`` absent or ``serial``): stages never overlap and start in ``run_start.stages`` order. ``dag``
    runs (ADR 0020): stages may overlap, and a stage starts only after every stage ``run_start.deps`` lists for it has
    its terminal event."""
    out: list[str] = []
    if not events:
        return ["no events"]
    for i, e in enumerate(events):
        try:
            validate(e)
        except RushesError as err:
            out.append(f"#{i}: {err.message}")
        if e.get("seq") != i:
            out.append(f"#{i}: seq {e.get('seq')} (expected {i})")
        if e.get("run") != events[0].get("run"):
            out.append(f"#{i}: another run id")
    if events[0].get("type") != "run_start":
        out.append("first event is not run_start")
    if events[-1].get("type") != "run_end":
        out.append("last event is not run_end")
    dag = events[0].get("mode") == "dag"
    deps: dict[str, list[str]] = events[0].get("deps") or {}
    open_: list[str] = []
    started: list[str] = []
    ended: set[str] = set()
    errored: list[str] = []
    for i, e in enumerate(events[1:-1], 1):
        t, s = e.get("type"), e.get("stage")
        if t in ("run_start", "run_end"):
            out.append(f"#{i}: {t} inside the run")
        elif t == "start":
            if s in started:
                out.append(f"#{i}: {s} starts twice")
            if open_ and not dag:
                out.append(f"#{i}: {s} starts while {open_[-1]} is open")
            early = [d for d in deps.get(s, []) if d in (events[0].get("stages") or []) and d not in ended]
            if dag and early:
                out.append(f"#{i}: {s} starts before {early} ended")
            open_.append(s)
            started.append(s)
        elif t == "waiting":
            if s in started:
                out.append(f"#{i}: waiting for {s} after it started")
        elif t in IN_STAGE + TERMINAL:
            if s not in open_:
                out.append(f"#{i}: {t} for {s} outside its stage (open: {open_ or None})")
            if t in TERMINAL and s in open_:
                if t == "error":
                    errored.append(s)
                open_.remove(s)
                ended.add(s)
    for s in open_:
        out.append(f"{s} has no terminal event")
    planned = events[0].get("stages") or []
    if not dag and started != planned[: len(started)]:
        out.append(f"stages started {started}, planned {planned}")
    if dag and set(started) - set(planned):
        out.append(f"stages started {sorted(set(started) - set(planned))} that were not planned")
    end = events[-1]
    if end.get("type") == "run_end":
        all_ran = sorted(started) == sorted(planned) if dag else started == planned
        if end.get("ok") and (errored or not all_ran):
            out.append("run_end ok although a stage errored or did not run")
        if errored and (end.get("ok") or end.get("failed") not in (errored if dag else errored[-1:])):
            out.append(f"run_end does not report the failed stage {errored[-1]}")
    return out


def _grab(path: Path, t: float, gray: bool = False):  # noqa: ANN202
    """One frame of a video (or an image file) as a PIL image, LIVE_WIDTH wide."""
    import io  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    from PIL import Image  # noqa: PLC0415

    p = Path(path)
    if p.suffix.lower() in _IMAGE:
        im = Image.open(p)
        im.load()
    else:
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(0.0, t):.3f}", "-i", str(p), "-frames:v", "1",
               "-vf", f"scale={LIVE_WIDTH}:-2", "-f", "image2pipe", "-vcodec", "png", "-"]  # fmt: skip
        r = subprocess.run(cmd, capture_output=True, timeout=30, check=False)  # noqa: S603
        if r.returncode != 0 or not r.stdout:
            raise RuntimeError(f"ffmpeg read no frame of {p.name} at {t:.2f}s")
        im = Image.open(io.BytesIO(r.stdout))
    im = im.convert("L" if gray else "RGB")
    if im.width != LIVE_WIDTH:
        im = im.resize((LIVE_WIDTH, max(2, round(im.height * LIVE_WIDTH / im.width))))
    return im


def _live_image(source: Any, t: float, alpha: Any, alpha_t: float):  # noqa: ANN202
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    if isinstance(source, _Lazy):
        source = source.get()
    if isinstance(alpha, _Lazy):
        alpha = alpha.get()
    if isinstance(source, (str, Path)):
        img = _grab(Path(source), t)
    elif isinstance(source, Image.Image):
        img = source.convert("RGB")
    else:
        img = Image.fromarray(_as_u8(_stride(np.asarray(source)))).convert("RGB")
    if img.width != LIVE_WIDTH:
        img = img.resize((LIVE_WIDTH, max(2, round(img.height * LIVE_WIDTH / img.width))))
    if alpha is not None:  # the subject as is, the background dimmed and tinted: what the matte keeps
        if isinstance(alpha, (str, Path)):
            a = _grab(Path(alpha), alpha_t, gray=True).resize(img.size)
        else:
            small = _stride(np.asarray(alpha))
            a = Image.fromarray(_as_u8(np.clip(small.astype(np.float32), 0, 1) * 255.0)).convert("L").resize(img.size)
        back = Image.blend(img, Image.new("RGB", img.size, (0, 90, 110)), 0.55)
        img = Image.composite(img, back, a)
    return img


def _as_u8(a):  # noqa: ANN001, ANN202
    """An image array as 8-bit: floats as 0-1 (or 0-255 when larger), 16-bit as its top byte."""
    import numpy as np  # noqa: PLC0415

    if a.dtype == np.uint8:
        return a
    if a.dtype == np.uint16:
        return (a >> 8).astype(np.uint8)
    f = a.astype(np.float32)
    if f.size and float(f.max()) <= 1.0 + 1e-6:
        f = f * 255.0
    return np.clip(f, 0, 255).astype(np.uint8)


def _stride(a):  # noqa: ANN001, ANN202
    """Every k-th row and column, so a frame is about LIVE_WIDTH wide before any conversion (a 4K float frame costs
    milliseconds, not hundreds of them); the final resize happens in PIL."""
    k = max(1, a.shape[1] // LIVE_WIDTH) if a.ndim >= 2 else 1
    return a[::k, ::k] if k > 1 else a
