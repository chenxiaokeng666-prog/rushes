"""The stage runner.

Stages are listed in layers, most fundamental first (the display order, and the order of ``rushes run --serial``):

  1 source   ingest -> analyze (face track, screen activity)
  2 words    transcribe -> retakes -> plan -> cut (EDL, validated)
  3 safety   scan (secrets / personal data on what is kept) before any pixels are finished
  4 picture  picture -> broll -> cards -> layout -> audio -> moves -> matte -> skin -> bokeh -> camoverlay -> graphics -> chapterstrip -> captions -> sfx -> render (the master)
  5 gate     qa (deterministic gates on the master)
  6 derived  package -> thumbnails -> shorts        (publish is a separate, explicit command)

Each stage is cached on a key made of: its code, the files it reads, and exactly the profile keys it reads. Edit one
profile key and re-run: only the stages that read it (and the stages whose inputs they change) run again.

The order they run in is not this list: it is the stage graph derived from what each stage declares it reads
(``needs``) and writes (``outputs`` + ``writes``), executed by ``rushes.sched`` with every stage starting as soon as
its inputs exist, on the lane its placement picks (ADR 0020). Package, thumbnails and shorts are prepared beside the
master; qa still fails the run and ``rushes publish`` still refuses a master that failed it.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import hashlib
import importlib
import inspect
import json
import os
import threading
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from . import overlays, procs
from .artifacts import read_artifact, stale_reason, write_artifact
from .cache import RunLock, hashes_memo, rush_hashes, stage_key
from .contract import RushesError
from .events import Events
from .profiles import Profile
from .util import fhash, jload, jsave, log, now, stderr_of

if TYPE_CHECKING:
    from .engines import Engines

STAGE_NAMES = [
    "ingest",
    "analyze",
    "transcribe",
    "retakes",
    "plan",
    "cut",
    "scan",
    "picture",
    "broll",
    "cards",
    "layout",
    "audio",
    "moves",
    "matte",
    "skin",
    "bokeh",
    "camoverlay",
    "graphics",
    "chapterstrip",
    "captions",
    "sfx",
    "render",
    "qa",
    "package",
    "thumbnails",
    "shorts",
]
LAYERS = {
    "ingest": "source",
    "analyze": "source",
    "transcribe": "words",
    "retakes": "words",
    "plan": "words",
    "cut": "words",
    "scan": "safety",
    "picture": "picture",
    "broll": "picture",
    "cards": "picture",
    "layout": "picture",
    "audio": "picture",
    "matte": "picture",
    "skin": "picture",
    "bokeh": "picture",
    "moves": "picture",
    "camoverlay": "picture",
    "graphics": "picture",
    "chapterstrip": "picture",
    "captions": "picture",
    "sfx": "picture",
    "render": "picture",
    "qa": "gate",
    "package": "derived",
    "thumbnails": "derived",
    "shorts": "derived",
}
MODULES = {
    "ingest": "ingest",
    "analyze": "analyze",
    "transcribe": "transcribe",
    "retakes": "retakes",
    "plan": "plan",
    "cut": "cut",
    "scan": "scan",
    "picture": "picture",
    "broll": "broll",
    "cards": "cards",
    "layout": "layout",
    "audio": "audio",
    "matte": "matte",
    "skin": "skin",
    "bokeh": "bokeh",
    "moves": "moves",
    "camoverlay": "camoverlay",
    "graphics": "graphics",
    "chapterstrip": "chapterstrip",
    "captions": "captions",
    "sfx": "sfx",
    "render": "render",
    "qa": "qa",
    "package": "package",
    "thumbnails": "thumbnails",
    "shorts": "shorts",
}


# Pixel-changing stages that can write the mezzanine, in layer order (DESIGN 6 question 7, ADR 0006). The last enabled
# one writes work/mezz/<piece>.mkv for every piece it processes and the manifest work/mezz.json (``rushes.mezzanine``) (skin alone -> skin; skin + bokeh -> bokeh composites the
# retouched subject over the blurred plate). Matte writes alpha only; camoverlay and graphics write alpha overlay clips
# registered in work/overlays/<stage>.json, never the mezzanine. A new pixel-changing stage is added here at its layer position.
MEZZANINE_STAGES: list[str] = ["skin", "bokeh"]
MEZZ_DIR = "mezz"


def mezzanine_writer(ctx: "Ctx") -> str | None:
    """The stage that writes the mezzanine for this profile: the last enabled one of MEZZANINE_STAGES, else None.

    Enabled means ``<stage>.enabled = true`` and not listed in ``stages.skip`` (bokeh also needs the matte). None means
    the render fast path."""
    skip = set(ctx.p("stages.skip") or [])
    on = [n for n in MEZZANINE_STAGES if n not in skip and bool(ctx.p(f"{n}.enabled", False))]
    if "bokeh" in on and ("matte" in skip or not ctx.p("matte.enabled", False)):
        on.remove("bokeh")  # bokeh without a matte passes everything through: it never owns the mezzanine
    return on[-1] if on else None


def writes_mezzanine(ctx: "Ctx", stage_name: str) -> bool:
    """True when ``stage_name`` must write work/mezz/<piece>.mkv (it is the last enabled pixel-changing stage)."""
    return mezzanine_writer(ctx) == stage_name


def mezzanine_path(ctx: "Ctx", k: int) -> Path:
    """work/mezz/<piece>.mkv for piece index ``k`` of the EDL: exactly f1 - f0 frames at the output rate (written
    through ``rushes.mezzanine.write_piece``, listed in work/mezz.json)."""
    from .mezzanine import piece_path  # noqa: PLC0415

    return piece_path(ctx, k)


MEZZANINE_KEYS = ["stages.skip", "matte.enabled", *(f"{n}.enabled" for n in MEZZANINE_STAGES)]


# One lock for every read-modify-write of state.json: stages run at once (ADR 0020).
STATE_LOCK = threading.RLock()
_RUNNING = threading.local()  # .stage: the stage the calling thread runs (the access recorder in the tests reads it)
SCHEDULE_FILE = "schedule.json"  # work/schedule.json: the live lanes of a run (rushes.schedule/1)


def running_stage() -> str | None:
    """The stage the calling thread is running, or None."""
    return getattr(_RUNNING, "stage", None)


def _utilization_call(ctx: "Ctx", recorder: Any, method: str, *args: Any) -> tuple[bool, Any]:
    """Call optional run diagnostics fail-open; one warning disables every later recorder call for this run."""
    try:
        return True, getattr(recorder, method)(*args)
    except Exception as e:  # noqa: BLE001 - diagnostics must never fail production work
        with STATE_LOCK:
            warn = not ctx._shared.get("utilization_warning")
            ctx._shared["utilization_warning"] = True
        if warn:
            log(f"WARNING: utilization recording disabled after {method} failed ({type(e).__name__}: {e})")
        if ctx._shared.get("utilization_recorder") is recorder:
            ctx._shared.pop("utilization_recorder", None)
        try:
            disable = getattr(recorder, "disable", None)
            if callable(disable):
                disable()
        except Exception:  # noqa: BLE001 - the recorder is already known-bad
            pass
        return False, None


# A stage input in the take folder: the edits file people and agents write (``inputs=[..., TAKE_EDITS]``). Every stage
# that calls ``ctx.edits()`` declares it, so editing edits.json re-runs exactly those stages.
TAKE_EDITS = "<take>/edits.json"
# edits.json sections a stage reads through its own keyed copy, left out of the file's key for every other stage:
# a camera-move veto (``moves``, the moves stage's work/edits_moves.json), a B-roll veto (``broll``, the broll
# stage's work/edits_broll.json), a source-card veto (``cards``, work/edits_cards.json) or a layout veto or pin
# (``layout``, work/edits_layout.json) re-runs no stage that reads the rest
EDITS_KEY_EXCLUDED = ("moves", "broll", "cards", "layout")


class StageFailed(RushesError):
    """A stage could not finish. ``kind`` and ``fix`` reach the JSON envelope."""

    def __init__(self, message: str, kind: str = "stage_failed", fix: str = ""):
        super().__init__(kind, message, fix=fix)


@dataclass
class Stage:
    name: str
    fn: Callable[["Ctx"], Any]
    reads: list[str]
    inputs: Callable[["Ctx"], list[Path]] | list[str]
    outputs: list[str]
    summary: str
    version: int = 1
    module_file: str = ""
    module: str = ""
    tool: str | None = None  # external program whose version is part of the key (e.g. "ffmpeg")
    engine: str | None = None  # engine family whose fingerprint is part of the key
    # the profile values as they enter the key, given the ones the stage reads: "auto" values resolved, so two settings
    # that resolve alike share a key (None: the values as they are)
    key_values: Callable[["Ctx", dict], dict] | None = None
    # ADR 0020: the run-folder artefacts the stage reads (globs allowed; a function of the profile for edges a setting
    # creates). None: the run-folder entries of a list ``inputs``. The stage graph is derived from these.
    needs: Callable[[Profile], list[str]] | list[str] | None = None
    writes: list[str] = field(default_factory=list)  # files and folders it may write besides ``outputs`` (globs)
    share: bool = False  # its result depends only on the take and its key: kept in the take-level store (ADR 0020)
    mem_gb: float = 1.0  # peak memory on this machine when it runs here without an engine (the scheduler's estimate)
    uses_engine: Callable[["Ctx"], bool] | None = None  # whether this run's settings use ``engine`` (None: always)
    idle: Callable[["Ctx"], Any] | None = None  # called when the stage does not run (cache hit, stages.skip)
    cpu_cost: int = 1  # relative weight when concurrently admitted stages divide the run's CPU budget

    def input_paths(self, ctx: "Ctx") -> list[Path]:
        if callable(self.inputs):
            return list(self.inputs(ctx))
        return [ctx.take / p.removeprefix("<take>/") if p.startswith("<take>/") else ctx.outdir / p for p in self.inputs]

    def need_list(self, profile: Profile) -> list[str]:
        """The declared needs for ``profile`` (run-folder relative globs)."""
        if callable(self.needs):
            return list(self.needs(profile))
        if self.needs is not None:
            return list(self.needs)
        if callable(self.inputs):
            return []
        return [p for p in self.inputs if not p.startswith("<take>/")]

    @property
    def footprint(self) -> list[str]:
        """Everything the stage may write: its outputs and its declared ``writes``."""
        return [*self.outputs, *self.writes]


REGISTRY: dict[str, Stage] = {}


def stage(
    name: str,
    reads: list[str],
    inputs: Callable | list[str],
    outputs: list[str],
    version: int = 1,
    tool: str | None = None,
    engine: str | None = None,
    key_values: Callable | None = None,
    needs: Callable | list[str] | None = None,
    writes: list[str] | None = None,
    share: bool = False,
    mem_gb: float = 1.0,
    uses_engine: Callable | None = None,
    idle: Callable | None = None,
    cpu_cost: int = 1,
) -> Callable:
    def deco(fn: Callable) -> Callable:
        doc = (inspect.getdoc(fn) or "").splitlines()
        REGISTRY[name] = Stage(
            name,
            fn,
            reads,
            inputs,
            outputs,
            doc[0] if doc else "",
            version,
            inspect.getsourcefile(fn) or "",
            fn.__module__,
            tool,
            engine,
            key_values,
            needs=needs,
            writes=list(writes or []),
            share=share,
            mem_gb=mem_gb,
            uses_engine=uses_engine,
            idle=idle,
            cpu_cost=max(1, int(cpu_cost)),
        )
        return fn

    return deco


def load_stages() -> dict[str, Stage]:
    for m in MODULES.values():
        importlib.import_module(f"rushes.stages.{m}")
    return {n: REGISTRY[n] for n in STAGE_NAMES}


def stage_graph(profile: Profile, stages: dict[str, Stage] | None = None) -> dict[str, set[str]]:
    """``stage -> the stages it depends on``, derived from the declarations (ADR 0020): B depends on A when one of B's
    needs matches a file in A's footprint."""
    from .sched import derive_deps  # noqa: PLC0415

    stages = stages or load_stages()
    return derive_deps({n: st.need_list(profile) for n, st in stages.items()}, {n: st.footprint for n, st in stages.items()})


@dataclass
class Ctx:
    take: Path
    outdir: Path
    profile: Profile
    _caps: dict | None = None
    notes: list[str] = field(default_factory=list)
    state: dict = field(default_factory=lambda: {"stages": {}})  # this run's in-memory records, merged into state.json
    stage: str | None = None  # the stage running now
    failed: str | None = None  # the stage that failed in this run (``run`` stops there)
    events: Events = field(default_factory=Events)  # progress event stream (``rushes.events``): ctx.events.progress(...)
    model_notices: set[str] = field(default_factory=set)  # this run's model notices and markers (cleared by _run)
    no_signoff: bool = False  # ``rushes run --no-signoff``: the render does not wait for sign-offs (``rushes.signoff``)
    apply_take_profile: bool = True  # historical consumers can use their recorded resolved profile without current edits
    serial: bool = False  # ``rushes run --serial``: one stage at a time in STAGE_NAMES order (ADR 0020)
    _shared: dict = field(default_factory=dict, repr=False)  # what every stage's view of the run shares (caps)
    # called by the engine layer before an engine runs on a backend (``BoundEngine.attempt``): the runner re-admits the
    # stage on that backend's lane when it is not the one it was placed on (a remote worker's fallback, ADR 0020)
    on_backend: Callable[[Any, str], None] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Per-take profile values (edits.json ``profile``, written by ``rushes feedback apply`` or by hand) are
        layered over the profile here, so every command on this take (run, status, signoff, review-pack) sees the same
        values and the stage keys follow them through the normal cache."""
        if not self.apply_take_profile:
            return
        f = Path(self.take) / "edits.json"
        if f.exists():
            values = read_artifact(f, "edits").get("profile") or {}
            if values:
                from .profiles import with_take_values  # noqa: PLC0415

                self.profile = with_take_values(self.profile, values, "edits.json")

    @property
    def engines(self) -> "Engines":
        """``ctx.engines.select(family)``: profile picks the engine, licence gate applies, hardware picks the backend."""
        from .engines import Engines  # noqa: PLC0415

        return Engines(self)

    @property
    def work(self) -> Path:
        p = self.outdir / "work"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def out(self) -> Path:
        p = self.outdir / "out"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def w(self, name: str) -> Path:
        return self.work / name

    def o(self, name: str) -> Path:
        return self.out / name

    def p(self, key: str, default: Any = None) -> Any:
        return self.profile.get(key, default)

    def compute_threads(self) -> int:
        """This stage's scheduler share of the run's affinity/cgroup-capped CPU budget."""
        # Pool sizing changes throughput, not results, so keep its implementation outside stage code fingerprints.
        compute = importlib.import_module(".compute", __package__)
        host = compute.thread_count(self.p("hardware.threads", 0), reserve=self.p("hardware.reserve_cores", 1))
        return min(host, int(compute.share(default=host)))

    def remote_utilization(self, worker: str, sample: dict) -> None:
        recorder = self._shared.get("utilization_recorder")
        if recorder is not None:
            _utilization_call(self, recorder, "remote_sample", worker, sample, self.stage)

    @property
    def caps(self) -> dict:
        if self._caps is None:
            with STATE_LOCK:  # detected once per run, shared by every stage's view
                if "caps" not in self._shared:
                    from .hardware import detect  # noqa: PLC0415

                    # hardware.encode picks the encoder apart from hardware.accel (ADR 0020): probe unless it says cpu
                    self._shared["caps"] = detect(probe_encoders=self.p("hardware.encode", "auto") != "cpu")
            self._caps = self._shared["caps"]
        return self._caps

    def for_stage(self, name: str) -> "Ctx":
        """This run as stage ``name`` sees it: its own ``stage`` (overlay owner, engine records), everything else
        shared (profile, in-memory state, events, caps)."""
        c = copy.copy(self)
        c.stage = name
        return c

    def edits(self) -> dict:
        """Human/agent overrides in the take folder (edits.json, ``rushes.edits/2``: cut, keep, chapters, redact, overlays,
        thumbnail, shorts). v1 files are migrated; unknown fields and bad values are usage errors."""
        f = self.take / "edits.json"
        return read_artifact(f, "edits") if f.exists() else {}


STATE_SCHEMA = "rushes.state/2"


@functools.lru_cache(maxsize=None)
def tool_fingerprint(tool: str | None) -> str | None:
    """First line of ``<tool> -version`` (``--version`` for others), once per process; None when a stage uses none."""
    if not tool:
        return None
    try:
        for flag in ("-version", "--version"):
            first = (stderr_of([tool, flag]) or "").strip().splitlines()
            out = first[0] if first else ""
            if out and "unrecognized" not in out.lower():
                return out
    except OSError:
        pass
    return f"{tool}: not found"


def stage_enabled(ctx: Ctx, st: Stage) -> bool:
    """False when the profile switches the stage off (``<stage>.enabled = false``); stages without the key are on."""
    return ctx.p(f"{st.name}.enabled", True) is not False


def engine_in_use(ctx: Ctx, st: Stage) -> bool:
    """The stage has an engine family, is on, and this run's settings use the engine (transcribe: faster-whisper)."""
    return bool(st.engine) and stage_enabled(ctx, st) and (st.uses_engine is None or bool(st.uses_engine(ctx)))


def _engine_fp(ctx: Ctx, st: Stage) -> str | None:
    """The engine part of a stage key: None for a stage without an engine family, and for a disabled stage (it writes
    an empty record and runs no engine), so its key never selects an engine or asks a remote worker anything."""
    if not engine_in_use(ctx, st):
        return None
    try:
        bound = ctx.engines.select(st.engine, probe=True)  # never waits for (or fails on) a busy remote worker
        fp = bound.fingerprint()
        changed = bound.resolved_changes(ctx)  # "auto" values as resolved for the backend in front (remote included)
        return f"{fp}:{json.dumps(changed, sort_keys=True)}" if changed else fp
    except RushesError as e:
        return f"unavailable:{e.kind}"


def _file_id(p: Path) -> list[int] | None:
    try:
        st = p.stat()
    except OSError:
        return None
    return [st.st_size, st.st_mtime_ns] if p.is_file() else None


def _input_fps(ctx: Ctx, paths: list[Path], consumer: str | None = None) -> list[str]:
    """Input fingerprints (ADR 0005). Rushes (files outside the run folder) are hashed in full. A file a stage wrote is
    keyed by the producer's recorded stage key (``state.json`` ``files``), as long as the file is still the one that
    stage wrote (same size and mtime); otherwise, and for a stage's own earlier output (scan rewrites edl.json), the
    cheap size + head/tail content key.

    Small JSON artifacts are deliberately not keyed by their content: several are indexes of binary files they do not
    hash (matte.json lists work/matte/<range>.mkv; camoverlay and bokeh read the alphas through it), so an index that
    came out byte-identical over changed alphas must still re-run its consumers. The producer's key vouches for both."""
    paths = [Path(p) for p in paths]
    edits = Path(ctx.take) / "edits.json"
    is_rush = [p.is_file() and not p.is_relative_to(ctx.outdir) and p != edits for p in paths]
    hashes = iter(rush_hashes([p for p, r in zip(paths, is_rush) if r], hashes_memo(ctx.outdir)))
    produced = load_state(ctx).get("files") or {}
    out = []
    for p, r in zip(paths, is_rush):
        if r:
            out.append(f"{p.name}:{next(hashes)}")
            continue
        if p == edits:
            out.append(edits_fp(p))
            continue
        out.append(run_file_fp(ctx.outdir, produced, p, consumer))
    return out


def edits_fp(p: Path) -> str:
    """The key of the take's edits.json: its content without ``EDITS_KEY_EXCLUDED`` (a file that does not parse is
    keyed whole, so the stage that reads it reports the error)."""
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError):
        return fhash([p])
    if not isinstance(data, dict):
        return fhash([p])
    view = {k: v for k, v in data.items() if k not in EDITS_KEY_EXCLUDED}
    return "edits.json:" + hashlib.sha256(json.dumps(view, sort_keys=True).encode()).hexdigest()[:16]


def run_file_fp(outdir: Path, produced: dict, p: Path, consumer: str | None = None) -> str:
    """The input fingerprint of a non-rush file ``p`` as ``consumer`` sees it (``_input_fps``): its producer's recorded
    stage key while the file is still the one that stage wrote, else its content key."""
    rec = produced.get(p.relative_to(outdir).as_posix()) if p.is_relative_to(outdir) else None
    if rec and rec.get("stage") != consumer and rec.get("key") and rec.get("id") == _file_id(p):
        return f"{p.name}:{rec['stage']}:{rec['key']}"
    return fhash([p])


def _run_inputs(ctx: Ctx, st: Stage) -> dict[str, str]:
    """``relative path -> fingerprint`` of the run-folder inputs a stage ran on (recorded as ``inputs`` when it is
    done), so a reader can tell whether an input changed since without computing a key."""
    produced = load_state(ctx).get("files") or {}
    paths = [Path(p) for p in st.input_paths(ctx)]
    return {
        p.relative_to(ctx.outdir).as_posix(): run_file_fp(ctx.outdir, produced, p, st.name)
        for p in paths
        if p.is_relative_to(ctx.outdir) and p.is_file()
    }


def _ran_engine_fp(ctx: Ctx, st: Stage, record: dict) -> str | None:
    """The engine part of the key for what actually ran, when it is not what the key planned: the planned engine was
    a remote worker's (``remote:<backend>`` in front) and the stage record says the work ended on another engine or
    backend (a busy or failing worker: a local fallback, possibly a different local engine). None otherwise. A mixed
    result (some ranges on the worker, the rest here after a fallback) is keyed by the last engine and backend that
    ran, so it is redone on the worker once it is free."""
    if not st.engine:
        return None
    used = [e for e in record.get("engines") or [] if e.get("family") == st.engine]
    if not used:
        return None
    last = used[-1]
    try:
        planned = ctx.engines.select(st.engine, probe=True)
    except RushesError:
        return None
    if not planned.backend.startswith("remote:"):
        return None
    if last.get("engine") == planned.manifest.id and last.get("backend") == planned.backend:
        return None
    from .engines.ports import BoundEngine, port  # noqa: PLC0415

    eng = port(st.engine).engines().get(last.get("engine") or "")
    if eng is None:
        return f"ran:{last.get('engine')}:{last.get('backend')}"
    bound = BoundEngine(eng, (str(last.get("backend")),))
    fp = bound.fingerprint()
    changed = bound.resolved_changes(ctx)
    return f"{fp}:{json.dumps(changed, sort_keys=True)}" if changed else fp


def _planned_worker_busy(ctx: Ctx, st: Stage) -> bool:
    """The remote worker the stage key plans for is busy right now: its health answers busy (a gate's 503) or says
    ``busy`` (the worker's ``--busy-cmd``). Never waits."""
    if not st.engine:
        return False
    RemoteEngine = importlib.import_module("rushes.engines.remote").RemoteEngine

    try:
        bound = ctx.engines.select(st.engine, probe=True)
    except RushesError:
        return False
    return isinstance(bound.engine, RemoteEngine) and bool(bound.engine.client.busy_reason())


def cache_key(ctx: Ctx, st: Stage, engine_fp: str | None = None) -> str:
    """The stage key. ``engine_fp`` replaces the planned engine part (`_engine_fp`) with what actually ran."""
    values = ctx.profile.subset(st.reads)
    return stage_key(
        st.name,
        st.version,
        st.module or "rushes.pipeline",
        engine_fp if engine_fp is not None else _engine_fp(ctx, st),
        tool_fingerprint(st.tool),
        st.key_values(ctx, values) if st.key_values else values,
        _input_fps(ctx, st.input_paths(ctx), st.name),
    )


def _snapshot(ctx: Ctx) -> dict[str, list[int]]:
    """``relative path -> [size, mtime_ns]`` of every file under work/ and out/ (what a stage may have written)."""
    snap: dict[str, list[int]] = {}
    for top in ("work", "out"):
        d = ctx.outdir / top
        if not d.is_dir():
            continue
        for f in d.rglob("*"):
            fid = _file_id(f)
            if fid is not None:
                snap[f.relative_to(ctx.outdir).as_posix()] = fid
    return snap


def footprint_globs(ctx: Ctx, st: Stage) -> list[str]:
    """The stage's footprint as run-folder relative globs, with ``out/`` mapped to where this ctx writes it (a draft's
    shared stages hold out/ files back in work/draft/held/)."""
    try:
        out_rel = ctx.out.relative_to(ctx.outdir).as_posix()
    except ValueError:
        out_rel = "out"
    out_rel = "" if out_rel == "." else out_rel
    res = []
    for pat in st.footprint:
        if pat.startswith("out/"):
            res.append(f"{out_rel}/{pat[4:]}" if out_rel else pat[4:])
        else:
            res.append(pat)
    return res


def _record_produced(ctx: Ctx, name: str, key: str, before: dict[str, list[int]], st_: Stage | None = None) -> None:
    """Every file the stage wrote (new or changed since ``before``) inside its declared footprint is recorded as
    produced by it under ``key``. Sibling stages run at the same time (ADR 0020): a file outside the footprint is never
    this stage's (a missing declaration costs a content key for its consumers, never a wrong one)."""
    from .sched import matches  # noqa: PLC0415

    globs = footprint_globs(ctx, st_) if st_ is not None else None
    with STATE_LOCK:  # the snapshot too: one taken before a sibling recorded a new file would drop its record
        after = _snapshot(ctx)
        st = load_state(ctx)
        files = st.setdefault("files", {})
        for rel, fid in after.items():
            if before.get(rel) != fid and (globs is None or any(matches(g, rel) for g in globs)):
                files[rel] = {"stage": name, "key": key, "id": fid}
        for rel in [r for r in files if r not in after]:
            del files[rel]
        write_artifact(state_path(ctx), "state", st)


def state_path(ctx: Ctx) -> Path:
    return ctx.outdir / "state.json"


def load_state(ctx: Ctx) -> dict:
    p = state_path(ctx)
    fresh = {
        "schema": STATE_SCHEMA,
        "take": str(ctx.take),
        "profile": ctx.profile.name,
        "profile_values": ctx.profile.values,
        "created": now(),
        "stages": {},
        "history": [],
        "notes": [],
        "files": {},
    }
    if not p.exists():
        return fresh
    st = jload(p)
    # integer 2 was written by the first v0.2 builds (same layout); anything else: cache keys changed, every stage
    # re-runs (DESIGN 19, old run folders)
    if st.get("schema") not in (STATE_SCHEMA, 2):
        note = f"state schema {st.get('schema', 1)} -> {STATE_SCHEMA}: every stage re-runs"
        return {**fresh, "created": st.get("created", fresh["created"]), "history": st.get("history", []), "notes": [note]}
    # A later showcase must use the effective values of this run, including --set and per-take edits. The profile name
    # alone cannot reproduce a custom path or command-line override.
    st["profile_values"] = ctx.profile.values
    return st


def mark(ctx: Ctx, name: str, status: str, **info: Any) -> None:
    with STATE_LOCK:
        st = load_state(ctx)
        s = st["stages"].setdefault(name, {})
        s.pop("planned_key", None)  # set again only by a run whose result is keyed by a fallback (run_stage)
        s.update(status=status, at=now(), **info)
        st["history"].append(
            {"at": now(), "stage": name, "status": status, **{k: v for k, v in info.items() if k in ("note", "error")}}
        )
        st["history"] = st["history"][-500:]
        st["schema"] = STATE_SCHEMA
        write_artifact(state_path(ctx), "state", st)


def add_note(ctx: Ctx, note: str) -> None:
    """Append a line to state.json ``notes`` (under the state lock)."""
    with STATE_LOCK:
        cur = load_state(ctx)
        cur["notes"].append(note)
        write_artifact(state_path(ctx), "state", cur)


def run_stage(ctx: Ctx, st: Stage, force: bool = False, lane: str | None = None) -> bool:
    prev_running = running_stage()
    _RUNNING.stage = st.name
    try:
        return _run_stage(ctx, st, force, lane)
    finally:
        _RUNNING.stage = prev_running


def _run_stage(ctx: Ctx, st: Stage, force: bool, lane: str | None) -> bool:
    # every return below emits the terminal event (or run aborts it)
    ctx.events.stage_start(st.name, LAYERS.get(st.name), lane=lane)
    skip = ctx.p("stages.skip") or []
    if st.name in skip:
        overlays.clear(ctx, st.name)  # a skipped stage shows no overlay
        mark(ctx, st.name, "skipped", note="stages.skip")
        log(f"{st.name}: skipped (profile stages.skip)")
        if st.idle:
            st.idle(ctx)
        ctx.events.done("skip", note="stages.skip")
        return True
    key = cache_key(ctx, st)
    prev = load_state(ctx)["stages"].get(st.name, {})
    # a result made by a local fallback while the planned remote worker was busy is keyed by what ran; it stands for
    # the planned key as long as that worker is still busy (no CPU re-run per run), and is redone once it is free
    if prev.get("planned_key") == key and prev.get("key") != key and _planned_worker_busy(ctx, st):
        key = prev["key"]
    have_outputs = all((ctx.outdir / o).exists() for o in st.outputs)
    have_outputs &= all((ctx.outdir / o).exists() for o in prev.get("made") or [])  # outputs a run chose to write
    if have_outputs and prev.get("status") == "done" and prev.get("key") == key and not force:
        bad = [r for o in st.outputs if (r := stale_reason(ctx.outdir / o))]
        if bad:  # a corrupt or invalid artifact is a cache miss, not a failure
            have_outputs = False
            add_note(ctx, f"{st.name}: re-running, output unusable ({bad[0]})")
            log(f"{st.name}: output unusable ({bad[0]}); re-running")
    if not force and prev.get("status") == "done" and prev.get("key") == key and have_outputs:
        log(f"{st.name}: cached")
        if st.idle:
            st.idle(ctx)
        ctx.events.done("hit")
        return True
    if st.share and not force and _from_store(ctx, st, key):
        return True
    if st.name == "render" and not _signoff_gate(ctx):
        return False
    mark(ctx, st.name, "running")
    overlays.clear(ctx, st.name)  # the stage registers its overlays afresh: one it no longer places vanishes
    before = _snapshot(ctx)
    t = time.time()
    recorder = ctx._shared.get("utilization_recorder")
    if recorder is not None:
        recording, _ = _utilization_call(ctx, recorder, "stage_start", st.name)
        if not recording:
            recorder = None
    log(f"{st.name}: start")
    ctx.stage = st.name
    ctx.state.setdefault("stages", {}).pop(st.name, None)
    try:
        st.fn(ctx)
        ok, err, info = True, None, {}
    except RushesError as e:  # StageFailed, EngineError, licence_blocked, ...
        ok, err, info = False, str(e), {"kind": e.envelope_kind, "fix": e.fix}
    except KeyboardInterrupt:  # Ctrl-C: record it (never leave "running" behind), then let the CLI report it
        ctx.stage = None
        mark(ctx, st.name, "failed", key=None, secs=round(time.time() - t, 1), error="interrupted", kind="interrupted")
        raise
    except Exception as e:  # noqa: BLE001
        ok, err, info = (
            False,
            f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=6)}",
            {"kind": "internal", "fix": "read the traceback in state.json, then report a bug"},
        )
    finally:
        ctx.stage = None
        if recorder is not None:
            _utilization_call(ctx, recorder, "stage_end", st.name)
    secs = round(time.time() - t, 1)
    if cancelled(ctx):  # the run was interrupted while this stage worked: nothing of it is kept or announced
        mark(ctx, st.name, "failed", key=None, secs=secs, error="interrupted", kind="interrupted")
        return False
    info = {**ctx.state["stages"].get(st.name, {}), **info}  # engine, backend, fallbacks recorded by ctx.engines
    if ok:
        # post-run key: a stage may rewrite an input (scan -> edl)
        key = cache_key(ctx, st)
        ran = _ran_engine_fp(ctx, st, info)
        if ran is not None:  # a fallback away from the planned remote worker: key the result by what ran
            info = {**info, "planned_key": key}
            key = cache_key(ctx, st, ran)
        mark(ctx, st.name, "done", key=key, secs=secs, inputs=_run_inputs(ctx, st), **info)
        _record_produced(ctx, st.name, key, before, st)
        if st.share:
            from . import stage_store  # noqa: PLC0415

            stage_store.save(ctx, st.name, key, _produced_by(ctx, st.name, key), info)
        log(f"{st.name}: done in {secs}s")
        ctx.events.done("miss")
    else:
        mark(ctx, st.name, "failed", key=None, secs=secs, error=(err or "")[:2000], **info)
        log(f"{st.name}: FAILED in {secs}s: {err}")
        ctx.events.error(info.get("kind") or "stage_failed", err or "", info.get("fix") or "")
    return ok


def _produced_by(ctx: Ctx, name: str, key: str) -> list[str]:
    files = load_state(ctx).get("files") or {}
    return sorted(r for r, rec in files.items() if rec.get("stage") == name and rec.get("key") == key)


def _from_store(ctx: Ctx, st: Stage, key: str) -> bool:
    """A cache miss in this run folder that another profile of the take already made (the take-level store, ADR
    0020): copy it in, record it as this stage's under ``key``, report a cache hit."""
    from . import stage_store  # noqa: PLC0415

    before = _snapshot(ctx)
    rec = stage_store.restore(ctx, st.name, key)
    if rec is None:
        return False
    if any(stale_reason(ctx.outdir / o) for o in st.outputs) or not all((ctx.outdir / o).exists() for o in st.outputs):
        return False
    mark(ctx, st.name, "done", key=key, secs=0.0, inputs=_run_inputs(ctx, st), note="take store", **rec)
    _record_produced(ctx, st.name, key, before, st)
    log(f"{st.name}: from the take store (another profile of this take made it with the same key)")
    ctx.events.done("hit", note="take store")
    return True


def _signoff_gate(ctx: Ctx) -> bool:
    """The render is about to run: with ``review.signoff`` on it needs cut, look and package signed for the current
    stage keys (``rushes.signoff``), unless ``--no-signoff`` (noted, with what the gate would have said). A refusal
    marks the render ``held`` and keeps its recorded key: the master on disk is still the one that key made."""
    from . import signoff  # noqa: PLC0415

    if not signoff.enforced(ctx):
        return True
    if ctx.no_signoff:
        bad = signoff.holding(ctx)
        said = (
            f"the gate would have held it: {signoff.describe(bad)}"
            if bad
            else "all three signed, the gate would not have held it"
        )
        add_note(ctx, f"{now()} render: started with --no-signoff; {said}")
        log(f"render: --no-signoff; {said}")
        return True
    err = signoff.gate(ctx)
    if err is None:
        return True
    mark(ctx, "render", "held", error=err.message, kind=err.kind, fix=err.fix)
    log(f"render: held: {err.message}")
    return False


def run(ctx: Ctx, start: str | None = None, stop: str | None = None, force: bool = False, only: list[str] | None = None) -> bool:
    lock = RunLock(ctx.outdir)
    try:
        lock.__enter__()
    except RushesError as e:  # another run holds the folder: say so on the event stream, never touch its events file
        names = only or STAGE_NAMES[STAGE_NAMES.index(start or STAGE_NAMES[0]) : STAGE_NAMES.index(stop or STAGE_NAMES[-1]) + 1]
        ctx.events.refused(ctx.outdir, names, e, take=str(ctx.take), profile=ctx.profile.name)
        raise
    try:
        # the take's edits.json, shared with every profile: no feedback apply rewrites it while this run reads it
        with _edits_lock(ctx):
            from .draft_held import promote_held  # noqa: PLC0415 - out/ files a draft held back (v0.3 R1)

            promote_held(ctx)
            ctx._shared.pop("qa_heal", None)
            ok = _run(ctx, start, stop, force, only)
            heal = ctx._shared.pop("qa_heal", None)
            if ok or not heal or ctx.p("review.signoff", False):
                return ok
            jsave(ctx.w("qa-heal.json"), heal)
            restart = "cut" if heal.get("edges") else "graphics"
            retry_stop = max(only, key=STAGE_NAMES.index) if only else stop
            log(f"qa: repairing {', '.join(sorted(heal))} once; re-running {restart} onward through {retry_stop or 'the run'}")
            ctx.events.notice(
                "notice",
                f"QA repaired {', '.join(sorted(heal))} automatically and is re-checking once",
            )
            return _run(ctx, restart, retry_stop, False, None)
    finally:
        _release_when_done(lock, stragglers(ctx))


@contextmanager
def run_lock(outdir: Path, *ctxs: Ctx) -> Iterator[RunLock]:
    """Hold ``outdir``'s run lock around ``_run`` calls on ``ctxs`` (``rushes draft``): released at the end, or, when
    an interrupted ``_run`` left stage threads behind, only once they have ended (``_release_when_done``)."""
    lock = RunLock(outdir)
    lock.__enter__()
    try:
        yield lock
    finally:
        _release_when_done(lock, [t for c in ctxs for t in stragglers(c)])


def stragglers(ctx: Ctx) -> list:
    """Stage threads an interrupted ``_run`` on ``ctx`` could not join in time."""
    return list(ctx._shared.get("stragglers") or [])


def _release_when_done(lock: RunLock, threads: list) -> None:
    """Release the run lock now, or, when an interrupted run left stage threads that did not end in time (a long C
    call: ONNX, OpenCV), from a reaper once they have: no second run may start in the folder while they can still write
    there. The reaper is not a daemon thread, so the process waits for it on exit; a second Ctrl-C ends the process,
    and its threads and lock with it."""
    alive = [t for t in threads if t.is_alive()]
    if not alive:
        lock.__exit__(None, None, None)
        return
    log(f"run: waiting for {', '.join(t.name for t in alive)} to end before the run folder is free (Ctrl-C again to quit now)")

    def reap() -> None:
        for t in alive:
            t.join()
        lock.__exit__(None, None, None)

    threading.Thread(target=reap, name="rushes-run-reaper", daemon=False).start()


def schedule_mode(ctx: Ctx) -> str:
    """``serial`` (``--serial``, ``hardware.schedule = "serial"``, ``RUSHES_SERIAL=1``) or ``dag`` (ADR 0020)."""
    if ctx.serial or os.environ.get("RUSHES_SERIAL") == "1" or ctx.p("hardware.schedule", "dag") == "serial":
        return "serial"
    return "dag"


def run_graph(ctx: Ctx, stages: dict[str, Stage], names: list[str]) -> dict[str, set[str]]:
    """The derived graph restricted to this run's stages (a dependency outside the run counts as finished)."""
    from .sched import restrict  # noqa: PLC0415

    return restrict(stage_graph(ctx.profile, stages), names)


def cpu_slots(ctx: Ctx) -> int:
    """``hardware.parallel``: stages at once on this machine's CPU lane; 0 = a quarter of the cores, 1 to 4."""
    n = int(ctx.p("hardware.parallel", 0) or 0)
    return n if n > 0 else max(1, min(4, ctx.compute_threads() // 4))


def placement(ctx: Ctx, st: Stage):  # noqa: ANN201 - rushes.sched.Placement
    """The lane a stage runs on and the memory it claims here (ADR 0020). An engine stage goes where its engine
    selection (the one its cache key uses) puts it; render and shorts where their encoder is; the rest on the CPU."""
    from .sched import Placement  # noqa: PLC0415

    if st.name in (ctx.p("stages.skip") or []) or not stage_enabled(ctx, st):
        return Placement("cpu", 0.0, free=True, cost=st.cpu_cost)
    if engine_in_use(ctx, st):
        try:
            bound = ctx.engines.select(st.engine, probe=True)
        except RushesError:
            return Placement("cpu", st.mem_gb, cost=st.cpu_cost)
        # a busy or unreachable worker hands the stage to a local backend (or another local engine) at run time: the
        # engine layer reports the backend it is about to use (ctx.on_backend) and the runner re-admits the stage there
        return backend_placement(ctx, bound, bound.backend, cost=st.cpu_cost)
    if st.name in ("render", "shorts"):
        from .hardware import delivery_encoder  # noqa: PLC0415

        try:
            codec = str(ctx.p("hardware.codec", "h264"))
            accel, _ = delivery_encoder(encode_choice(ctx), str(ctx.p("hardware.accel", "auto")), codec, ctx.caps)
        except Exception:  # noqa: BLE001 - placement never fails a run
            accel = "cpu"
        return Placement("cpu" if accel == "cpu" else f"gpu:{accel}", st.mem_gb, cost=st.cpu_cost)
    return Placement("cpu", st.mem_gb, cost=st.cpu_cost)


def backend_placement(ctx: Ctx, bound: Any, backend: str, *, cost: int = 1):  # noqa: ANN201 - rushes.sched.Placement
    """The lane and the local memory claim of ``bound`` (a BoundEngine) running on ``backend``: a remote worker's lane
    claims almost nothing here; a local backend the engine's own peak (``mem_gb``). Most engines share one model
    across their threads; engines that own one model per inference worker additionally declare a per-thread claim."""
    from .engines.ports import device_label  # noqa: PLC0415
    from .sched import Placement  # noqa: PLC0415

    if backend.startswith("remote:"):
        return Placement(device_label(bound.engine, backend), 0.25, cost=cost)
    mem = float(bound.manifest.mem_gb)
    # MediaPipe owns one model per inference worker. Its manifest is the one-instance claim; conservatively scale the
    # scheduler claim with the stage share (the engine splits roughly half of that share to instances).
    per_thread = mem / 2 if backend == "cpu" and getattr(bound.manifest, "id", "") == "matte/mediapipe" else 0.0
    return Placement("cpu" if backend == "cpu" else f"gpu:{backend}", mem, cost=cost, mem_per_thread_gb=per_thread)


HEAVY_ENGINE_FAMILIES = frozenset({"matte", "depth", "asr"})


def _cold_start_remote(ctx: Ctx, stages: dict[str, Stage], names: list[str]):  # noqa: ANN201 - remote.Client | None
    """Give one configured worker its bounded cold-start window before any heavy stage chooses a lane."""
    heavy = [st.engine for n in names if (st := stages[n]).engine in HEAVY_ENGINE_FAMILIES and engine_in_use(ctx, st)]
    if not heavy or ctx.p("hardware.remote", "auto") == "off" or ctx.p("hardware.accel", "auto") == "cpu":
        return None
    remote_api = importlib.import_module("rushes.engines.remote")
    try:
        cfg = remote_api.config_from_env()
    except (OSError, ValueError) as e:
        log(f"remote: invalid configuration during preflight ({e})")
        return None
    if cfg is None:
        return None
    allowed = set(ctx.p("hardware.remote_families") or ())
    if allowed and not allowed.intersection(heavy):
        return None
    if cfg.families is not None and not cfg.families.intersection(heavy):
        return None
    client = remote_api.shared_client(cfg)
    client.blocked_engines.clear()  # a later run rechecks a worker on which models may have been fetched meanwhile

    def waiting(e: RushesError, pause: float, elapsed: float) -> None:
        log(
            f"remote: worker cold-starting ({e.message}); retry in {pause:g}s "
            f"({elapsed:g}s elapsed, hardware.remote_cold_start_s)"
        )

    try:
        client.wait_for_cold_start(float(ctx.p("hardware.remote_cold_start_s", 90) or 0), waiting)
    except RushesError:
        pass  # the shared client's final unavailable answer makes all following selections local
    return client


def _plan_model(ctx: Ctx, bound: Any, backend: str) -> tuple[str, tuple[str, ...], dict]:
    """Display model, registry model ids and resolved params for one concrete engine/backend candidate."""
    from .engines.ports import required_models  # noqa: PLC0415

    params = bound.params(ctx, backend, record=False)
    ids = required_models(bound.engine, params, backend)
    if bound.manifest.id == "asr/faster-whisper":
        return str(ctx.p("transcribe.model", "small") or "small"), (), params
    return (ids[0] if len(ids) == 1 else ", ".join(ids) if ids else "none"), ids, params


def _plan_candidate(ctx: Ctx, bound: Any, backend: str) -> tuple[dict, tuple[str, ...]]:
    from .engines.ports import device_label  # noqa: PLC0415

    model, ids, params = _plan_model(ctx, bound, backend)
    return (
        {
            "engine": bound.manifest.id,
            "backend": backend,
            "lane": device_label(bound.engine, backend),
            "model": model,
            "params": params,
            "available": True,
        },
        ids,
    )


def _ensure_preflight_models(ctx: Ctx, stage_name: str, candidates: list[tuple[dict, tuple[str, ...]]]) -> None:
    """Verify/fetch every registry model a possible local fallback needs, before stage threads start."""
    from . import models  # noqa: PLC0415

    checked: set[str] = set()
    for candidate, ids in candidates:
        if candidate["backend"].startswith("remote:"):
            continue
        for model in ids:
            if model in checked:
                continue
            checked.add(model)
            try:
                models.model_path(model)
                continue
            except RushesError:
                pass
            fix = f"rushes models fetch {model}"
            if not ctx.p("models.auto_fetch_core", False):
                err = StageFailed(
                    f"{stage_name} preflight: model {model} is not downloaded",
                    kind="missing_tool",
                    fix=fix,
                )
                err.stage = stage_name
                raise err
            try:
                models.fetch(model)
                candidate["fetched"] = True
                log(f"{stage_name} preflight: fetched {model} (models.auto_fetch_core)")
            except RushesError as e:
                err = StageFailed(
                    f"{stage_name} preflight: could not fetch model {model}: {e.message}",
                    kind=e.envelope_kind,
                    fix=e.fix or fix,
                )
                err.stage = stage_name
                raise err from e


def preflight_plan(ctx: Ctx, stages: dict[str, Stage], names: list[str]) -> dict[str, dict]:
    """Resolve heavy stages' engines, concrete models and every possible lane before ingest or any stage starts."""
    client = _cold_start_remote(ctx, stages, names)
    cold = dict(getattr(client, "cold_start", {})) if client is not None else {}
    out: dict[str, dict] = {}
    ctx._shared["stage_plan"] = out
    for name in names:
        st = stages[name]
        if st.engine not in HEAVY_ENGINE_FAMILIES or not engine_in_use(ctx, st):
            continue
        sctx = ctx.for_stage(name)
        bound = sctx.engines.select(st.engine)
        rejected: list[dict] = []

        # The worker advertises fetched registry models per engine. An absent field is an older/test manifest whose
        # availability is unknown; an explicit list is authoritative.
        remote_engine = getattr(bound.engine, "client", None)
        if remote_engine is not None:
            for backend in [b for b in bound.backends if b.startswith("remote:")]:
                candidate, ids = _plan_candidate(sctx, bound, backend)
                try:
                    info = (remote_engine.health_or_known().get("engines") or {}).get(bound.manifest.id) or {}
                except RushesError:
                    info = {}
                advertised = info.get("models")
                missing = [model for model in ids if isinstance(advertised, list) and model not in advertised]
                if missing:
                    fix = "; ".join(f"rushes models fetch {model}" for model in missing)
                    reason = f"remote worker lacks model {', '.join(missing)}"
                    candidate.update(available=False, reason=reason, fix=f"run on the worker: {fix}")
                    rejected.append(candidate)
                    remote_engine.blocked_engines[bound.manifest.id] = reason
                    log(f"{name} preflight: {reason}; planning a local lane ({candidate['fix']})")
                    bound = sctx.engines.select(st.engine)
                    break

        candidates = [_plan_candidate(sctx, bound, backend) for backend in bound.backends]
        if bound.local is not None:
            candidates += [_plan_candidate(sctx, bound.local, backend) for backend in bound.local.backends]
        primary = candidates[0][0]
        decision = "remote" if primary["backend"].startswith("remote:") else "local"
        if rejected:
            decision = "local_remote_model_missing"
        elif cold.get("decision") == "local":
            decision = "local_after_cold_start"
        plan = {
            **primary,
            "family": st.engine,
            "decision": decision,
            "waited_s": float(cold.get("waited_s") or 0.0),
            "attempts": int(cold.get("attempts") or 0),
            "candidates": [*rejected, *(candidate for candidate, _ids in candidates)],
        }
        if cold.get("reason"):
            plan["remote_reason"] = cold["reason"]
        out[name] = plan
        _ensure_preflight_models(ctx, name, candidates)
    return out


def cancel_run(ctx: Ctx) -> None:
    """Mark the run (every stage's view of it) cancelled: a stage that returns afterwards records "interrupted"."""
    ctx._shared["cancelled"] = True
    for cancel in list(ctx._shared.get("cancel_hooks") or ()):
        try:
            cancel()
        except Exception:  # noqa: BLE001 - one failing cancel hook must not leave the others running
            pass


def cancelled(ctx: Ctx) -> bool:
    return bool(ctx._shared.get("cancelled"))


def stop_threads(ex: Any, children: Any, timeout: float = 30.0) -> list[str]:
    """After an interruption reached the main thread: refuse new processes from the run's threads, kill the ones they
    started (ffmpeg, plugins and their groups), and join every stage and placement thread, so nothing of this run is
    still going when the run lock is released. The threads still alive after ``timeout`` (the run lock waits for them).

    Only this run's processes go (its ``Children``, plugins included: they start from its stage threads); the
    process-wide plugin registry (``subprocess_adapter.kill_live``) is for the signal handler about to end the process,
    never for one run among several in one interpreter (``rushes serve``)."""
    children.cancel()
    return ex.stop(timeout)


def encode_choice(ctx: Ctx) -> str:
    """``hardware.encode`` (the delivery encoder, ADR 0020 / finding 23): ``auto`` is the best working local one."""
    return str(ctx.p("hardware.encode", "auto") or "auto")


class Schedule:
    """work/schedule.json (``rushes.schedule/1``): per stage its lane, state, what it waits on, start and end."""

    def __init__(self, ctx: Ctx, names: list[str], deps: dict[str, set[str]], mode: str, plans: dict[str, dict] | None = None):
        self.ctx = ctx
        plans = plans or {}
        self.doc = {
            "schema": "rushes.schedule/1",
            "mode": mode,
            "deps": {n: sorted(deps.get(n, ())) for n in names},
            "stages": {
                n: {
                    "state": "pending",
                    "lane": (plans.get(n) or {}).get("lane"),
                    "waits_on": [],
                    "start": None,
                    "end": None,
                    "engine": (plans.get(n) or {}).get("engine"),
                    "model": (plans.get(n) or {}).get("model"),
                    "decision": (plans.get(n) or {}).get("decision"),
                    "waited_s": float((plans.get(n) or {}).get("waited_s") or 0.0),
                }
                for n in names
            },
        }
        self.lock = threading.Lock()
        self.write()

    def update(self, name: str, state: str, pl: Any, waits: list[str]) -> None:
        with self.lock:
            rec = self.doc["stages"][name]
            rec["state"] = state
            rec["waits_on"] = list(waits) if state == "waiting" else []
            if pl is not None:
                rec["lane"] = pl.lane
            if state == "running":
                rec["start"] = round(time.time(), 3)
            elif state in ("done", "failed", "cancelled"):
                rec["end"] = round(time.time(), 3)
            self.write()
        if state == "waiting":
            self.ctx.events.waiting(name, list(waits), lane=pl.lane if pl is not None else None)

    def write(self) -> None:
        from .cache import atomic_write  # noqa: PLC0415

        try:
            with atomic_write(self.ctx.w(SCHEDULE_FILE)) as tmp:
                tmp.write_text(json.dumps(self.doc, indent=1))
        except OSError as e:  # the schedule is for people and the GUI: never fail a run over it
            log(f"schedule: cannot write work/{SCHEDULE_FILE} ({e})")


def load_schedule(outdir: Path) -> dict:
    """The last run's work/schedule.json, or {}."""
    try:
        return json.loads((Path(outdir) / "work" / SCHEDULE_FILE).read_text())
    except (OSError, ValueError):
        return {}


def _missing_inputs(ctx: Ctx, stages: dict[str, Stage], name: str, waiting_for: set[str]) -> list[str]:
    """What ``name`` waits for: the files its needs share with the unfinished stages it depends on."""
    from .sched import overlap  # noqa: PLC0415

    needs = stages[name].need_list(ctx.profile)
    out = [n for n in needs if any(overlap(n, m) for d in waiting_for for m in stages[d].footprint)]
    return out or sorted(waiting_for)


def _edits_lock(ctx: Ctx) -> contextlib.AbstractContextManager:
    """``EditsLock`` shared on the take folder (none when the take is not a folder)."""
    from .cache import EditsLock  # noqa: PLC0415

    return EditsLock(ctx.take, shared=True) if Path(ctx.take).is_dir() else contextlib.nullcontext()


def _run(ctx: Ctx, start: str | None, stop: str | None, force: bool, only: list[str] | None) -> bool:
    from .hardware import max_memory_gb  # noqa: PLC0415
    from .sched import Executor, lane_kind  # noqa: PLC0415

    stages = load_stages()
    names = only or STAGE_NAMES[STAGE_NAMES.index(start or STAGE_NAMES[0]) : STAGE_NAMES.index(stop or STAGE_NAMES[-1]) + 1]
    mode = schedule_mode(ctx)
    deps = run_graph(ctx, stages, names)
    ctx.failed = None
    ctx.model_notices.clear()  # run-scoped: notices told, failed auto-fetches, what transcribe's aligner found
    ctx._shared.pop("cancelled", None)  # a Ctx reused for another run (serve) starts uncancelled
    ctx._shared.pop("cancel_hooks", None)
    ctx._shared.pop("stragglers", None)
    ctx._shared.pop("utilization", None)
    ctx._shared.pop("utilization_recorder", None)
    ctx._shared.pop("utilization_warning", None)
    try:
        plans = preflight_plan(ctx, stages, names)
    except RushesError as e:
        plans = ctx._shared.get("stage_plan") or {}
        ctx.failed = e.stage or next(iter(plans), names[0] if names else None)
        ctx.events.start_run(
            ctx.outdir,
            names,
            take=str(ctx.take),
            profile=ctx.profile.name,
            mode=mode,
            deps={n: sorted(deps[n]) for n in names},
            stage_plan=plans,
        )
        sched = Schedule(ctx, names, deps, mode, plans)
        if ctx.failed in sched.doc["stages"]:
            sched.update(ctx.failed, "failed", None, [])
        if ctx.failed:
            mark(
                ctx, ctx.failed, "failed", key=None, secs=0.0, error=e.message, kind=e.envelope_kind, fix=e.fix, phase="preflight"
            )
        ctx.events.end_run(False, ctx.failed)
        return False
    ctx.events.start_run(
        ctx.outdir,
        names,
        take=str(ctx.take),
        profile=ctx.profile.name,
        mode=mode,
        deps={n: sorted(deps[n]) for n in names},
        stage_plan=plans,
    )
    recorder = None
    if bool(ctx.p("hardware.utilization", True)):
        # Sampling is run diagnostics, not stage output or stage-key material.
        try:
            Recorder = importlib.import_module(".utilization", __package__).Recorder
            recorder = Recorder(allotted=ctx.compute_threads())
            ctx._shared["utilization_recorder"] = recorder
            started, _ = _utilization_call(ctx, recorder, "start")
            if not started:
                recorder = None
        except Exception as e:  # noqa: BLE001 - diagnostics must never fail production work
            if not ctx._shared.get("utilization_warning"):
                log(f"WARNING: utilization recording disabled during setup ({type(e).__name__}: {e})")
                ctx._shared["utilization_warning"] = True
            recorder = None
    else:
        ctx.w("utilization.json").unlink(missing_ok=True)
    sched = Schedule(ctx, names, deps, mode, plans)
    ok = False

    def one(n: str, pl: Any) -> bool:
        sctx = ctx if mode == "serial" else ctx.for_stage(n)
        if mode == "serial":
            ctx.failed = n
        sctx.on_backend = lambda bound, b: ex.relane(n, backend_placement(ctx, bound, b, cost=stages[n].cpu_cost))
        try:
            compute = importlib.import_module(".compute", __package__)
            with compute.share(pl.threads or ctx.compute_threads()):
                return run_stage(sctx, stages[n], force=force and (not only or n in only), lane=pl.lane)
        finally:
            sctx.on_backend = None

    slots = cpu_slots(ctx)
    children = procs.Children()  # what the stage and placement threads start (an interruption stops them)
    ex = Executor(
        names,
        deps,
        lambda n: placement(ctx, stages[n]),
        one,
        slots=lambda lane: slots if lane_kind(lane) == "cpu" else 1,
        budget_gb=max_memory_gb(ctx.p("hardware.max_memory_gb", 0)),
        budget_threads=ctx.compute_threads(),
        serial=mode == "serial",
        on_state=sched.update,
        missing=lambda n, w: _missing_inputs(ctx, stages, n, w),
        thread_init=children.bind,
    )
    try:
        out = ex.run()
        ctx.failed = out.failed
        ok = out.ok
        return ok
    except BaseException as e:  # the open stages get their error events; the exception goes on to the CLI
        if mode == "dag":
            # the stage and placement threads never see the interruption (it reaches the main thread only): cancel,
            # kill what they started and join them before the run lock is released (a second run cannot race them)
            running = list(ex.running())
            cancel_run(ctx)
            alive = stop_threads(ex, children)
            ctx._shared["stragglers"] = alive  # run() holds the lock until they end
            ctx.failed = ctx.failed or ex.failed or (running[0] if running else None)
            done_now = {k for k, r in load_state(ctx)["stages"].items() if r.get("status") == "done"}
            for n in [r for r in running if r not in done_now]:  # never leave "running" behind
                mark(ctx, n, "failed", key=None, error="interrupted" if isinstance(e, KeyboardInterrupt) else str(e)[:2000],
                     kind="interrupted" if isinstance(e, KeyboardInterrupt) else "internal")  # fmt: skip
        ctx.events.abort(e)
        raise
    finally:
        if recorder is not None and ctx._shared.get("utilization_recorder") is recorder:
            from .artifacts import write_artifact  # noqa: PLC0415

            finished, report = _utilization_call(ctx, recorder, "finish")
            if finished and isinstance(report, dict):
                try:
                    write_artifact(ctx.w("utilization.json"), "utilization", report)
                    ctx._shared["utilization"] = report
                except Exception as e:  # noqa: BLE001 - diagnostics must never fail production work
                    if not ctx._shared.get("utilization_warning"):
                        log(f"WARNING: utilization report disabled while writing ({type(e).__name__}: {e})")
                        ctx._shared["utilization_warning"] = True
            ctx._shared.pop("utilization_recorder", None)
        ctx.events.end_run(ok, ctx.failed)
