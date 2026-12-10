"""The stage runner.

Stages run in layers, most fundamental first, and nothing is derived from a master that failed its QA gate:

  1 source   ingest -> analyze (face track, screen activity)
  2 words    transcribe -> retakes -> plan -> cut (EDL, validated)
  3 safety   scan (secrets / personal data on what is kept) before any pixels are finished
  4 picture  picture -> audio -> matte -> skin -> bokeh -> moves -> camoverlay -> graphics -> chapterstrip -> captions -> sfx -> render (the master)
  5 gate     qa (deterministic gates on the master)
  6 derived  package -> thumbnails -> shorts        (publish is a separate, explicit command)

Each stage is cached on a key made of: its code, the files it reads, and exactly the profile keys it reads. Edit one
profile key and re-run: only the stages that read it (and the stages whose inputs they change) run again.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib
import inspect
import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from . import overlays
from .artifacts import read_artifact, stale_reason, write_artifact
from .cache import RunLock, hashes_memo, rush_hashes, stage_key
from .contract import RushesError
from .events import Events
from .profiles import Profile
from .util import fhash, jload, log, now, stderr_of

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
    "audio",
    "matte",
    "skin",
    "bokeh",
    "moves",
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

    Enabled means ``<stage>.enabled = true`` and not listed in ``stages.skip``. None means the render fast path."""
    skip = set(ctx.p("stages.skip") or [])
    on = [n for n in MEZZANINE_STAGES if n not in skip and bool(ctx.p(f"{n}.enabled", False))]
    return on[-1] if on else None


def writes_mezzanine(ctx: "Ctx", stage_name: str) -> bool:
    """True when ``stage_name`` must write work/mezz/<piece>.mkv (it is the last enabled pixel-changing stage)."""
    return mezzanine_writer(ctx) == stage_name


def mezzanine_path(ctx: "Ctx", k: int) -> Path:
    """work/mezz/<piece>.mkv for piece index ``k`` of the EDL: exactly f1 - f0 frames at the output rate (written
    through ``rushes.mezzanine.write_piece``, listed in work/mezz.json)."""
    from .mezzanine import piece_path  # noqa: PLC0415

    return piece_path(ctx, k)


MEZZANINE_KEYS = ["stages.skip", *(f"{n}.enabled" for n in MEZZANINE_STAGES)]


# A stage input in the take folder: the edits file people and agents write (``inputs=[..., TAKE_EDITS]``). Every stage
# that calls ``ctx.edits()`` declares it, so editing edits.json re-runs exactly those stages.
TAKE_EDITS = "<take>/edits.json"
# edits.json sections a stage reads through its own keyed copy, left out of the file's key for every other stage:
# a camera-move veto (``moves``, the moves stage's work/edits_moves.json) or a B-roll veto (``broll``, the broll
# stage's work/edits_broll.json) re-runs no stage that reads the rest
EDITS_KEY_EXCLUDED = ("moves", "broll")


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
    idle: Callable[["Ctx"], Any] | None = None  # called when the stage does not run (cache hit, stages.skip)

    def input_paths(self, ctx: "Ctx") -> list[Path]:
        if callable(self.inputs):
            return list(self.inputs(ctx))
        return [ctx.take / p.removeprefix("<take>/") if p.startswith("<take>/") else ctx.outdir / p for p in self.inputs]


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
    idle: Callable | None = None,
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
            idle,
        )
        return fn

    return deco


def load_stages() -> dict[str, Stage]:
    for m in MODULES.values():
        importlib.import_module(f"rushes.stages.{m}")
    return {n: REGISTRY[n] for n in STAGE_NAMES}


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

    @property
    def caps(self) -> dict:
        if self._caps is None:
            from .hardware import detect  # noqa: PLC0415

            accel = self.p("hardware.accel", "auto")
            self._caps = detect(probe_encoders=accel not in ("cpu",))
        return self._caps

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


def _engine_fp(ctx: Ctx, st: Stage) -> str | None:
    """The engine part of a stage key: None for a stage without an engine family, and for a disabled stage (it writes
    an empty record and runs no engine), so its key never selects an engine or asks a remote worker anything."""
    if not st.engine or not stage_enabled(ctx, st):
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
    hash (matte.json lists work/matte/<piece>.mkv; camoverlay and bokeh read the alphas through it), so an index that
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
    from .engines.remote import RemoteEngine  # noqa: PLC0415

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


def _record_produced(ctx: Ctx, name: str, key: str, before: dict[str, list[int]]) -> None:
    """Every file the stage wrote (new or changed since ``before``) is recorded as produced by it under ``key``."""
    after = _snapshot(ctx)
    st = load_state(ctx)
    files = st.setdefault("files", {})
    for rel, fid in after.items():
        if before.get(rel) != fid:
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


def run_stage(ctx: Ctx, st: Stage, force: bool = False) -> bool:
    ctx.events.stage_start(st.name, LAYERS.get(st.name))  # every return below emits the terminal event (or run aborts it)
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
            cur = load_state(ctx)
            cur["notes"].append(f"{st.name}: re-running, output unusable ({bad[0]})")
            write_artifact(state_path(ctx), "state", cur)
            log(f"{st.name}: output unusable ({bad[0]}); re-running")
    if not force and prev.get("status") == "done" and prev.get("key") == key and have_outputs:
        log(f"{st.name}: cached")
        if st.idle:
            st.idle(ctx)
        ctx.events.done("hit")
        return True
    if st.name == "render" and not _signoff_gate(ctx):
        return False
    mark(ctx, st.name, "running")
    overlays.clear(ctx, st.name)  # the stage registers its overlays afresh: one it no longer places vanishes
    before = _snapshot(ctx)
    t = time.time()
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
    secs = round(time.time() - t, 1)
    info = {**ctx.state["stages"].get(st.name, {}), **info}  # engine, backend, fallbacks recorded by ctx.engines
    if ok:
        # post-run key: a stage may rewrite an input (scan -> edl)
        key = cache_key(ctx, st)
        ran = _ran_engine_fp(ctx, st, info)
        if ran is not None:  # a fallback away from the planned remote worker: key the result by what ran
            info = {**info, "planned_key": key}
            key = cache_key(ctx, st, ran)
        mark(ctx, st.name, "done", key=key, secs=secs, inputs=_run_inputs(ctx, st), **info)
        _record_produced(ctx, st.name, key, before)
        log(f"{st.name}: done in {secs}s")
        ctx.events.done("miss")
    else:
        mark(ctx, st.name, "failed", key=None, secs=secs, error=(err or "")[:2000], **info)
        log(f"{st.name}: FAILED in {secs}s: {err}")
        ctx.events.error(info.get("kind") or "stage_failed", err or "", info.get("fix") or "")
    return ok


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
        st = load_state(ctx)
        st["notes"].append(f"{now()} render: started with --no-signoff; {said}")
        write_artifact(state_path(ctx), "state", st)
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
            return _run(ctx, start, stop, force, only)
    finally:
        lock.__exit__(None, None, None)


def _edits_lock(ctx: Ctx) -> contextlib.AbstractContextManager:
    """``EditsLock`` shared on the take folder (none when the take is not a folder)."""
    from .cache import EditsLock  # noqa: PLC0415

    return EditsLock(ctx.take, shared=True) if Path(ctx.take).is_dir() else contextlib.nullcontext()


def _run(ctx: Ctx, start: str | None, stop: str | None, force: bool, only: list[str] | None) -> bool:
    stages = load_stages()
    names = only or STAGE_NAMES[STAGE_NAMES.index(start or STAGE_NAMES[0]) : STAGE_NAMES.index(stop or STAGE_NAMES[-1]) + 1]
    ctx.failed = None
    ctx.model_notices.clear()  # run-scoped: notices told, failed auto-fetches, what transcribe's aligner found
    ctx.events.start_run(ctx.outdir, names, take=str(ctx.take), profile=ctx.profile.name)
    ok = False
    try:
        for n in names:
            ctx.failed = n
            if not run_stage(ctx, stages[n], force=force and (not only or n in only)):
                return False
        ctx.failed = None
        ok = True
        return True
    except BaseException as e:  # the open stage gets its error event; the exception goes on to the CLI
        ctx.events.abort(e)
        raise
    finally:
        ctx.events.end_run(ok, ctx.failed)
