"""The stage runner.

Stages run in layers, most fundamental first, and nothing is derived from a master that failed its QA gate:

  1 source   ingest
  2 words    transcribe -> retakes -> plan -> cut (EDL, validated)
  3 safety   scan (secrets / personal data on what is kept) before any pixels are finished
  4 picture  picture -> audio -> captions -> render (the master)
  5 gate     qa (deterministic gates on the master)
  6 derived  package -> thumbnails -> shorts        (publish is a separate, explicit command)

Each stage is cached on a key made of: its code, the files it reads, and exactly the profile keys it reads. Edit one
profile key and re-run: only the stages that read it (and the stages whose inputs they change) run again.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from .contract import RushesError
from .profiles import Profile
from .util import fhash, jload, jsave, log, now, vhash

if TYPE_CHECKING:
    from .engines import Engines

STAGE_NAMES = [
    "ingest",
    "transcribe",
    "retakes",
    "plan",
    "cut",
    "scan",
    "picture",
    "audio",
    "captions",
    "render",
    "qa",
    "package",
    "thumbnails",
    "shorts",
]
LAYERS = {
    "ingest": "source",
    "transcribe": "words",
    "retakes": "words",
    "plan": "words",
    "cut": "words",
    "scan": "safety",
    "picture": "picture",
    "audio": "picture",
    "captions": "picture",
    "render": "picture",
    "qa": "gate",
    "package": "derived",
    "thumbnails": "derived",
    "shorts": "derived",
}
MODULES = {
    "ingest": "ingest",
    "transcribe": "transcribe",
    "retakes": "retakes",
    "plan": "plan",
    "cut": "cut",
    "scan": "scan",
    "picture": "picture",
    "audio": "audio",
    "captions": "captions",
    "render": "render",
    "qa": "qa",
    "package": "package",
    "thumbnails": "thumbnails",
    "shorts": "shorts",
}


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

    def input_paths(self, ctx: "Ctx") -> list[Path]:
        if callable(self.inputs):
            return list(self.inputs(ctx))
        return [ctx.outdir / p for p in self.inputs]


REGISTRY: dict[str, Stage] = {}


def stage(name: str, reads: list[str], inputs: Callable | list[str], outputs: list[str], version: int = 1) -> Callable:
    def deco(fn: Callable) -> Callable:
        doc = (inspect.getdoc(fn) or "").splitlines()
        REGISTRY[name] = Stage(name, fn, reads, inputs, outputs, doc[0] if doc else "", version, inspect.getsourcefile(fn) or "")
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
        """Human/agent overrides in the take folder: edits.json {"cut": [sentence ids], "keep": [ids], "chapters": [...]}."""
        f = self.take / "edits.json"
        return jload(f) if f.exists() else {}


def _code_hash(st: Stage) -> str:
    h = hashlib.sha256(str(st.version).encode())
    for f in (st.module_file, str(Path(__file__).with_name("util.py"))):
        try:
            h.update(Path(f).read_bytes())
        except OSError:
            pass
    return h.hexdigest()[:12]


def cache_key(ctx: Ctx, st: Stage) -> str:
    extra = [ctx.take / "edits.json"] if st.name in ("cut", "plan", "scan") else []
    return vhash(
        {
            "stage": st.name,
            "code": _code_hash(st),
            "profile": ctx.profile.subset(st.reads),
            "inputs": fhash(st.input_paths(ctx) + extra),
        }
    )


def state_path(ctx: Ctx) -> Path:
    return ctx.outdir / "state.json"


def load_state(ctx: Ctx) -> dict:
    p = state_path(ctx)
    return (
        jload(p)
        if p.exists()
        else {"take": str(ctx.take), "profile": ctx.profile.name, "created": now(), "stages": {}, "history": []}
    )


def mark(ctx: Ctx, name: str, status: str, **info: Any) -> None:
    st = load_state(ctx)
    s = st["stages"].setdefault(name, {})
    s.update(status=status, at=now(), **info)
    st["history"].append(
        {"at": now(), "stage": name, "status": status, **{k: v for k, v in info.items() if k in ("note", "error")}}
    )
    st["history"] = st["history"][-500:]
    jsave(state_path(ctx), st)


def run_stage(ctx: Ctx, st: Stage, force: bool = False) -> bool:
    skip = ctx.p("stages.skip") or []
    if st.name in skip:
        mark(ctx, st.name, "skipped", note="stages.skip")
        log(f"{st.name}: skipped (profile stages.skip)")
        return True
    key = cache_key(ctx, st)
    prev = load_state(ctx)["stages"].get(st.name, {})
    have_outputs = all((ctx.outdir / o).exists() for o in st.outputs)
    if not force and prev.get("status") == "done" and prev.get("key") == key and have_outputs:
        log(f"{st.name}: cached")
        return True
    mark(ctx, st.name, "running")
    t = time.time()
    log(f"{st.name}: start")
    ctx.stage = st.name
    ctx.state.setdefault("stages", {}).pop(st.name, None)
    try:
        st.fn(ctx)
        ok, err, info = True, None, {}
    except RushesError as e:  # StageFailed, EngineError, licence_blocked, ...
        ok, err, info = False, str(e), {"kind": e.as_dict()["kind"], "fix": e.fix}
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
        mark(ctx, st.name, "done", key=cache_key(ctx, st), secs=secs, **info)
        log(f"{st.name}: done in {secs}s")
    else:
        mark(ctx, st.name, "failed", key=None, secs=secs, error=(err or "")[:2000], **info)
        log(f"{st.name}: FAILED in {secs}s: {err}")
    return ok


def run(ctx: Ctx, start: str | None = None, stop: str | None = None, force: bool = False, only: list[str] | None = None) -> bool:
    stages = load_stages()
    names = only or STAGE_NAMES[STAGE_NAMES.index(start or STAGE_NAMES[0]) : STAGE_NAMES.index(stop or STAGE_NAMES[-1]) + 1]
    for n in names:
        if not run_stage(ctx, stages[n], force=force and (not only or n in only)):
            return False
    return True
