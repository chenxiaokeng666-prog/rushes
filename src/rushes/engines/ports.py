"""Engine ports: one typed port per stage family, one manifest shape, typed engine errors (ADR 0004).

The common case, adding an in-process engine, is one decorated function::

    @MATTE.engine("matte/birefnet", licence="MIT", backends=("cuda", "rocm", "cpu"), params={"model": {...}})
    def birefnet(req: MatteReq, ctx: EngineCtx) -> MatteRes: ...

A port refuses an in-process engine whose licence is not permissive (ADR 0003): such engines run out of process
(``subprocess_adapter``) and only when a profile names them in ``plugins.allow``.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Generic, Literal, Protocol, TypeVar

import jsonschema

from ..contract import ERROR_KINDS, RushesError
from ..hardware import MODEL_BACKENDS
from ..util import fhash, log

if TYPE_CHECKING:
    from ..pipeline import Ctx

Req = TypeVar("Req")
Res = TypeVar("Res")

# SPDX ids a core (in-process) engine may carry: code and weights both (ADR 0003).
PERMISSIVE: frozenset[str] = frozenset(
    {
        "MIT",
        "MIT-0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "0BSD",
        "Apache-2.0",
        "ISC",
        "Unlicense",
        "CC0-1.0",
        "HPND",
        "OFL-1.1",
        "Zlib",
        "PSF-2.0",
    }
)

ENGINE_ERROR_KINDS: frozenset[str] = frozenset({"unavailable", "oom", "bad_input", "failed", "protocol"})
FALLBACK_KINDS = ("unavailable", "oom")  # these try the next backend; the others fail the stage
# Model-runtime backends an engine may list (hardware.MODEL_BACKENDS). hardware.accel restricts engines only to one of
# these (metal counts as coreml, hardware.ACCEL_MODEL_BACKEND); other encoder-only values leave engine backends alone.
ENGINE_BACKENDS: frozenset[str] = frozenset(MODEL_BACKENDS)


def is_permissive(licence: str) -> bool:
    """An SPDX expression is permissive if every AND term has a permissive OR choice."""
    terms = [t.strip(" ()") for t in licence.split(" AND ")]
    return bool(licence.strip()) and all(any(o.strip(" ()") in PERMISSIVE for o in t.split(" OR ")) for t in terms)


class EngineError(RushesError):
    """An engine failure. ``kind`` is an engine kind; ``as_dict()`` reports the envelope kind.

    unavailable -> engine_unavailable; everything else -> stage_failed (``envelope_kind`` overrides).
    ``fallback = False`` keeps an ``unavailable`` / ``oom`` error from moving to the next backend (a policy said stop);
    ``notice`` (a dict) is recorded in the stage record's ``notices`` when the error does fall back.
    """

    fallback: bool = True
    notice: dict[str, Any] | None = None
    # rebuilds ``notice`` for a move to another engine: (engine id, backend) -> notice (`BoundEngine.to_local`)
    renotice: Callable[[str, str], dict[str, Any]] | None = None

    def __init__(
        self,
        kind: str,
        message: str,
        *,
        fix: str = "",
        stage: str | None = None,
        file: str | None = None,
        envelope_kind: str | None = None,
        cause: str | None = None,
    ):
        if kind not in ENGINE_ERROR_KINDS:
            raise ValueError(f"unknown engine error kind {kind!r}; known: {', '.join(sorted(ENGINE_ERROR_KINDS))}")
        env = envelope_kind or ("engine_unavailable" if kind == "unavailable" else "stage_failed")
        if env not in ERROR_KINDS:
            raise ValueError(f"unknown error kind {env!r}")
        Exception.__init__(self, message)
        self.kind = kind
        self.envelope_kind = env
        self.message = message
        self.fix = fix
        self.stage = stage
        self.file = file
        self.cause = cause  # the original exception type, when a raw (GPU) exception was mapped to this kind

    def as_dict(self) -> dict[str, Any]:
        return {**super().as_dict(), "kind": self.envelope_kind}


@dataclass(frozen=True)
class Manifest:
    id: str
    family: str
    version: str
    licence: str
    isolation: Literal["inproc", "subprocess"]
    backends: tuple[str, ...]
    params_schema: dict
    weights: tuple[str, ...] = ()
    unit: Literal["whole", "range"] = "whole"
    overlap_s: float = 0.0
    mem_gb: float = 1.0
    terms: str = ""  # a plugin's licence terms in plain words: logged when it is loaded, copied into qa.json
    first_frame_mask: bool = False  # matte: the engine is seeded with a first-frame subject mask (MatteReq.seed_mask)

    def check(self) -> None:
        """Raise ValueError unless the manifest is well formed (types, enums, a valid params JSON Schema)."""
        validate_manifest_fields(self.__dict__)

    def param_defaults(self) -> dict[str, Any]:
        props = (self.params_schema or {}).get("properties") or {}
        return {k: v["default"] for k, v in props.items() if isinstance(v, dict) and "default" in v}


def validate_manifest_fields(m: Mapping[str, Any]) -> None:
    """Check a manifest's fields, from a Manifest or from a plugin's raw JSON. Raises ValueError."""

    def need(ok: bool, what: str) -> None:
        if not ok:
            raise ValueError(what)

    for k in ("id", "family", "version", "licence"):
        need(isinstance(m.get(k), str) and bool(m[k]), f"{k} must be a non-empty string")
    need(m["id"].startswith(m["family"] + "/"), f"id {m['id']!r} must be <family>/<name>")
    need(m.get("isolation") in ("inproc", "subprocess"), "isolation must be inproc or subprocess")
    b = m.get("backends")
    need(
        isinstance(b, (list, tuple)) and bool(b) and all(isinstance(x, str) and x for x in b),
        "backends must be a list of strings",
    )
    w = m.get("weights", ())
    need(isinstance(w, (list, tuple)) and all(isinstance(x, str) for x in w), "weights must be a list of strings")
    need(m.get("unit", "whole") in ("whole", "range"), "unit must be whole or range")
    need(isinstance(m.get("terms", ""), str), "terms must be a string")
    need(isinstance(m.get("first_frame_mask", False), bool), "first_frame_mask must be true or false")
    for k, lo in (("overlap_s", 0.0), ("mem_gb", 0.0)):
        v = m.get(k, 1.0)
        need(
            isinstance(v, (int, float)) and not isinstance(v, bool) and (v > lo or (k == "overlap_s" and v == 0)),
            f"{k} out of range",
        )
    ps = m.get("params_schema")
    if not isinstance(ps, dict):
        raise ValueError("params_schema must be an object")
    try:
        jsonschema.Draft202012Validator.check_schema(ps)
    except jsonschema.SchemaError as e:
        raise ValueError(f"params_schema is not a valid JSON Schema: {e.message}") from e


def engine_fingerprint(m: Manifest, backend: str) -> str:
    """`BoundEngine.fingerprint` for a manifest: id, version, weights (by content when on disk), backend class."""
    weights = [fhash([w]) if Path(w).exists() else w for w in m.weights]
    blob = {"id": m.id, "version": m.version, "weights": weights, "backend": backend_class(backend)}
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:16]


# Engine material that changes speed, not the result: recorded with the stage's engines for diagnostics but never part
# of a fingerprint. The inference batch moves BiRefNet's alpha by at most about one 8-bit code between widths (CUDA
# kernels differ per batch shape), and a remote worker may lower it at run time for free GPU memory; the cache treats
# every width as the same result (review 12-10). Precision, model and stride stay in the key.
PERFORMANCE_MATERIAL = frozenset({"inference_batch", "inference_batch_limit", "frame_budget"})
DIAGNOSTIC_KEYS = frozenset({"worker_inference_batches"})  # `run_diagnostics` keys of a stage's engine record


def engine_cache_material(engine: Any, backend: str, *, params: dict[str, Any] | None = None, req: Any = None) -> dict[str, Any]:
    """Deterministic, backend-specific engine choices outside profile params (precision; an inference batch size is
    carried too, but `PERFORMANCE_MATERIAL` keeps it out of fingerprints)."""
    get = getattr(engine, "cache_material", None)
    material = get(backend) if callable(get) else {}
    if not isinstance(material, dict):
        raise TypeError("engine cache_material must return a dict")
    request_get = getattr(engine, "request_cache_material", None)
    if req is not None and callable(request_get):
        specific = request_get(req, backend, params or {}, material)
        if not isinstance(specific, dict):
            raise TypeError("engine request_cache_material must return a dict")
        if specific:
            material = specific
    request_material = getattr(req, "engine_cache_material", None)
    if req is not None and callable(request_material):
        specific = request_material()
        if not isinstance(specific, dict):
            raise TypeError("request engine_cache_material must return a dict")
        material = {**material, **specific}
    json.dumps(material, sort_keys=True)
    return material


def remote_engine_cache_material(engine: Any, backend: str) -> dict[str, Any]:
    """Output-affecting choices made only when an engine runs its remote-worker request path."""
    get = getattr(engine, "remote_cache_material", None)
    material = get(backend) if callable(get) else {}
    if not isinstance(material, dict):
        raise TypeError("engine remote_cache_material must return a dict")
    json.dumps(material, sort_keys=True)
    return material


@dataclass
class EngineCtx:
    backend: str
    scratch: Path
    params: dict
    log: Callable[[str], None]
    take: Path | None = None  # the take folder of a run (None in a bench): user files a param names live inside it
    threads: int = 1  # quota/affinity-aware CPU budget supplied by the run
    utilization: Callable[[str, dict], None] | None = None  # remote worker samples, when the protocol reports them
    infer_lock: Any = None  # a worker's GPU inference gate; local engines leave it unset
    cancelled: Callable[[], bool] = lambda: False  # a remote job's lease/cancel flag
    warn: Callable[[str], None] | None = None  # a warning for the run's events (a worker relays it to the client)
    diagnostics: Callable[[dict], None] | None = None  # what actually ran (a worker relays it for the stage record)
    cache_material: dict[str, Any] = field(default_factory=dict)  # request-specific choices fixed before execution


class Engine(Protocol):
    @property
    def manifest(self) -> Manifest: ...

    def probe(self, backend: str) -> bool: ...  # cheap, never raises

    def run(self, req: Any, ctx: EngineCtx) -> Any: ...  # raises EngineError


class FnEngine:
    """An in-process engine built by ``Port.engine``; calling it calls the function.

    Errors: raise ``EngineError(kind)``. Anything else raised on a GPU backend (a driver or runtime error) counts as
    ``unavailable`` (``oom`` if its type name contains ``OutOfMemory``), so the run moves to the next backend; on CPU
    it propagates as a bug. ``MemoryError`` is ``oom`` everywhere.
    """

    def __init__(self, manifest: Manifest, fn: Callable[[Any, EngineCtx], Any]):
        self.manifest = manifest
        self.fn = fn
        self._probe: Callable[[str], bool] | None = None
        self._resolve: Callable[[dict, str], tuple[dict, str]] | None = None
        self._required_models: Callable[[dict, str], tuple[str, ...]] | None = None

    def prober(self, fn: Callable[[str], bool]) -> Callable[[str], bool]:
        """Decorator: a live backend check (e.g. a one-tensor inference). Without one, every listed backend passes."""
        self._probe = fn
        return fn

    def resolver(self, fn: Callable[[dict, str], tuple[dict, str]]) -> Callable[[dict, str], tuple[dict, str]]:
        """Decorator: ``fn(params, backend) -> (params, why)`` turns hardware-dependent values (``"auto"``) into concrete
        ones. `BoundEngine.params` applies it, so cache keys, records and `rushes doctor` see the resolved values."""
        self._resolve = fn
        return fn

    def models(self, fn: Callable[[dict, str], tuple[str, ...]]) -> Callable[[dict, str], tuple[str, ...]]:
        """Decorator naming the registry model ids required by already-resolved params on one backend.

        A manifest may list several alternative weights. Preflight uses this hook to check only the concrete choice
        (for example the BiRefNet model selected from ``model = "auto"``), locally and on a remote worker.
        """
        self._required_models = fn
        return fn

    def required_models(self, params: dict, backend: str) -> tuple[str, ...]:
        return self._required_models(dict(params), backend) if self._required_models else manifest_models(self.manifest)

    def resolve_params(self, params: dict, backend: str) -> tuple[dict, str]:
        """``(params, why)``: the resolver's choice, or the params unchanged and "" without one."""
        return self._resolve(dict(params), backend) if self._resolve else (dict(params), "")

    def probe(self, backend: str) -> bool:
        if backend not in self.manifest.backends:
            return False
        try:
            return bool(self._probe(backend)) if self._probe else True
        except Exception:  # noqa: BLE001 - a probe never raises
            return False

    def run(self, req: Any, ctx: EngineCtx) -> Any:
        try:
            return self.fn(req, ctx)
        except EngineError:
            raise
        except MemoryError as e:
            raise EngineError("oom", f"{self.manifest.id} ran out of memory on {ctx.backend}") from e
        except Exception as e:
            if ctx.backend == "cpu":
                raise
            kind = "oom" if "OutOfMemory" in type(e).__name__ else "unavailable"
            msg = f"{self.manifest.id} on {ctx.backend}: {type(e).__name__}: {e}"
            raise EngineError(kind, msg, cause=type(e).__name__) from e

    def __call__(self, req: Any, ctx: EngineCtx) -> Any:
        return self.fn(req, ctx)


def manifest_models(manifest: Manifest) -> tuple[str, ...]:
    """Registry model ids declared in ``manifest.weights`` (``id:sha-prefix``), in manifest order."""
    if manifest.isolation != "inproc":
        return ()  # a subprocess plugin owns and preflights its weights
    out: list[str] = []
    for weight in manifest.weights:
        model, sep, digest = weight.rpartition(":")
        model_id = model and all(c.isalnum() or c in "._-" for c in model)
        if sep and model_id and len(digest) >= 8 and all(c in "0123456789abcdef" for c in digest.lower()):
            out.append(model)
    return tuple(dict.fromkeys(out))


def required_models(engine: Any, params: dict, backend: str) -> tuple[str, ...]:
    """Registry models ``engine`` needs for resolved ``params`` on ``backend``; unwrap a remote engine."""
    inner = getattr(engine, "inner", engine)
    get = getattr(inner, "required_models", None)
    return tuple(get(params, backend.removeprefix("remote:"))) if callable(get) else manifest_models(inner.manifest)


PORTS: dict[str, Port] = {}


class Port(Generic[Req, Res]):
    """The engines of one stage family. ``core`` ports feed the committed profile schema; test ports do not.

    ``result`` is the family's typed result (a dataclass): a subprocess engine's JSON ``res`` is turned into it, so a
    plugin's result looks exactly like an in-process one (``None``: plugins return plain JSON)."""

    def __init__(
        self,
        family: str,
        *,
        core: bool = True,
        result: type | None = None,
        prepare: Callable[[Any, EngineCtx, Manifest], Any] | None = None,
        key: Callable[[Any, EngineCtx, Manifest], dict | None] | None = None,
    ):
        if family in PORTS:
            raise ValueError(f"a port for {family!r} already exists; use rushes.engines.port({family!r})")
        self.family = family
        self.core = core
        self.result = result
        # prepare(req, ctx, manifest) -> req: what Rushes adds to a request before a plugin gets it (a matte seed mask)
        self.prepare = prepare
        # key(req, ctx, manifest) -> dict | None: range-cache key material for what prepare will add (None: nothing),
        # computed before the cache is asked, so a changed input to prepare is a miss
        self.key = key
        self._engines: dict[str, Engine] = {}
        PORTS[family] = self

    def engine(
        self,
        id: str,  # noqa: A002 - the manifest field is called id
        *,
        licence: str,
        backends: tuple[str, ...],
        params: dict,
        unit: str = "whole",
        overlap_s: float = 0.0,
        weights: tuple[str, ...] = (),
        mem_gb: float = 1.0,
        version: str | None = None,
    ) -> Callable:
        """Decorator for an in-process engine; ``params`` maps parameter name -> JSON Schema.

        ``version`` defaults to a hash of the function's source, so editing the engine changes its fingerprint.
        """

        if unit not in ("whole", "range"):
            raise EngineError("failed", f"{id}: unit must be whole or range, not {unit!r}")

        def deco(fn: Callable[[Any, EngineCtx], Any]) -> FnEngine:
            m = Manifest(
                id=id,
                family=self.family,
                version=version or _source_version(fn),
                licence=licence,
                isolation="inproc",
                backends=tuple(backends),
                params_schema={"type": "object", "additionalProperties": False, "properties": dict(params)},
                weights=tuple(weights),
                unit="range" if unit == "range" else "whole",
                overlap_s=overlap_s,
                mem_gb=mem_gb,
            )
            eng = FnEngine(m, fn)
            self.register(eng)
            return eng

        return deco

    def register(self, engine: Engine) -> None:
        m = engine.manifest
        if m.isolation == "inproc" and not is_permissive(m.licence):
            raise EngineError(
                "failed",
                f"{m.id}: licence {m.licence} is not permissive, so it cannot run in process; ship it as a subprocess plugin",
                fix="package the engine as a rushes-engine-* executable (see the subprocess protocol) and opt in via plugins.allow",
            )
        if m.family != self.family:
            raise EngineError("failed", f"{m.id}: family {m.family!r} does not match port {self.family!r}")
        try:
            m.check()
        except ValueError as e:
            raise EngineError("failed", f"{m.id}: bad manifest: {e}") from e
        self._engines[m.id] = engine

    def engines(self) -> dict[str, Engine]:
        return dict(self._engines)

    def params_schema(self) -> dict:
        """Every engine's params merged: what the profile may set under ``<family>.params``."""
        props: dict[str, Any] = {}
        for eng in self._engines.values():
            for k, v in ((eng.manifest.params_schema or {}).get("properties") or {}).items():
                if k in props and props[k] != v:
                    alts = props[k]["anyOf"] if "anyOf" in props[k] else [props[k]]
                    props[k] = {"anyOf": alts + ([v] if v not in alts else [])}
                else:
                    props[k] = v
        return {
            "type": "object",
            "description": f"Engine parameters for the {self.family} family; each engine reads the keys it declares "
            "(plugin engines may add keys; the selected engine's own schema checks them at run time).",
            "properties": props,
        }


def port(family: str) -> Port:
    """The port for a family, created (as a non-core port) for plugin families Rushes does not ship."""
    return PORTS.get(family) or Port(family, core=False)


def _source_version(fn: Callable) -> str:
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        return "0"
    return hashlib.sha256(src.encode()).hexdigest()[:12]


def backend_class(backend: str) -> str:
    """Hardware never changes a result's meaning, but GPU and CPU kernels may differ numerically (ADR 0011)."""
    return "cpu" if backend == "cpu" else "gpu"


def device_label(engine: Any, backend: str) -> str:
    """``cpu``, ``gpu:<backend>`` or ``remote:<machine>`` (the worker's own health label, never a host name)."""
    if not backend or backend == "cpu":
        return "cpu"
    if backend.startswith("remote:"):
        client = getattr(engine, "client", None)
        if client is None:
            return "remote:remote worker"
        remote_api = importlib.import_module("rushes.engines.remote")
        return f"remote:{remote_api.machine_label(client)}"
    return f"gpu:{backend}"


@dataclass
class BoundEngine:
    """An engine with its backend chosen: ``backends`` is the probed list, best first, CPU last."""

    engine: Engine
    backends: tuple[str, ...]
    backend: str = ""
    manifest: Manifest = field(init=False)
    # notices from selection (a busy remote worker left out): written to the stage record's ``notices`` on the first run
    notices: list[dict[str, Any]] = field(default_factory=list, repr=False)
    # the local choice behind an engine only a remote worker offered (no local backend): where a run goes when the
    # worker refuses at run time (busy, unreachable) and the policy allows a fallback (`remote_busy` is not "fail")
    local: BoundEngine | None = field(default=None, repr=False)
    # backend -> (params before resolving, resolved params, why): a resolver runs once per backend for this binding
    _resolved: dict[str, tuple[dict, dict, str]] = field(init=False, default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.manifest = self.engine.manifest
        self.backend = self.backend or self.backends[0]

    def fingerprint(self, backend: str | None = None, *, ctx: Ctx | None = None, req: Any = None) -> str:
        """Engine id, version, weights and the backend class (``backend``, default the current one).

        The external tool fingerprint (ADR 0005) is not part of it yet: the manifest has no tool-version field, so an
        engine that depends on an external program's version folds it into ``version``.
        """
        b = backend or self.backend
        base = engine_fingerprint(self.manifest, b)
        params = self.params(ctx, b, record=False) if ctx is not None else None
        material = engine_cache_material(self.engine, b, params=params, req=req)
        material = {k: v for k, v in material.items() if k not in PERFORMANCE_MATERIAL}
        if not material:
            return base
        blob = {"engine": base, "material": material}
        return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:16]

    def record(self, ctx: Ctx) -> dict[str, Any]:
        """This stage's in-memory record in ``ctx.state`` (merged into state.json by the runner)."""
        return ctx.state.setdefault("stages", {}).setdefault(ctx.stage or self.manifest.family, {})

    def note_engine(self, ctx: Ctx, backend: str, req: Any = None) -> None:
        m = self.manifest
        used = self.record(ctx).setdefault("engines", [])
        entry = {
            "family": m.family,
            "engine": m.id,
            "version": m.version,
            "licence": m.licence,
            "isolation": m.isolation,
            "backend": backend,
        }
        if m.terms:
            entry["terms"] = m.terms
        # Request-specific material needs resolved params; the ordinary reporting path does not.  Keeping that path
        # lazy also lets event/report helpers describe lightweight engine doubles without a complete manifest.
        request_material = getattr(self.engine, "request_cache_material", None)
        params = self.params(ctx, backend) if req is not None and callable(request_material) else None
        material = engine_cache_material(self.engine, backend, params=params, req=req)
        if material:
            entry["cache_material"] = material
        diag = getattr(self.engine, "run_diagnostics", None)
        found = diag() if callable(diag) else {}  # what actually ran (a worker's batch widths): never in a key
        found = found if isinstance(found, dict) else {}
        extra = set(found) | DIAGNOSTIC_KEYS
        same = [e for e in used if {k: v for k, v in e.items() if k not in extra} == entry]
        if same:
            same[0].update(found)
        else:
            used.append({**entry, **found})
        ctx.events.device(device_label(self.engine, backend), engine=m.id)

    def run(self, req: Any, ctx: Ctx) -> Any:
        """Run on the current backend; on unavailable/oom move to the next probed backend and record it.

        ``unit = "range"`` engines go through the range cache (``rushes.range_cache``): padded by ``overlap_s``, served
        per piece from the cache when present, trimmed to exactly the requested frames.
        """
        try:
            if self.manifest.unit == "range":
                from ..range_cache import run_range  # noqa: PLC0415

                return run_range(self, req, ctx)
            return self.attempt(req, ctx)[0]
        except EngineError as e:
            if self.local is None or e.kind not in FALLBACK_KINDS or not e.fallback:
                raise
            return self.to_local(e, ctx).run(req, ctx)

    def to_local(self, e: EngineError, ctx: Ctx) -> BoundEngine:
        """Record the move from this worker-only engine to its local choice (`local`) after ``e``; returns it."""
        assert self.local is not None
        loc, m = self.local, self.manifest
        rec = self.record(ctx)
        dest = f"{loc.manifest.id}:{loc.backend}"
        rec.setdefault("fallbacks", []).append({"from": f"{m.id}:{self.backend}", "to": dest, "kind": e.kind})
        to = f"{loc.manifest.id} on {loc.backend}"
        if e.renotice is not None:
            n = e.renotice(loc.manifest.id, loc.backend)
            self._notice(rec, {**n, "to": to})
            log(f"WARNING: {m.id}: {n['message']}")
        elif e.notice is not None:
            self._notice(rec, {**e.notice, "to": to})
        log(f"{m.id}: {e.kind} on {self.backend} ({e.message}); running {to} instead")
        return loc

    def attempt(self, req: Any, ctx: Ctx, lookup: Callable[[str], Any | None] | None = None) -> tuple[Any, str, Path | None]:
        """Run with backend fallback: ``(result, backend used, scratch folder)``.

        ``lookup(backend)`` is asked before each backend runs; a result it returns is used as is (scratch is None).
        The scratch folder of an attempt that fails (falling back or not) is removed; the caller owns the one returned.
        """
        m = self.manifest
        rec = self.record(ctx)
        fallbacks = rec.setdefault("fallbacks", [])
        for n in self.notices:
            self._notice(rec, n)
        root = ctx.work / "scratch"
        root.mkdir(parents=True, exist_ok=True)
        i = self.backends.index(self.backend)
        while True:
            b = self.backends[i]
            if lookup is not None:
                hit = lookup(b)
                if hit is not None:
                    return hit, b, None
            params = self.params(ctx, b)  # resolved for this backend: a fallback to CPU gets the CPU choice
            scratch = Path(tempfile.mkdtemp(prefix=m.id.replace("/", "-") + "-", dir=root))
            ectx = EngineCtx(
                backend=b,
                scratch=scratch,
                params=params,
                log=lambda s, _id=m.id: log(f"{_id}: {s}"),
                take=getattr(ctx, "take", None),
                threads=ctx.compute_threads(),
                utilization=getattr(ctx, "remote_utilization", None),
                cancelled=lambda: bool(ctx._shared.get("cancelled")),
            )
            hook = getattr(ctx, "on_backend", None)
            if hook is not None:  # the runner re-admits the stage on this backend's lane (ADR 0020)
                hook(self, b)
            try:
                res = self.engine.run(req, ectx)
            except EngineError as e:
                if e.kind in FALLBACK_KINDS and e.fallback and i + 1 < len(self.backends):
                    nxt = self.backends[i + 1]
                    fallbacks.append({"from": b, "to": nxt, "kind": e.kind} | ({"error": e.cause} if e.cause else {}))
                    if e.notice is not None:
                        self._notice(rec, {**e.notice, "to": nxt})
                    log(f"{m.id}: {e.kind} on {b} ({e.message}); retrying on {nxt}")
                    shutil.rmtree(scratch, ignore_errors=True)
                    i += 1
                    self.backend = nxt
                    continue
                shutil.rmtree(scratch, ignore_errors=True)
                e.stage = e.stage or ctx.stage
                raise
            except BaseException:
                shutil.rmtree(scratch, ignore_errors=True)
                raise
            self.note_engine(ctx, b, req)
            return res, b, scratch

    @staticmethod
    def _notice(rec: dict[str, Any], n: dict[str, Any]) -> None:
        notices = rec.setdefault("notices", [])
        if n not in notices:
            notices.append(n)

    def params(self, ctx: Ctx, backend: str | None = None, *, record: bool = True) -> dict[str, Any]:
        """Defaults, then ``<family>.params`` keys this engine declares (other engines' keys are left out), then the
        engine's resolver for ``backend`` (default the current one).

        The resolver (hardware-dependent values such as ``model = "auto"``) runs once per backend for this binding, so
        every piece of a stage gets the same choice even if what it measures changes meanwhile. With ``record`` (a run)
        the choice is written to the stage record (``resolved``), replaced when a fallback moves to another backend;
        ``record=False`` (cache keys, profile checks) resolves without touching ``ctx.state``."""
        m = self.manifest
        params = self._given(ctx)
        resolve = getattr(self.engine, "resolve_params", None)
        if resolve is None:
            return params
        b = backend or self.backend
        memo = self._resolved.get(b)
        if memo is None or memo[0] != params:
            resolved, why = resolve(params, b)
            memo = self._resolved[b] = (dict(params), dict(resolved), why)
        if record and memo[2]:
            self.record(ctx).setdefault("resolved", {})[m.id] = {"backend": b, "params": dict(memo[1]), "why": memo[2]}
        return dict(memo[1])

    def _given(self, ctx: Ctx) -> dict[str, Any]:
        """Defaults, then the ``<family>.params`` keys this engine declares: the params before any resolver."""
        m = self.manifest
        section = ctx.profile.section(f"{m.family}.params")
        props = (m.params_schema or {}).get("properties") or {}
        closed = (m.params_schema or {}).get("additionalProperties") is False
        mine = {k: v for k, v in section.items() if k in props} if closed else section
        return {**m.param_defaults(), **mine}

    def resolved_changes(self, ctx: Ctx, backend: str | None = None) -> dict[str, Any]:
        """The params the resolver changed for ``backend`` (``{"model": "portrait"}`` for ``model = "auto"``), ``{}``
        when it changed nothing: what a stage key adds to the profile values it already holds, so two machines (or a
        local GPU and a remote worker) that resolve "auto" differently never share a key."""
        given = self._given(ctx)
        return {k: v for k, v in sorted(self.params(ctx, backend, record=False).items()) if given.get(k, object()) != v}
