"""Remote workers: run an engine on another machine's GPU over HTTP (DESIGN 8.6, 8.7; docs/remote-workers.md).

A **remote worker** is ``python -m rushes.worker serve`` on a machine with a better GPU (a desktop with an NVIDIA card,
say), the same Rushes version and the engine's runtime and weights. This module is the client side: when
``RUSHES_REMOTE_URL`` is set, `wrap` puts a ``remote:<backend>`` backend (for example ``remote:cuda``) in front of an
engine's local backends. ``BoundEngine``'s normal fallback does the rest: if the worker is unreachable, busy (its owner
is gaming) or fails on its GPU, the run moves on to the local backends, CPU last, and the fallback is recorded.

The wire protocol mirrors the subprocess protocol (JSON lines, files for bulk data), over HTTP:

    GET    /v1/ping                         -> {"ok": true}                          (no token: a liveness check)
    GET    /v1/health                       -> {"rushes_worker": 3, "rushes_worker_minor": 0, "version", "busy", "machine",
                                                "engines": {id: {version, backends}}, "device_memory_gb": {backend: GB}}
    HEAD   /v1/blobs/<sha256>               -> 200 if the worker has the file, 404 if not
    PUT    /v1/blobs/<sha256>?offset=N[&final=1]  body = the next chunk; final checks the sha256
    POST   /v1/run   {"rushes_worker": 3, "rushes_worker_minor": 0, "job", "lease_s", ...}
           -> JSON lines: {"log": "..."}, {"frames": n} (frames done, throttled), {"warning": "..."} (for the
              run's warning events) and {"diagnostics": {...}} (what ran, e.g. inference_batches; for the stage
              record); older clients skip the last three ...
              then {"ok": true, "job", "res"} or {"ok": false, "error": {kind, message}}
    GET    /v1/jobs/<job>/files/<relpath>   -> a result file
    POST   /v1/jobs/<job>/heartbeat         -> renew its lease
    DELETE /v1/jobs/<job>                   -> cancel a running job, or delete a collected result

Every request but ping carries ``Authorization: Bearer <token>``. Inputs travel once: a file in the request is uploaded
under its sha256 (in chunks, so proxies never hold a whole file) and reused by later ranges. Requests and results are
dataclasses; ``Path`` fields become ``{"$blob": sha, "name"}`` going out and ``{"$file": relpath}`` coming back, and
the client downloads result files into the engine's scratch folder, so the result looks exactly like a local one.

Protocol 3 includes client job ids, renewable leases/cancellation, tiny-matte batching and multiple in-flight matte
requests. An engine may split its work (``remote_split``). ``matte/birefnet`` does: the client makes a lossless
proxy of just the requested range (each frame as the model is given it: squashed to the model's S x S input) and
sends a ``rushes.engines.matte:MatteLowReq``; the worker returns the 16-bit low-resolution alpha, and the client lifts
it onto its own full-resolution frames (guided upsample, temporal filter, feather, encode). Whole rush files are no
longer sent for it. A client and worker with different protocol majors refuse each other up front with a clear error.

The worker must run the same engine **version** (it is part of the cache fingerprint); a mismatch fails the probe.
A remote GPU result counts as the ``gpu`` backend class, like a local GPU result (ADR 0011).

Configuration (environment; the token never goes in a profile):

    RUSHES_REMOTE_URL            http(s)://host:port[/prefix] of the worker (or of a proxy in front of it)
    RUSHES_REMOTE_TOKEN          the shared token, or RUSHES_REMOTE_TOKEN_FILE: a file holding it
    RUSHES_REMOTE_FAMILIES       comma list of families to send (default: every family with a GPU backend)
    RUSHES_REMOTE_PROBE_TIMEOUT  seconds to wait for the worker's health (default 10; raise it if a proxy wakes
                                 the worker's machine first)
    RUSHES_REMOTE_WAKE           a command that wakes the worker's machine and starts the worker (e.g. Wake-on-LAN);
                                 run once when the health check fails, then health is retried until
    RUSHES_REMOTE_WAKE_TIMEOUT   seconds (default 180). A machine that does not come up means local backends.
    RUSHES_REMOTE_TINY_FRAMES    proxy-frame threshold for one-job tiny matte batches (default 48; 0 disables)

``hardware.accel = "auto"`` (the default) uses a configured, healthy worker whenever it helps: for a model stage
whose engine the worker advertises with a GPU backend that ranks at least as high as this machine's best one (the
`MODEL_BACKENDS <rushes.hardware.MODEL_BACKENDS>` order, CPU last), that stage goes to the worker first; a worker GPU
that ranks below a local GPU comes after it, before CPU. An engine this machine cannot run at all (its runtime or
weights missing) still counts when the worker offers it (`offers`). A worker that is unreachable or refuses the token
is logged once and the run stays local. ``hardware.accel = "cpu"`` keeps everything local;
``hardware.accel = "cuda"`` (or another model backend) uses the worker only for that backend. The profile can switch the worker off (``hardware.remote = "off"``, which wins over the
environment) or name the families it may run (``hardware.remote_families``, intersected with RUSHES_REMOTE_FAMILIES).

A **busy** worker (``WorkerBusy``: the worker's ``--busy-cmd`` refused the job, or a GPU gate in front of it answered
503/429 with ``Retry-After`` / ``retry_after`` or a ``*busy*`` error) follows ``hardware.remote_busy``
(`BusyPolicy`): ``wait`` (the default) retries with ``X-GPU-Wait: <seconds left>`` and sleeps ``retry_after`` between
tries, for at most ``hardware.remote_wait_max`` seconds per process, then falls back loudly; ``fallback`` falls back at
once, loudly; ``fail`` stops the stage with ``unavailable`` and no fallback. A loud fallback logs a WARNING, emits a
progress event and records a ``remote_busy`` notice (with a CPU time estimate from the DESIGN 13 budgets) in the stage
record, which qa lists. The policy is never part of a stage key: it changes when and where a result is made, not what.
"""

from __future__ import annotations

import dataclasses
import hashlib
import http.client
import importlib
import json
import math
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ..contract import RushesError
from ..events import tick
from ..secrets import SECRETS
from ..util import log, user_cache_dir
from .ports import ENGINE_BACKENDS, ENGINE_ERROR_KINDS, Engine, EngineCtx, EngineError, Manifest

PROTOCOL = 3  # leases/cancel plus batched/concurrent matte proxy inference are required
PROTOCOL_MINOR = 0
PREFIX = "remote:"
CHUNK_BYTES = 32 << 20
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
TYPE_PREFIXES: tuple[str, ...] = ("rushes.",)  # request/result types a worker may import
BUSY_MODES = ("wait", "fallback", "fail")
POLL_S = 60.0  # seconds between tries when a busy answer gives no retry_after
# A job's lease outlives a stalled client (a machine thrashing on memory delayed its heartbeats past a 20 s lease
# and failed a 4K matte 135 s into a piece); the worker allows up to 300 s. Heartbeats stay every 5 s.
LEASE_S = 90.0
HEARTBEAT_S = 5.0
LEASE_RETRIES = 2  # a job whose lease expired while this client still wanted it is re-leased this many times
_clock = time.monotonic  # the busy-wait clock and sleeper (tests replace them; nothing here sleeps in a test)
_sleep = time.sleep
_wall = time.time  # the kept health answer's ``saved_at`` and its age (tests replace it)
BUSY_MARK_DEFAULT_S = 300.0  # how long a refused job marks the worker busy when the refusal gave no retry_after
BUSY_MARK_MAX_S = 3600.0  # the longest a refusal marks it busy, whatever retry_after said
KNOWN_MAX_AGE_S = 30 * 86400.0  # a kept health answer older than this is ignored (the worker's GPU may have changed)
_USERINFO = re.compile(r"(?i)\b(https?://)[^/@\s]*@")
_BEARER = re.compile(r"(?i)(?<![A-Za-z0-9])Bearer\s+[A-Za-z0-9._~+/-]+=*(?![A-Za-z0-9._~+/=-])")
_TOKEN_QUERY = re.compile(
    r"(?i)([?&](?:token|key|api_key|apikey|secret|password|pass|pwd|access_token|auth|sig|signature)=)[^&#\s]+"
)
_SECRET_RES = tuple(re.compile(pattern, re.I if name == "spoken-password" else 0) for name, pattern in SECRETS)


def redact_url(text: str) -> str:
    """``text`` with URL credentials and credential-shaped tokens removed: safe display text for logs and errors."""
    text = _USERINFO.sub(r"\1", str(text))
    text = _TOKEN_QUERY.sub(r"\1[redacted]", text)
    text = _BEARER.sub("Bearer [redacted]", text)
    for secret_re in _SECRET_RES:
        text = secret_re.sub("[redacted]", text)
    return text


# ------------------------------------------------------------------------------------------------- busy
class WorkerBusy(EngineError):
    """The worker is there but busy (its owner is using the GPU): ``unavailable``, with the worker's ``reason`` and
    ``retry_after`` (seconds, None when it did not say). `BusyPolicy` decides what a run does about it."""

    def __init__(self, reason: str, retry_after: float | None = None):
        reason = redact_url(reason)
        super().__init__(
            "unavailable",
            f"remote worker busy: {reason}",
            fix='wait for the worker and re-run, or set hardware.remote_busy = "wait" or "fallback"',
        )
        self.reason = reason
        self.retry_after = retry_after


@dataclass(frozen=True)
class BusyPolicy:
    """``hardware.remote_busy`` and ``hardware.remote_wait_max`` (seconds of waiting per process)."""

    mode: str = "wait"
    wait_max: float = 1800.0


def policy_from(get: Callable[..., Any]) -> BusyPolicy:
    """The busy policy from a profile getter (``ctx.p``); missing keys are the defaults, bad values ``profile_invalid``."""
    mode = get("hardware.remote_busy", "wait") or "wait"
    wait = get("hardware.remote_wait_max", 1800.0)
    wait = 1800.0 if wait is None else wait
    if mode not in BUSY_MODES:
        raise RushesError(
            "profile_invalid",
            f"hardware.remote_busy = {mode!r} is not one of {', '.join(BUSY_MODES)}",
            fix="use wait, fallback or fail",
        )
    if isinstance(wait, bool) or not isinstance(wait, (int, float)) or wait < 0:
        raise RushesError("profile_invalid", f"hardware.remote_wait_max = {wait!r} must be seconds >= 0", fix="e.g. 1800")
    return BusyPolicy(mode=mode, wait_max=float(wait))


def busy_failure(e: WorkerBusy) -> EngineError:
    """``hardware.remote_busy = "fail"``: a clean ``unavailable`` that does not fall back to local backends."""
    err = EngineError(
        "unavailable",
        f"remote worker busy: {e.reason} (hardware.remote_busy = fail)",
        fix='re-run when the worker is free; or set hardware.remote_busy = "wait" (waits up to hardware.remote_wait_max '
        'seconds) or "fallback" (runs on this machine now), or hardware.remote = "off"',
    )
    err.fallback = False
    return err


def cpu_estimate_s(engine_id: str, backend: str, seconds: float | None) -> float | None:
    """Seconds ``engine_id`` would take on ``backend`` for ``seconds`` of video at its DESIGN 13 budget (`budgets.BUDGETS`,
    real-time factor of the backend's class), or None without a budget or a duration. A budget, not a measurement:
    real hardware can be much slower."""
    if seconds is None:
        return None
    from .budgets import BUDGETS  # noqa: PLC0415

    b = backend.removeprefix(PREFIX)
    cls = "cpu" if b == "cpu" else ("dgpu" if b in ("cuda", "directml") else "igpu")
    rtf = (BUDGETS.get(engine_id) or {}).get(cls)
    return round(rtf * seconds, 1) if rtf is not None else None


def _span(req: Any) -> tuple[int | None, float | None]:
    """``(frames, seconds)`` of a request with a frame range (``f0``, ``f1``, ``fps``), else ``(None, None)``."""
    try:
        frames, fps = int(req.f1) - int(req.f0), float(req.fps)
    except (AttributeError, TypeError, ValueError):
        return None, None
    return (frames, frames / fps) if fps > 0 and frames >= 0 else (frames, None)


def _human(s: float) -> str:
    return f"{s:.0f} s" if s < 120 else (f"{s / 60:.1f} min" if s < 7200 else f"{s / 3600:.1f} h")


def busy_notice(engine_id: str, req: Any, from_b: str, to_b: str, e: WorkerBusy, policy: BusyPolicy, waited: float) -> dict:
    """The ``remote_busy`` notice for a stage record (and qa): what happened, why, and what it will cost."""
    frames, secs = _span(req)
    est = cpu_estimate_s(engine_id, to_b, secs)
    how = f"waited {waited:.0f} s (hardware.remote_wait_max)" if policy.mode == "wait" else "hardware.remote_busy = fallback"
    msg = f"remote worker busy ({e.reason}); {how}; running {engine_id} on {to_b} instead"
    if frames is not None:
        msg += f", {frames} frames"
    if est is not None:
        msg += f", about {_human(est)} at the DESIGN 13 budget (real {to_b} speed can be much slower)"
    return {
        "kind": "remote_busy",
        "policy": policy.mode,
        "engine": engine_id,
        "from": from_b,
        "to": to_b,
        "reason": e.reason,
        "waited_s": round(waited),
        "frames": frames,
        "estimate_s": est,
        "message": msg,
    }


def known_health_dir() -> Path:
    """Where the last health answer of each worker is kept (``<user cache>/remote-health``, one file per URL): while
    the worker is busy it stands in for its health in cache keys, so a busy worker never changes a key."""
    return user_cache_dir() / "remote-health"


def wait_message(e: WorkerBusy, pause: float, left: float) -> str:
    return (
        f"waiting for the remote worker (busy: {e.reason}); retry in {pause:.0f} s, up to {left:.0f} s more "
        "(hardware.remote_wait_max)"
    )


# ------------------------------------------------------------------------------------------------- config
@dataclass(frozen=True)
class RemoteConfig:
    url: str
    token: str = ""
    families: frozenset[str] | None = None
    probe_timeout: float = 10.0
    chunk_bytes: int = CHUNK_BYTES
    run_idle_timeout: float = 900.0  # longest silence while a job runs (the worker sends a line every 15 s)
    lease_s: float = LEASE_S
    heartbeat_s: float = HEARTBEAT_S
    wake_cmd: str = ""
    wake_timeout: float = 180.0


def config_from_env(env: Mapping[str, str] = os.environ) -> RemoteConfig | None:
    """The remote worker configured in ``env``, or None. Raises ValueError for a URL that is not http(s)."""
    url = (env.get("RUSHES_REMOTE_URL") or "").strip().rstrip("/")
    if not url:
        return None
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise ValueError(redact_url(f"RUSHES_REMOTE_URL must be http:// or https://, not {url!r}"))
    token = env.get("RUSHES_REMOTE_TOKEN") or ""
    tf = env.get("RUSHES_REMOTE_TOKEN_FILE")
    if not token and tf:
        token = Path(tf).read_text().strip()
    fams = env.get("RUSHES_REMOTE_FAMILIES")
    families = frozenset(f.strip() for f in fams.split(",") if f.strip()) if fams else None
    timeout = float(env.get("RUSHES_REMOTE_PROBE_TIMEOUT") or 10.0)
    return RemoteConfig(
        url=url,
        token=token,
        families=families,
        probe_timeout=timeout,
        wake_cmd=(env.get("RUSHES_REMOTE_WAKE") or "").strip(),
        wake_timeout=float(env.get("RUSHES_REMOTE_WAKE_TIMEOUT") or 180.0),
    )


def command_waker(cmd: str) -> Callable[[], None]:
    """The wake hook for ``RUSHES_REMOTE_WAKE``: run the command (its own exit code is only logged)."""

    def wake() -> None:
        import shlex  # noqa: PLC0415
        import subprocess  # noqa: PLC0415

        try:
            p = subprocess.run(shlex.split(cmd), capture_output=True, text=True, timeout=600)  # noqa: S603 - the user's command
            if p.returncode != 0:
                log(redact_url(f"remote: wake command exited {p.returncode}: {(p.stderr or p.stdout).strip()[:200]}"))
        except (OSError, subprocess.TimeoutExpired) as e:
            log(redact_url(f"remote: wake command failed: {e}"))

    return wake


# ------------------------------------------------------------------------------------------------- wire values
def type_name(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def resolve_type(name: str, prefixes: tuple[str, ...]) -> type:
    """A dataclass named ``module:QualName``, imported only from modules under ``prefixes``."""
    mod, _, qual = str(name).partition(":")
    if not qual or not any(mod == p.rstrip(".") or mod.startswith(p) for p in prefixes):
        raise EngineError("bad_input", redact_url(f"type {name!r} is not allowed here (allowed modules: {', '.join(prefixes)})"))
    try:
        obj: Any = importlib.import_module(mod)
        for part in qual.split("."):
            obj = getattr(obj, part)
    except (ImportError, AttributeError) as e:
        raise EngineError("bad_input", redact_url(f"unknown type {name!r}: {e}")) from e
    if not (isinstance(obj, type) and dataclasses.is_dataclass(obj)):
        raise EngineError("bad_input", redact_url(f"type {name!r} is not a dataclass"))
    return obj


def encode_value(v: Any, blobs: dict[str, Path], *, files_root: Path | None = None) -> Any:
    """JSON for a request or result. Paths become ``$blob`` refs (``blobs`` collects sha -> path) or, with
    ``files_root`` (the worker's job folder), ``$file`` refs relative to it (anything outside is a protocol error)."""
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {
            "$type": type_name(type(v)),
            "fields": {f.name: encode_value(getattr(v, f.name), blobs, files_root=files_root) for f in dataclasses.fields(v)},
        }
    if isinstance(v, Path):
        if files_root is not None:
            try:
                rel = v.resolve().relative_to(files_root.resolve())
            except ValueError as e:
                raise EngineError("protocol", redact_url(f"result path {v.name} is outside the job folder")) from e
            if v.is_dir():
                return {"$dir": rel.as_posix(), "files": sorted(p.relative_to(v).as_posix() for p in v.rglob("*") if p.is_file())}
            return {"$file": rel.as_posix()}
        if not v.is_file():
            raise EngineError("bad_input", redact_url(f"input file not found: {v}"))
        sha = sha256_file(v)
        blobs[sha] = v
        return {"$blob": sha, "name": v.name}
    if isinstance(v, dict):
        return {str(k): encode_value(x, blobs, files_root=files_root) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [encode_value(x, blobs, files_root=files_root) for x in v]
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    raise EngineError("bad_input", f"cannot send a {type(v).__name__} to a remote worker")


def decode_value(v: Any, path_for: Callable[[str, Any], Path], prefixes: tuple[str, ...]) -> Any:
    """Inverse of `encode_value`: ``path_for(kind, ref)`` turns a ``$blob``/``$file``/``$dir`` ref into a local Path."""
    if isinstance(v, dict):
        if "$type" in v:
            cls = resolve_type(v["$type"], prefixes)
            fields = v.get("fields") or {}
            names = {f.name for f in dataclasses.fields(cls)}
            unknown = set(fields) - names
            if unknown:
                raise EngineError("bad_input", redact_url(f"{v['$type']}: unknown fields {', '.join(sorted(unknown))}"))
            try:
                return cls(**{k: decode_value(x, path_for, prefixes) for k, x in fields.items()})
            except TypeError as e:
                raise EngineError("bad_input", redact_url(f"{v['$type']}: {e}")) from e
        for kind in ("$blob", "$file", "$dir"):
            if kind in v:
                return path_for(kind, v)
        return {k: decode_value(x, path_for, prefixes) for k, x in v.items()}
    if isinstance(v, list):
        return [decode_value(x, path_for, prefixes) for x in v]
    return v


def safe_relpath(rel: str) -> PurePosixPath:
    """A relative POSIX path with no ``..``, root, drive or backslash. Raises EngineError(protocol)."""
    p = PurePosixPath(str(rel))
    if not rel or "\\" in rel or ":" in rel or p.is_absolute() or any(part in ("..", "") for part in p.parts):
        raise EngineError("protocol", redact_url(f"unsafe path from a remote worker: {rel!r}"))
    return p


_SHA_MEMO: dict[tuple[str, int, int], str] = {}


def sha256_file(p: Path) -> str:
    st = p.stat()
    key = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _SHA_MEMO:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        _SHA_MEMO[key] = h.hexdigest()
    return _SHA_MEMO[key]


# ------------------------------------------------------------------------------------------------- client
class Client:
    """HTTP client for one worker. Network and HTTP failures become ``EngineError("unavailable")`` so the run falls
    back to local backends; a malformed reply is ``protocol``."""

    def __init__(
        self,
        cfg: RemoteConfig,
        wake: Callable[[], None] | None = None,
        *,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ):
        self.cfg = cfg
        self._clock, self._sleep = clock, sleep  # None: the module's _clock / _sleep at call time
        self.waited = 0.0  # seconds this client spent waiting for a busy worker (the per-process budget)
        self.warned = False  # a busy fallback at selection time was already logged loudly
        self._known: dict | None = None
        self.wake = wake if wake is not None else (command_waker(cfg.wake_cmd) if cfg.wake_cmd else None)
        self._woken = False
        self._health: tuple[float, dict] | None = None
        self._down: EngineError | None = None  # the worker did not answer health (after the wake): not asked again
        self._have: set[str] = set()
        self._upload_locks: dict[str, threading.Lock] = {}
        self._upload_lock = threading.Lock()
        self._jobs: dict[object, set[str]] = {}
        self._heartbeat_stops: dict[tuple[object, str], threading.Event] = {}
        # owner event -> why this Rushes cancelled it; weak, so an owner that is gone takes its reason with it
        self._cancel_reasons: weakref.WeakKeyDictionary[threading.Event, str] = weakref.WeakKeyDictionary()
        self._unowned_jobs = object()
        self._unknown_cache_nonce = uuid.uuid4().hex
        self._jobs_lock = threading.Lock()
        self.said_local = False  # a worker that is not used (unreachable, refused) was already logged
        self.said_mismatches: set[str] = set()
        self.blocked_engines: dict[str, str] = {}  # preflight: worker lacks the concrete model this run selected
        self.cold_start: dict[str, Any] = {"attempts": 0, "waited_s": 0.0, "decision": "not_checked"}

    def __getstate__(self) -> dict[str, Any]:
        """A fresh connectionless client for a spawned process (bench rows and injected test workers)."""
        state = dict(self.__dict__)
        state.pop("_upload_lock", None)
        state.pop("_jobs_lock", None)
        state["_upload_locks"] = {}
        state["_jobs"] = {}
        state["_heartbeat_stops"] = {}
        state.pop("_cancel_reasons", None)  # not picklable; rebuilt empty by __setstate__
        state["_unowned_jobs"] = object()
        state["_unknown_cache_nonce"] = uuid.uuid4().hex
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._cancel_reasons = weakref.WeakKeyDictionary()
        self._upload_lock = threading.Lock()
        self._jobs_lock = threading.Lock()

    def _req(self, method: str, path: str, body: bytes | None = None, *, timeout: float, auth: bool = True, wait_s: int = 0):  # noqa: ANN202
        headers = {"User-Agent": "rushes-remote/1"}
        t0 = 0.0
        if wait_s > 0:  # a GPU gate in front of the worker may queue the request until the GPU is free
            headers["X-GPU-Wait"] = str(int(wait_s))
            timeout += wait_s
            t0 = self.now()
        if auth and self.cfg.token:
            headers["Authorization"] = f"Bearer {self.cfg.token}"
        if body is not None:
            headers["Content-Type"] = "application/octet-stream"
        req = urllib.request.Request(self.cfg.url + path, data=body, method=method, headers=headers)
        try:
            return self._open(req, method, path, timeout)
        finally:
            if wait_s > 0:  # time until the answer's headers: what a gate held the request in its queue (no marker
                self.waited += max(0.0, self.now() - t0)  # says it queued; a worker that answers at once costs ~0)

    def _open(self, req: urllib.request.Request, method: str, path: str, timeout: float):  # noqa: ANN202
        try:
            return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 - scheme checked in config_from_env
        except urllib.error.HTTPError as e:
            raise self._http_error(e, method, path) from e
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            raise EngineError(
                "unavailable",
                redact_url(
                    f"remote worker {self.cfg.url} unreachable ({method} {path.split('?')[0]}): {getattr(e, 'reason', e)}"
                ),
                fix="start the worker (python -m rushes.worker serve) or unset RUSHES_REMOTE_URL",
            ) from e

    def _http_error(self, e: urllib.error.HTTPError, method: str, path: str) -> EngineError:
        try:
            info = json.loads(e.read() or b"{}")
        except ValueError:
            info = {}
        err = info.get("error") if isinstance(info, dict) else None
        msg = (err.get("message") if isinstance(err, dict) else None) or (info.get("message") if isinstance(info, dict) else None)
        msg = msg or (err if isinstance(err, str) else "") or e.reason
        kind = err.get("kind") if isinstance(err, dict) and err.get("kind") in ENGINE_ERROR_KINDS else None
        busy = _busy_from_http(e, info, msg)
        if busy is not None:
            return busy
        if e.code in (401, 403):
            return EngineError(
                "unavailable",
                f"remote worker refused the token ({e.code})",
                fix="set RUSHES_REMOTE_TOKEN (or _FILE) to the worker's token",
            )
        if kind:
            return EngineError(kind, redact_url(f"remote worker: {msg}"))
        if e.code == 404 and method == "HEAD":
            return EngineError("bad_input", "not found")
        return EngineError("unavailable", redact_url(f"remote worker {method} {path.split('?')[0]}: HTTP {e.code} {msg}"))

    def now(self) -> float:
        return (self._clock or _clock)()

    def pause(self, s: float) -> None:
        (self._sleep or _sleep)(s)

    def left(self, policy: BusyPolicy) -> float:
        """Seconds of waiting ``policy`` still allows this client (0 unless the mode is ``wait``)."""
        return max(0.0, policy.wait_max - self.waited) if policy.mode == "wait" else 0.0

    def while_busy(
        self, fn: Callable[[int], Any], policy: BusyPolicy, on_wait: Callable[[WorkerBusy, float, float], None]
    ) -> Any:
        """``fn(wait_s)`` (one try; ``wait_s`` > 0 asks a gate to queue it that long), retried while the worker is busy
        and the wait budget lasts: between tries, ``on_wait(err, pause, left)`` then a sleep of ``retry_after`` (or
        `POLL_S`; at least 1 s), clamped to the budget left. The last `WorkerBusy` is raised when the budget is spent.
        Time a gate held a request in its queue (``X-GPU-Wait``) is charged to the budget by `_req`."""
        while True:
            left = self.left(policy)
            try:
                return fn(int(left))
            except WorkerBusy as e:
                left = self.left(policy)  # the try itself may have waited in a gate's queue
                if left <= 0:
                    raise
                pause = min(max(1.0, e.retry_after) if e.retry_after is not None else POLL_S, left)
                on_wait(e, pause, left)
                t0 = self.now()
                self.pause(pause)
                self.waited += max(pause, self.now() - t0)

    def health_for(self, policy: BusyPolicy, on_wait: Callable[[WorkerBusy, float, float], None]) -> dict:
        """`health`, waiting per ``policy`` while a gate in front of the worker answers busy. A busy answer kept from
        earlier in this process is asked again only while the wait budget lasts."""

        def once(wait_s: int) -> dict:
            if isinstance(self._down, WorkerBusy) and wait_s > 0:
                self._down = None  # the budget lasts: ask again
            return self.health(wait_s=wait_s)

        return self.while_busy(once, policy, on_wait)

    def wait_for_cold_start(
        self,
        window_s: float,
        on_wait: Callable[[EngineError, float, float], None] | None = None,
    ) -> dict:
        """Retry unavailable health answers with bounded exponential backoff for run preflight.

        A failed ordinary probe is memoized in ``_down`` so cache-key selection does not repeatedly hit a dead
        worker. Preflight deliberately clears only that unavailable answer between tries: a worker that finishes
        cold-starting inside ``window_s`` is selected, while token and protocol failures return immediately.
        ``cold_start`` records the attempts, wait and final decision for the run plan/events.
        """
        window = max(0.0, float(window_s))
        started, attempts, delay = self.now(), 0, 1.0
        tell = on_wait or (lambda e, pause, elapsed: None)
        while True:
            attempts += 1
            if self._down is not None and not isinstance(self._down, WorkerBusy):
                self._down = None
            try:
                answer = self.health(max_age=0.0)
                waited = max(0.0, self.now() - started)
                self.cold_start = {"attempts": attempts, "waited_s": round(waited, 3), "decision": "remote"}
                return answer
            except EngineError as e:
                elapsed = max(0.0, self.now() - started)
                retryable = e.kind == "unavailable" and not isinstance(e, WorkerBusy) and "token" not in e.fix
                left = max(0.0, window - elapsed)
                if not retryable or left <= 0:
                    self.cold_start = {
                        "attempts": attempts,
                        "waited_s": round(elapsed, 3),
                        "decision": "local",
                        "reason": e.message,
                    }
                    raise
                pause = min(delay, left)
                tell(e, pause, elapsed)
                before = self.now()
                self.pause(pause)
                # Injected clocks used by callers/tests need not advance during a no-op sleeper.
                if self.now() <= before and self._clock is not None:
                    started -= pause
                delay = min(delay * 2.0, 10.0)

    def known(self) -> dict | None:
        """This worker's last health answer kept in `known_health_dir` (from this or an earlier process), or None: no
        file, a file that is not a well-formed answer (corrupt, another protocol), or one older than `KNOWN_MAX_AGE_S`."""
        if self._known is None:
            try:
                doc = json.loads(self._known_file().read_text())
            except (OSError, ValueError):
                return None
            self._known = doc if _known_ok(doc) else None
        if self._known is not None and _wall() - self._known["saved_at"] > KNOWN_MAX_AGE_S:
            self._known = None
        return self._known

    def _known_file(self) -> Path:
        return known_health_dir() / f"{hashlib.sha256(self.cfg.url.encode()).hexdigest()[:16]}.json"

    def _remember(self, h: dict) -> None:
        """Keep ``h`` (engines, versions, machine label, GPU memory; never the token) for `known`: written atomically
        through a private temp file (mode 0600, unique per process and thread, removed on any error)."""
        keep = {
            "rushes_worker": h.get("rushes_worker"),
            "rushes_worker_minor": h.get("rushes_worker_minor", 0),
            "version": h.get("version"),
            "machine": h.get("machine") if isinstance(h.get("machine"), str) else "",
            "engines": h.get("engines") if isinstance(h.get("engines"), dict) else {},
            "device_memory_gb": h.get("device_memory_gb") if isinstance(h.get("device_memory_gb"), dict) else {},
            "saved_at": float(_wall()),
        }
        self._known = keep
        _write_private(self._known_file(), keep, "the worker's health answer")

    def _busy_file(self) -> Path:
        return self._known_file().with_suffix(".busy")

    def mark_busy(self, e: WorkerBusy) -> None:
        """Keep that the worker refused a job as busy, next to its kept health answer, until now + ``retry_after``
        (`BUSY_MARK_DEFAULT_S` when it gave none, at most `BUSY_MARK_MAX_S`): a gate that refuses only ``/v1/run``
        answers health 200, so without this mark a later run would not know a fallback result still stands."""
        ra = e.retry_after if e.retry_after is not None else BUSY_MARK_DEFAULT_S
        doc = {"until": float(_wall()) + min(max(ra, 0.0), BUSY_MARK_MAX_S), "reason": e.reason[:300]}
        _write_private(self._busy_file(), doc, "that the worker is busy")

    def clear_busy(self) -> None:
        """Drop the busy mark (`mark_busy`): the worker ran a job."""
        try:
            self._busy_file().unlink(missing_ok=True)
        except OSError:
            pass

    def busy_mark(self) -> str:
        """The reason of a busy mark (`mark_busy`) that has not expired; "" when there is none."""
        try:
            doc = json.loads(self._busy_file().read_text())
            until, reason = float(doc["until"]), doc.get("reason")
        except (OSError, ValueError, TypeError, KeyError):
            return ""
        return (reason if isinstance(reason, str) and reason else "busy") if until > _wall() else ""

    def busy_reason(self) -> str:
        """Why the worker is busy right now ("" when it is free or does not answer): a busy answer to the health check
        (a gate's 503) or a health of 200 whose ``busy`` field names a reason (the worker's ``--busy-cmd``). Asks the
        health once per client; never waits. A job refused as busy (`mark_busy`) counts until its mark expires, since a
        gate that guards only ``/v1/run`` answers health 200 meanwhile."""
        marked = self.busy_mark()
        if marked:
            return marked
        try:
            h = self.health()
        except WorkerBusy as e:
            return e.reason or "busy"
        except EngineError:
            return ""
        b = h.get("busy")
        return (b if isinstance(b, str) and b else "busy") if b else ""

    def health_or_known(self) -> dict:
        """`health`; while the worker is busy, its last known answer (`known`) when there is one. What engine choice
        and cache keys read, so a busy worker keeps its backends, model choice and keys."""
        try:
            return self.health()
        except WorkerBusy:
            k = self.known()
            if k is None:
                raise
            return k

    def health(self, max_age: float = math.inf, *, wait_s: int = 0) -> dict:
        """The worker's health, asked once per client by default (``max_age`` seconds to ask again): engine choice and
        cache keys see one answer for the whole run. When it does not answer and a wake hook is set, wake its machine
        once (per client) and retry until ``wake_timeout``; still nothing is ``unavailable``, and that answer is kept
        too, so a run waits for a worker that is down at most once. A busy worker refuses jobs at run time instead."""
        if self._down is not None:
            raise self._down
        try:
            return self._health_woken(max_age, wait_s)
        except EngineError as e:
            if e.kind == "unavailable":
                self._down = e
            raise

    def _health_woken(self, max_age: float, wait_s: int = 0) -> dict:
        try:
            return self._health_once(max_age, wait_s)
        except EngineError as e:
            if e.kind != "unavailable" or isinstance(e, WorkerBusy) or self.wake is None or self._woken or "token" in e.fix:
                raise  # a busy worker is up: never woken
        self._woken = True
        log(redact_url(f"remote: worker {self.cfg.url} not answering; waking its machine"))
        self.wake()
        deadline = time.monotonic() + self.cfg.wake_timeout
        while True:
            try:
                return self._health_once(max_age)
            except EngineError as e:
                if e.kind != "unavailable" or isinstance(e, WorkerBusy) or time.monotonic() >= deadline:
                    raise
            time.sleep(min(3.0, max(0.1, deadline - time.monotonic())))

    def _health_once(self, max_age: float, wait_s: int = 0) -> dict:
        now = time.monotonic()
        if self._health and now - self._health[0] < max_age:
            return self._health[1]
        with self._req("GET", "/v1/health", timeout=self.cfg.probe_timeout, wait_s=wait_s) as r:
            try:
                h = json.loads(r.read())
            except ValueError as e:
                raise EngineError("protocol", "remote worker health is not JSON") from e
        if not isinstance(h, dict) or h.get("rushes_worker") != PROTOCOL:
            peer = h.get("rushes_worker") if isinstance(h, dict) else h
            raise EngineError(
                "protocol",
                redact_url(
                    f"remote worker speaks protocol {peer!r}; this Rushes needs protocol {PROTOCOL}: "
                    "update the worker (pip install -U rushes on the worker machine)"
                ),
            )
        self._health = (now, h)
        self._remember(h)
        return h

    def has_blob(self, sha: str) -> bool:
        if sha in self._have:
            return True
        try:
            with self._req("HEAD", f"/v1/blobs/{sha}", timeout=30):
                self._have.add(sha)
                return True
        except EngineError as e:
            if e.kind == "bad_input":
                return False
            raise

    def forget_blob(self, sha: str) -> None:
        """Stop trusting that the worker has ``sha`` (the next `has_blob` asks it again)."""
        self._have.discard(sha)

    def put_blob(self, sha: str, path: Path) -> None:
        with self._upload_lock:
            lock = self._upload_locks.setdefault(sha, threading.Lock())
        with lock:  # two pipelined pieces can have the same proxy; only one may advance its chunk offsets
            if sha in self._have:
                return
            size = path.stat().st_size
            off = 0
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(self.cfg.chunk_bytes)
                    final = off + len(chunk) >= size
                    q = urllib.parse.urlencode({"offset": off, **({"final": 1} if final else {})})
                    with self._req("PUT", f"/v1/blobs/{sha}?{q}", chunk, timeout=300) as r:
                        r.read()
                    off += len(chunk)
                    if final:
                        break
            self._have.add(sha)

    def run(
        self,
        msg: dict,
        on_log: Callable[[str], None],
        *,
        wait_s: int = 0,
        on_utilization: Callable[[str, dict], None] | None = None,
        cancelled: threading.Event | None = None,
        on_warning: Callable[[str], None] | None = None,
        on_diagnostics: Callable[[dict], None] | None = None,
    ) -> dict:
        job = str(msg.get("job") or "")
        leased = bool(re.fullmatch(r"[0-9a-f]{32}", job)) and _number(msg.get("lease_s"))
        stop = threading.Event()
        completed = False
        owner = cancelled if cancelled is not None else self._unowned_jobs

        def heartbeat() -> None:
            lease = float(msg["lease_s"])
            interval = min(max(0.1, self.cfg.heartbeat_s), max(0.1, lease / 3))
            failing_since: float | None = None
            warned = False
            while not stop.wait(interval):
                try:
                    self.heartbeat_job(job)
                    failing_since, warned = None, False
                except EngineError as e:  # the POST may still be queued at a gate, or the job may just have completed
                    now = time.monotonic()
                    failing_since = now if failing_since is None else failing_since
                    if not warned and now - failing_since >= lease / 2 and not stop.is_set():
                        warned = True
                        log(
                            redact_url(
                                f"WARNING: remote: no heartbeat accepted for job {job[:8]} for {now - failing_since:.0f} s "
                                f"of its {lease:.0f} s lease ({e.message})"
                            )
                        )

        if leased:
            # Register first, then inspect the shared cancellation event while holding the same lock cancel_all uses.
            # A cancel racing this registration therefore either sees the job or makes this path cancel it itself.
            with self._jobs_lock:
                self._jobs.setdefault(owner, set()).add(job)
                self._heartbeat_stops[(owner, job)] = stop
                cancel_now = cancelled is not None and cancelled.is_set()
            if cancel_now:
                self.cancel_job(job)
                with self._jobs_lock:
                    self._discard_job(owner, job)
                raise self._cancelled_here(cancelled, "the remote job was cancelled before it started")
            threading.Thread(target=heartbeat, daemon=True, name="rushes-remote-heartbeat").start()
        body = json.dumps(msg).encode()
        try:
            if cancelled is not None and cancelled.is_set():
                raise self._cancelled_here(cancelled, "the remote job was cancelled before it started")
            response = self._req("POST", "/v1/run", body, timeout=self.cfg.run_idle_timeout, wait_s=wait_s)
            with response as r:
                for obj in self._broken_as_unavailable(_lines(r), "the run"):
                    if "ok" not in obj:
                        if isinstance(obj.get("log"), str):
                            on_log(redact_url(obj["log"]))
                        elif isinstance(obj.get("warning"), str):
                            text = redact_url(obj["warning"])
                            if on_warning is not None:
                                on_warning(text)
                            else:
                                on_log(f"warning: {text}")
                        elif isinstance(obj.get("diagnostics"), dict):
                            if on_diagnostics is not None:
                                on_diagnostics(obj["diagnostics"])
                        elif isinstance(obj.get("frames"), int) and not isinstance(obj["frames"], bool):
                            tick(obj["frames"])  # the worker's progress inside the piece (rushes.events.relay)
                        elif isinstance(obj.get("utilization"), dict) and on_utilization is not None:
                            on_utilization(machine_label(self), obj["utilization"])
                        continue
                    if isinstance(obj.get("utilization"), dict) and on_utilization is not None:
                        on_utilization(machine_label(self), obj["utilization"])
                    if obj["ok"] is True:
                        completed = True
                        self.clear_busy()
                        return obj
                    e = obj.get("error") if isinstance(obj.get("error"), dict) else {}
                    kind = e.get("kind") if e.get("kind") in ENGINE_ERROR_KINDS else "protocol"
                    text = str(e.get("message") or "")
                    if kind == "unavailable" and (e.get("busy") or text.startswith("worker busy: ")):
                        ra = e.get("retry_after")
                        raise WorkerBusy(text.removeprefix("worker busy: "), float(ra) if _number(ra, zero=True) else None)
                    if cancelled is not None and cancelled.is_set():  # this side asked: not the worker's failure
                        raise self._cancelled_here(cancelled, f"the worker stopped: {text}")
                    if e.get("lease_expired") is True:
                        raise LeaseExpired("failed", redact_url(f"remote worker: {text}"))
                    raise EngineError(
                        kind,
                        redact_url(f"remote worker: {e.get('message') or 'failed without a message'}"),
                        fix=redact_url(e.get("fix") or ""),
                    )
            raise EngineError("unavailable", "remote worker closed the connection before the result")
        finally:
            stop.set()
            if leased:
                with self._jobs_lock:
                    self._discard_job(owner, job)
                if not completed:
                    self.cancel_job(job)

    def _cancelled_here(self, cancelled: threading.Event | None, detail: str) -> EngineError:
        why = self._cancel_reasons.get(cancelled, "the run was cancelled") if cancelled is not None else "the run was cancelled"
        return EngineError("failed", redact_url(f"cancelled by this Rushes ({why}): {detail}"))

    def _discard_job(self, owner: object, job: str) -> None:
        """Remove one registered job. Caller holds ``_jobs_lock``."""
        jobs = self._jobs.get(owner)
        if jobs is not None:
            jobs.discard(job)
            if not jobs:
                self._jobs.pop(owner, None)
        self._heartbeat_stops.pop((owner, job), None)

    def get_file(self, job: str, rel: str, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        q = urllib.parse.quote(rel)
        with self._req("GET", f"/v1/jobs/{job}/files/{q}", timeout=300) as r, open(dst, "wb") as f:
            for _ in self._broken_as_unavailable(iter(lambda: r.read(1 << 20), b""), "a download", write=f.write):
                pass

    def _broken_as_unavailable(self, it: Iterator[Any], what: str, write: Callable[[Any], Any] | None = None) -> Iterator[Any]:
        """Items of ``it``; a connection that breaks mid-stream (the worker was stopped, say because its machine
        started a game) is ``unavailable``, so the run falls back to local backends instead of failing the stage."""
        try:
            for item in it:
                if write is not None:
                    write(item)
                yield item
        except (OSError, http.client.HTTPException) as e:
            raise EngineError(
                "unavailable", redact_url(f"remote worker connection broke during {what}: {type(e).__name__}: {e}")
            ) from e

    def delete_job(self, job: str) -> None:
        try:
            with self._req("DELETE", f"/v1/jobs/{job}", timeout=30) as r:
                r.read()
        except (EngineError, OSError, http.client.HTTPException):
            pass  # the worker also deletes jobs nobody collected

    def heartbeat_job(self, job: str) -> None:
        with self._req("POST", f"/v1/jobs/{job}/heartbeat", b"", timeout=10) as r:
            r.read()

    def cancel_job(self, job: str) -> None:
        """Best-effort explicit cancel; safe for a job that has already finished or never reached the worker."""
        for attempt in range(2):
            try:
                with self._req("DELETE", f"/v1/jobs/{job}", timeout=10) as r:
                    r.read()
                return
            except (EngineError, OSError, http.client.HTTPException) as e:  # a dead worker resets the connection
                action = "retrying once" if attempt == 0 else "giving up"
                reason = e.message if isinstance(e, EngineError) else f"{type(e).__name__}: {e}"
                log(redact_url(f"remote: cancelling job {job} failed ({reason}); {action}"))

    def cancel_all(self, cancelled: threading.Event | None = None, reason: str = "the run was cancelled") -> None:
        """Cancel one owner's current jobs and atomically close registration for calls sharing ``cancelled``;
        ``reason`` is what their errors say ("cancelled by this Rushes (<reason>)")."""
        owner = cancelled if cancelled is not None else self._unowned_jobs
        with self._jobs_lock:
            if cancelled is not None:
                self._cancel_reasons.setdefault(cancelled, reason)
                cancelled.set()
            jobs = list(self._jobs.get(owner, ()))
            for job in jobs:
                stop = self._heartbeat_stops.get((owner, job))
                if stop is not None:
                    stop.set()
        for job in jobs:
            self.cancel_job(job)


def _write_private(f: Path, doc: dict, what: str) -> None:
    """Write ``doc`` as JSON to ``f`` atomically through a private temp file (mode 0600, unique per process and thread,
    removed on any error). A convenience for keys while the worker is busy: an error is logged, never raised."""
    tmp = f.with_name(f".{f.name}.{uuid.uuid4().hex}.tmp")
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as out:
            out.write(json.dumps(doc, sort_keys=True))
        os.replace(tmp, f)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        log(redact_url(f"remote: cannot keep {what} ({e})"))


def _known_ok(doc: Any) -> bool:
    """A kept health answer `Client.known` may use: this protocol, ``engines`` and ``device_memory_gb`` objects, a
    ``machine`` text and a numeric ``saved_at``."""
    return (
        isinstance(doc, dict)
        and doc.get("rushes_worker") == PROTOCOL
        and isinstance(doc.get("rushes_worker_minor", 0), int)
        and not isinstance(doc.get("rushes_worker_minor", 0), bool)
        and doc.get("rushes_worker_minor", 0) >= 0
        and isinstance(doc.get("engines"), dict)
        and isinstance(doc.get("device_memory_gb"), dict)
        and isinstance(doc.get("machine"), str)
        and _number(doc.get("saved_at"), zero=True)
    )


def _number(v: Any, *, zero: bool = False) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and (v >= 0 if zero else v > 0)


def _busy_from_http(e: urllib.error.HTTPError, info: Any, msg: str) -> WorkerBusy | None:
    """A 503/429 that says the worker is busy (a ``Retry-After`` header, a ``retry_after`` field or an error naming
    busy), as `WorkerBusy`; None for any other answer (a gate switched off, a machine that did not wake)."""
    if e.code not in (429, 503):
        return None
    doc = info if isinstance(info, dict) else {}
    ra: float | None = None
    header = (e.headers.get("Retry-After") if e.headers else None) or ""
    if header.strip().isdigit():
        ra = float(header.strip())
    elif _number(doc.get("retry_after"), zero=True):
        ra = float(doc["retry_after"])
    err = doc.get("error")
    tag = err if isinstance(err, str) else (str(err.get("kind") or err.get("message") or "") if isinstance(err, dict) else "")
    named = "busy" in tag.lower()
    if ra is None and not named and not doc.get("busy"):
        return None
    reason = doc.get("reason") if isinstance(doc.get("reason"), str) and doc.get("reason") else (msg or "busy")
    return WorkerBusy(str(reason)[:300], ra)


_CLIENTS: dict[RemoteConfig, Client] = {}


def shared_client(cfg: RemoteConfig) -> Client:
    """The one `Client` of this process for ``cfg`` (one URL, token, timeouts): every selection and cache key of a run
    shares it, so the worker is probed (and woken) at most once per run."""
    c = _CLIENTS.get(cfg)
    if c is None:
        c = _CLIENTS[cfg] = Client(cfg)
    return c


def reset_clients() -> None:
    """Forget every shared client and its health answer (tests; a long-lived process that wants a fresh probe)."""
    _CLIENTS.clear()


def _lines(r: Any) -> Iterator[dict]:
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError as e:
            raise EngineError("protocol", redact_url(f"remote worker sent a line that is not JSON: {line[:200]!r}")) from e
        if not isinstance(obj, dict):
            raise EngineError("protocol", redact_url(f"remote worker sent a line that is not an object: {line[:200]!r}"))
        yield obj


# ------------------------------------------------------------------------------------------------- the engine
def _gate(
    engine: Engine, accel: str, env: Mapping[str, str], remote: str, families: Sequence[str] | None
) -> tuple[RemoteConfig, str] | None:
    """``(config, model backend of accel)`` when a configured worker may run ``engine`` at all, else None: the profile
    did not switch it off, ``RUSHES_REMOTE_URL`` is set, the family is allowed (environment and profile), the engine
    is in-process with a GPU backend and ``hardware.accel`` is not ``cpu``."""
    if remote == "off":
        return None
    try:
        cfg = config_from_env(env)
    except ValueError:
        return None
    m = engine.manifest
    if cfg is None or m.isolation != "inproc" or (cfg.families is not None and m.family not in cfg.families):
        return None
    if families and m.family not in families:
        return None
    if not any(b != "cpu" for b in m.backends):
        return None  # a CPU-only engine gains nothing remotely
    from ..hardware import model_backend  # noqa: PLC0415

    acc = model_backend(accel or "auto")
    if acc == "cpu":
        return None
    return cfg, acc


def offers(
    engine: Engine,
    accel: str,
    env: Mapping[str, str] = os.environ,
    *,
    remote: str = "auto",
    families: Sequence[str] | None = None,
) -> bool:
    """The configured worker advertises a GPU backend for ``engine`` (same id and version) that ``hardware.accel``
    allows (any under ``auto``; only that one when it names a model backend). Engine selection counts such an engine
    as available even when no local backend passes its probe. Never raises and never waits for a busy worker: a busy
    worker answers from its last known health (K2), so a cache key and the run choose the same engine (a refusal at run
    time then goes to the local choice, `BoundEngine.local`). It asks the worker's health once per process, so a
    worker that does not answer may run the wake hook (``RUSHES_REMOTE_WAKE``) once, as engine selection always did."""
    g = _gate(engine, accel, env, remote, families)
    if g is None:
        return False
    cfg, acc = g
    rb = all_remote_backends(engine, shared_client(cfg))
    return bool(rb if acc not in ENGINE_BACKENDS else [b for b in rb if b == PREFIX + acc])


def all_remote_backends(engine: Engine, client: Client) -> tuple[str, ...]:
    """Every ``remote:<b>`` backend the worker offers for this engine (same id and version), GPU only, or ``()``."""
    if engine.manifest.id in client.blocked_engines:
        return ()
    try:
        h = client.health_or_known()
    except EngineError:
        return ()
    m = engine.manifest
    info = (h.get("engines") or {}).get(m.id) or {}
    if info.get("version") != m.version:
        if info and m.id not in client.said_mismatches:
            client.said_mismatches.add(m.id)
            log(f"remote: {_version_mismatch(m, info)}")
        return ()
    return tuple(PREFIX + b for b in info.get("backends") or () if b != "cpu" and b in ENGINE_BACKENDS)


def _version_mismatch(manifest: Manifest, worker_info: Mapping[str, Any]) -> str:
    worker_version = printable(redact_url(str(worker_info.get("version") or "unknown")), 80)
    client_version = printable(redact_url(str(manifest.version)), 80)
    return f"worker {manifest.id} version {worker_version}, client {client_version}: update the worker"


def remote_backends(engine: Engine, client: Client) -> tuple[str, ...]:
    """``("remote:<b>",)`` for the worker's best GPU backend for this engine (same id and version), or ``()``."""
    return all_remote_backends(engine, client)[:1]


def machine_label(client: Client) -> str:
    """The worker's machine as its health reports it (``machine``, a short text such as the GPU's name); never a
    host name or address. ``"remote worker"`` when the worker does not say."""
    try:
        m = client.health_or_known().get("machine")
    except EngineError:
        return "remote worker"
    return redact_url(m.strip())[:80] if isinstance(m, str) and m.strip() else "remote worker"


def device_memory_gb(client: Client, backend: str) -> float | None:
    """Total memory in GB of the worker's GPU for ``backend`` as its health reports it; None when the worker does not
    say (an older worker) or does not answer."""
    try:
        mem = (client.health_or_known().get("device_memory_gb") or {}).get(backend)
    except (EngineError, AttributeError):
        return None
    return float(mem) if isinstance(mem, (int, float)) and not isinstance(mem, bool) and mem > 0 else None


def worker_for(
    engine: Engine,
    *,
    remote: str = "auto",
    env: Mapping[str, str] = os.environ,
    client: Client | None = None,
) -> tuple[RemoteEngine, tuple[str, ...], str] | None:
    """``(RemoteEngine, every remote backend it offers, machine label)`` for a configured worker, or None.

    The same gate as `wrap` (``hardware.remote`` not ``off``, ``RUSHES_REMOTE_URL`` set, family allowed, in-process
    engine with a GPU backend) but for every backend, not only the best: what ``rushes bench`` measures. ``client``
    replaces the one built from the environment (tests)."""
    if remote == "off":
        return None
    m = engine.manifest
    if client is None:
        try:
            cfg = config_from_env(env)
        except ValueError:
            return None
        if cfg is None or (cfg.families is not None and m.family not in cfg.families):
            return None
        client = shared_client(cfg)
    if m.isolation != "inproc" or not any(b != "cpu" for b in m.backends):
        return None
    rb = all_remote_backends(engine, client)
    return (RemoteEngine(engine, client), rb, machine_label(client)) if rb else None


@dataclass
class _TinyCall:
    req: Any
    ctx: EngineCtx
    wait_s: int
    timings: Any
    done: threading.Event = dataclasses.field(default_factory=threading.Event)
    result: Any = None
    error: BaseException | None = None


class LeaseExpired(EngineError):
    """The worker ended a job because its lease expired (no heartbeat in time) although this client did not cancel it:
    `RemoteEngine` leases the request again instead of failing the stage."""


class RemoteEngine:
    """Wraps a local engine: ``remote:<b>`` backends run on the worker, every other backend runs the local engine.

    ``policy`` says what a busy worker means (default ``fallback``: raise at once, as before K2; `select` passes the
    profile's), ``notify`` gets a line for the progress events, ``local`` are the local backends after the remote one
    (the first is where a fallback goes, for the notice and its estimate), ``warn`` gets the worker's warnings."""

    def __init__(
        self,
        inner: Engine,
        client: Client,
        *,
        policy: BusyPolicy | None = None,
        notify: Callable[[str], None] | None = None,
        local: Sequence[str] = (),
        warn: Callable[[str], None] | None = None,
    ):
        self.inner = inner
        self.client = client
        self.policy = policy or BusyPolicy(mode="fallback")
        self.notify = notify or (lambda s: None)
        self.warn = warn or (lambda s: None)
        self._batches: set[int] = set()  # inference batch widths the worker actually used (diagnostics only)
        self.local = tuple(local)
        self._tiny_lock = threading.Condition()
        self._tiny_pending: dict[tuple, list[_TinyCall]] = {}
        self._cancelled = threading.Event()

    def _on_diagnostics(self, found: dict) -> None:
        batches = found.get("inference_batches")
        if isinstance(batches, list):
            self._batches.update(b for b in batches if isinstance(b, int) and not isinstance(b, bool) and 0 < b <= 32)

    def run_diagnostics(self) -> dict[str, Any]:
        """For the stage's engine record (`BoundEngine.note_engine`): the worker's inference batch widths so far."""
        return {"worker_inference_batches": sorted(self._batches, reverse=True)} if self._batches else {}

    def cancel_all(self, reason: str = "the run was cancelled") -> None:
        """Stop this wrapper's current and not-yet-posted jobs, including a call still uploading its blobs."""
        self.client.cancel_all(self._cancelled, reason)

    def _check_cancelled(self, ctx: EngineCtx) -> None:
        if self._cancelled.is_set() or ctx.cancelled():
            raise self.client._cancelled_here(self._cancelled, "the remote job was cancelled before it started")

    def _on_wait(self, e: WorkerBusy, pause: float, left: float) -> None:
        msg = wait_message(e, pause, left)
        log(f"{self.manifest.id}: {msg}")
        self.notify(msg)

    @property
    def manifest(self) -> Manifest:
        return self.inner.manifest

    def probe(self, backend: str) -> bool:
        if not backend.startswith(PREFIX):
            return self.inner.probe(backend)
        try:
            return backend in remote_backends(self.inner, self.client)
        except Exception:  # noqa: BLE001 - a probe never raises
            return False

    def resolve_params(self, params: dict, backend: str) -> tuple[dict, str]:
        """The wrapped engine's resolver. For a ``remote:<b>`` backend it chooses for the worker's GPU: the device
        memory its health reports stands in for this machine's (`hardware.assume_device_memory`), and unknown memory
        is the resolver's own unknown-memory choice. An engine-specific remote resolver may also consume advertised
        capabilities (BiRefNet uses the worker's fp16 converter availability). Thus ``"auto"`` values are concrete
        before the cache key, stage record and request exist; the worker never resolves them on its own."""
        resolve = getattr(self.inner, "resolve_params", None)
        if resolve is None:
            return dict(params), ""
        if not backend.startswith(PREFIX):
            return resolve(params, backend)
        from .. import hardware  # noqa: PLC0415

        b = backend[len(PREFIX) :]
        with hardware.assume_device_memory(b, device_memory_gb(self.client, b)):
            remote_resolve = getattr(self.inner, "remote_resolve_params", None)
            if callable(remote_resolve):
                out, why = remote_resolve(params, b, self.cache_material(backend))
            else:
                out, why = resolve(params, b)
        return out, (f"{machine_label(self.client)}: {why}" if why else "")

    def cache_material(self, backend: str) -> dict[str, Any]:
        """The worker's output-affecting choices, advertised by health and folded into client cache fingerprints."""
        from .ports import engine_cache_material, remote_engine_cache_material  # noqa: PLC0415

        if not backend.startswith(PREFIX):
            return engine_cache_material(self.inner, backend)
        worker_backend = backend[len(PREFIX) :]
        try:
            answer = self.client.health_or_known()
            info = (answer.get("engines") or {}).get(self.manifest.id) or {}
            material = (info.get("cache_material") or {}).get(worker_backend)
            if isinstance(material, dict):
                return material
        except (AttributeError, EngineError):
            # A first-ever busy answer has no worker facts. Use the configured/default choice below: a transient busy
            # state must not change the stage key, and a later known health answer can supply a recorded worker choice.
            pass
        from .. import hardware  # noqa: PLC0415

        with hardware.assume_device_memory(worker_backend, device_memory_gb(self.client, worker_backend)):
            return remote_engine_cache_material(self.inner, worker_backend)

    def request_cache_material(
        self, req: Any, backend: str, params: dict[str, Any], advertised: dict[str, Any]
    ) -> dict[str, Any]:
        """Turn worker settings advertised before a run into request-specific output material."""
        get = getattr(self.inner, "remote_request_cache_material", None)
        if not backend.startswith(PREFIX) or not callable(get):
            return advertised
        return get(req, backend[len(PREFIX) :], params, advertised)

    def run(self, req: Any, ctx: EngineCtx) -> Any:
        if not ctx.backend.startswith(PREFIX):
            return self.inner.run(req, ctx)
        try:
            return self.client.while_busy(lambda w: self._run_remote(req, ctx, w), self.policy, self._on_wait)
        except WorkerBusy as e:
            self.client.mark_busy(e)
            if self.policy.mode == "fail":
                raise busy_failure(e) from e
            waited, policy, rid, err = self.client.waited, self.policy, self.manifest.id, e  # `e` ends with the block

            def renotice(engine_id: str, backend: str) -> dict:
                n = busy_notice(engine_id, req, ctx.backend, backend, err, policy, waited)
                return {**n, "engine": rid}

            e.renotice = renotice
            if self.local:
                e.notice = renotice(rid, self.local[0])
                log(f"WARNING: {rid}: {e.notice['message']}")
                self.notify(e.notice["message"])
            else:  # no local backend here: the stage's local engine choice (`BoundEngine.to_local`) says where it went
                e.notice = renotice(rid, "a local engine")
            raise

    def _run_remote(self, req: Any, ctx: EngineCtx, wait_s: int) -> Any:
        """Send ``req`` to the worker. An engine with a ``remote_split`` (``matte/birefnet``) sends its own, smaller
        request through it instead (only the proxy and the low-resolution result cross the network)."""
        split = getattr(self.inner, "remote_split", None)
        if callable(split):
            material = self.request_cache_material(req, ctx.backend, ctx.params, self.cache_material(ctx.backend))
            fixed = dataclasses.replace(ctx, cache_material=material)
            return split(req, fixed, lambda r, timings: self._send(r, fixed, wait_s, timings))
        return self._send(req, ctx, wait_s, None)

    def _send(self, req: Any, ctx: EngineCtx, wait_s: int, timings: Any) -> Any:
        """``timings`` (a `rushes.engines.matte.Timings` or None) gets the upload and download seconds."""
        matte_types = importlib.import_module("rushes.engines.matte")

        if isinstance(req, matte_types.MatteLowReq):
            try:
                threshold = max(0, int(os.environ.get("RUSHES_REMOTE_TINY_FRAMES") or 48))
            except ValueError:
                threshold = 48
            frames = getattr(timings, "frames", None)
            if isinstance(frames, int) and frames < threshold:
                return self._send_tiny(req, ctx, wait_s, timings)
        return self._send_one(req, ctx, wait_s, timings)

    def _send_tiny(self, req: Any, ctx: EngineCtx, wait_s: int, timings: Any) -> Any:
        """Coalesce concurrently prepared tiny matte proxies into one protocol-3 job and split its result."""
        matte_types = importlib.import_module("rushes.engines.matte")

        call = _TinyCall(req, ctx, wait_s, timings)
        key = (req.width, req.height, float(req.fps), req.batch, ctx.backend, json.dumps(ctx.params, sort_keys=True))
        with self._tiny_lock:
            pending = self._tiny_pending.setdefault(key, [])
            pending.append(call)
            leader = len(pending) == 1
            self._tiny_lock.notify_all()
            if leader:
                deadline = time.monotonic() + 0.05
                while len(pending) < 8 and time.monotonic() < deadline:
                    self._tiny_lock.wait(deadline - time.monotonic())
                group = self._tiny_pending.pop(key)
            else:
                group = []
        if leader:
            try:
                if len(group) == 1:
                    results = [self._send_one(req, ctx, wait_s, timings)]
                else:
                    got = self._send_one(matte_types.MatteLowBatchReq([x.req for x in group]), ctx, wait_s, None)
                    if not isinstance(got, matte_types.MatteLowBatchRes) or len(got.results) != len(group):
                        raise EngineError("protocol", "remote worker returned the wrong number of tiny matte results")
                    results = got.results
                for item, result in zip(group, results, strict=True):
                    src = Path(result.alpha)
                    dst = item.ctx.scratch / f"alpha-lo-{uuid.uuid4().hex}.mkv"
                    if src != dst:
                        try:
                            os.link(src, dst)
                        except OSError:
                            shutil.copy2(src, dst)
                    item.result = dataclasses.replace(result, alpha=dst)
            except BaseException as e:  # every waiter sees the same batch failure
                for item in group:
                    item.error = e
            finally:
                for item in group:
                    item.done.set()
        call.done.wait()
        if call.error is not None:
            raise call.error
        return call.result

    def _send_one(self, req: Any, ctx: EngineCtx, wait_s: int, timings: Any) -> Any:
        """Upload, run and download exactly one wire request (which may itself contain a tiny-piece batch)."""
        self._check_cancelled(ctx)
        m = self.manifest
        blobs: dict[str, Path] = {}
        wire = encode_value(req, blobs)

        def upload(recheck: bool) -> None:
            """Every input on the worker. ``recheck`` (a re-lease): ask the worker again instead of trusting the memo,
            because it may have evicted a blob once the expired job's links were removed."""
            t0 = time.perf_counter()
            for sha, path in blobs.items():
                if recheck:
                    self.client.forget_blob(sha)
                if not self.client.has_blob(sha):
                    ctx.log(redact_url(f"uploading {path.name} ({path.stat().st_size / 1e6:.1f} MB) to the remote worker"))
                    self.client.put_blob(sha, path)
                self._check_cancelled(ctx)
            if timings is not None:
                timings.add("upload", time.perf_counter() - t0)

        upload(False)
        msg = {
            "rushes_worker": PROTOCOL,
            "rushes_worker_minor": PROTOCOL_MINOR,
            "engine": m.id,
            "version": m.version,
            "backend": ctx.backend[len(PREFIX) :],
            "params": ctx.params,
            "req": wire,
        }
        self._check_cancelled(ctx)
        run_kw: dict[str, Any] = {"wait_s": wait_s}
        run_kw["cancelled"] = self._cancelled
        if ctx.utilization is not None:
            run_kw["on_utilization"] = ctx.utilization

        def on_warning(s: str) -> None:  # the worker's own warning (VRAM pressure): a run warning, not just a log line
            ctx.log(f"remote: warning: {s}")
            self.warn(s)

        run_kw["on_warning"] = on_warning
        run_kw["on_diagnostics"] = self._on_diagnostics
        for attempt in range(LEASE_RETRIES + 1):
            requested_job = uuid.uuid4().hex
            msg |= {"job": requested_job, "lease_s": self.client.cfg.lease_s}
            try:
                r = self.client.run(msg, lambda s: ctx.log(f"remote: {s}"), **run_kw)
                break
            except LeaseExpired as e:
                # Both sides are alive (the worker answered, this client still wants the job), but heartbeats were
                # late: lease the same request again under a new job id. Never a fallback to local backends.
                if attempt == LEASE_RETRIES or self._cancelled.is_set() or ctx.cancelled():
                    raise
                on_warning(
                    f"{e.message.removeprefix('remote worker: ')}; leasing it again (retry {attempt + 1} of {LEASE_RETRIES})"
                )
                upload(True)
        job = str(r.get("job") or "")
        if not re.fullmatch(r"[0-9a-f]{8,64}", job):
            raise EngineError("protocol", "remote worker result without a valid job id")
        if requested_job and job != requested_job:
            raise EngineError("protocol", "remote worker returned a different job id")
        try:

            def fetch(kind: str, ref: dict) -> Path:
                if kind == "$blob":
                    raise EngineError("protocol", "remote worker result refers to an input blob")
                rel = safe_relpath(ref.get(kind, ""))
                local = ctx.scratch.joinpath(*rel.parts)
                if kind == "$dir":
                    for f in ref.get("files") or []:
                        sub = safe_relpath(f)
                        self.client.get_file(job, f"{rel.as_posix()}/{sub.as_posix()}", local.joinpath(*sub.parts))
                    local.mkdir(parents=True, exist_ok=True)
                else:
                    self.client.get_file(job, rel.as_posix(), local)
                return local

            t1 = time.perf_counter()
            res = decode_value(r.get("res"), fetch, self.trusted)
            if timings is not None:
                timings.add("download", time.perf_counter() - t1)
            return res
        finally:
            self.client.delete_job(job)

    @property
    def trusted(self) -> tuple[str, ...]:
        """Modules a result type may come from: Rushes itself and the module that defines the wrapped engine."""
        fn = getattr(self.inner, "fn", None)
        mod = getattr(fn, "__module__", None) or type(self.inner).__module__
        return TYPE_PREFIXES + ((mod,) if mod else ())


def wrap(
    engine: Engine,
    backends: tuple[str, ...],
    accel: str,
    env: Mapping[str, str] = os.environ,
    *,
    remote: str = "auto",
    families: Sequence[str] | None = None,
    policy: BusyPolicy | None = None,
    notify: Callable[[str], None] | None = None,
    notices: list[dict] | None = None,
    probe: bool = False,
    warn: Callable[[str], None] | None = None,
) -> tuple[Engine, tuple[str, ...]]:
    """``(engine, backends)`` with the configured worker's backend first, or unchanged when no worker applies.

    ``remote`` and ``families`` are the profile's ``hardware.remote`` / ``hardware.remote_families``: ``off`` keeps
    every engine local whatever the environment says; a non-empty family list restricts on top of
    ``RUSHES_REMOTE_FAMILIES`` (a family must be in both). ``policy`` (default ``fallback``) applies when the worker's
    health answers busy: wait for it, or keep the engine local with a ``remote_busy`` notice appended to ``notices``
    (logged and sent to ``notify`` once per process), or raise `busy_failure`. ``warn`` gets the worker's own
    warnings during a job (its GPU memory is short, inference slowed down) for the run's warning events.

    ``probe`` (cache keys, `pipeline._engine_fp`): ask the health once, never wait, never fail. A busy worker keeps
    its remote backend in front, from its last known health answer (or as ``remote:<accel or gpu>`` without one), so
    a busy worker never changes a stage key: a cached re-run stays a hit, whatever the policy."""
    g = _gate(engine, accel, env, remote, families)
    if g is None:
        return engine, backends
    cfg, acc = g
    m = engine.manifest
    pol = policy or BusyPolicy(mode="fallback")
    say = notify or (lambda s: None)
    rem = RemoteEngine(engine, shared_client(cfg), policy=pol, notify=say, local=backends, warn=warn)
    if probe:
        try:
            rem.client.health()
        except WorkerBusy:
            if rem.client.known() is None:  # nothing kept: still a GPU backend in the key
                return _front(engine, rem, (PREFIX + (acc if acc in ENGINE_BACKENDS else "gpu"),), backends, acc)
        except EngineError as e:
            _say_local(rem.client, m.id, e, backends)
            return engine, backends
        return _front(engine, rem, remote_backends(engine, rem.client), backends, acc)
    try:
        rem.client.health_for(pol, rem._on_wait)
    except WorkerBusy as e:
        if pol.mode == "fail":
            raise busy_failure(e) from e
        to = backends[0] if backends else "a local engine"
        n = busy_notice(m.id, None, PREFIX + (acc if acc in ENGINE_BACKENDS else "gpu"), to, e, pol, rem.client.waited)
        if notices is not None:
            notices.append(n)
        if not rem.client.warned:
            rem.client.warned = True
            log(f"WARNING: {m.id}: {n['message']}")
            say(n["message"])
        return engine, backends
    except EngineError as e:
        _say_local(rem.client, m.id, e, backends)  # unreachable or refused: local backends, said once
        return engine, backends
    return _front(engine, rem, remote_backends(engine, rem.client), backends, acc)


def _say_local(client: Client, engine_id: str, e: EngineError, backends: tuple[str, ...]) -> None:
    """Log once per worker and process why a configured worker is not used and that the run stays on this machine."""
    if client.said_local:
        return
    client.said_local = True
    where = f"on {backends[0]}" if backends else "on this machine"
    log(redact_url(f"remote: worker not used ({e.message}); {engine_id} and later model stages run locally {where}"))


def _front(
    engine: Engine, rem: RemoteEngine, rb: tuple[str, ...], backends: tuple[str, ...], acc: str
) -> tuple[Engine, tuple[str, ...]]:
    """The remote backends ``rb`` (only ``remote:<acc>`` when ``hardware.accel`` names a model backend) with the local
    ``backends``, through ``rem``; the plain engine when none is left (`_order`)."""
    order = _order(rb, backends, acc)
    return (engine, backends) if order is None else (rem, order)


def _order(rb: tuple[str, ...], backends: tuple[str, ...], acc: str) -> tuple[str, ...] | None:
    """The remote backends ``rb`` placed among the local ``backends``, or None when no remote backend is left.

    In front when the worker's best backend ranks at least as high as the best local one (`_rank`: the
    ``MODEL_BACKENDS`` order, CPU last); under ``auto`` a worker GPU that ranks below a local GPU goes after the local
    GPU backends, still before CPU. Only ``remote:<acc>`` when ``hardware.accel`` names a model backend."""
    if acc in ENGINE_BACKENDS:
        rb = tuple(b for b in rb if b == PREFIX + acc)
    if not rb:
        return None
    if not backends or _rank(rb[0][len(PREFIX) :]) <= _rank(backends[0]):
        return rb + backends
    gpu = tuple(b for b in backends if b != "cpu")
    return gpu + rb + tuple(b for b in backends if b == "cpu")


# ------------------------------------------------------------------------------------------------- rushes doctor
# `rushes doctor`'s socket timeout for the worker's health without --wake-remote: each network step (connect, each
# read) gets this long, so a slow trickling answer can take longer in total.
DOCTOR_PROBE_S = 5.0
NOT_HTTP = "(not an http(s) URL)"
# control characters, Unicode bidi overrides/isolates and line/paragraph separators
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\u202a-\u202e\u2066-\u2069]+")
_ENGINE_ID = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def printable(text: Any, limit: int = 300) -> str:
    """``text`` with control characters (escape sequences, bells, carriage returns, newlines), Unicode bidi controls and
    line separators replaced by a space,
    stripped and cut to ``limit``: what a worker says may be printed to a terminal."""
    return _CONTROL.sub(" ", str(text)).strip()[:limit]


def _host_port(p: urllib.parse.SplitResult) -> str:
    host = p.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    try:
        port = f":{p.port}" if p.port else ""
    except ValueError:
        port = ""
    return host + port if host else ""


def display_url(url: str) -> str:
    """The worker's address as doctor shows it: scheme, host, port and path; never ``user:password@``, a query or a
    fragment (where a token could hide). Anything that is not an http(s) URL with a host (no scheme, another scheme,
    a token pasted by mistake) is only `NOT_HTTP`: none of it is shown."""
    try:
        p = urllib.parse.urlsplit(str(url).strip())
        hp = _host_port(p) if p.scheme.lower() in ("http", "https") else ""
    except ValueError:
        hp = ""
    return printable(redact_url(f"{p.scheme.lower()}://{hp}{p.path.rstrip('/')}"), 200) if hp else NOT_HTTP


@dataclass
class RemoteStatus:
    """What `rushes doctor` found about the configured worker (`doctor_probe`).

    ``state``: ``none`` (no RUSHES_REMOTE_URL), ``off`` (``hardware.remote = "off"``), ``invalid`` (a bad URL or token
    file), ``unreachable``, ``refused`` (the token), ``protocol`` (not a Rushes worker of this protocol), ``busy`` or
    ``ok``. ``client`` is the client the plan asks (not part of `as_dict`)."""

    state: str
    reason: str = ""
    worker: str = ""
    machine: str = ""
    version: str = ""
    engines: dict = dataclasses.field(default_factory=dict)
    device_memory_gb: dict = dataclasses.field(default_factory=dict)
    mismatches: list[str] = dataclasses.field(default_factory=list)
    client: Client | None = None

    def as_dict(self) -> dict:
        return {
            "state": self.state,
            "reason": self.reason,
            "worker": self.worker,
            "machine": self.machine,
            "version": self.version,
            "engines": self.engines,
            "device_memory_gb": self.device_memory_gb,
            "mismatches": self.mismatches,
        }


def doctor_probe(env: Mapping[str, str] = os.environ, *, remote: str = "auto", wake: bool = False) -> RemoteStatus:
    """Ask the configured worker's health once for `rushes doctor`: with at most `DOCTOR_PROBE_S` seconds and no wake
    hook, unless ``wake`` (``--wake-remote``) asks for the configured probe timeout and ``RUSHES_REMOTE_WAKE``. Never
    raises; reasons never carry the token or URL credentials."""
    url = (env.get("RUSHES_REMOTE_URL") or "").strip()
    if not url:
        return RemoteStatus("none")
    shown = display_url(url)
    if remote == "off":
        return RemoteStatus("off", 'hardware.remote = "off" in the profile', worker=shown)
    try:
        cfg = config_from_env(env)
    except ValueError:
        return RemoteStatus("invalid", "RUSHES_REMOTE_URL must start with http:// or https://", worker=shown)
    except OSError as e:
        return RemoteStatus("invalid", redact_url(f"cannot read RUSHES_REMOTE_TOKEN_FILE ({e.strerror or e})"), worker=shown)
    if cfg is None:
        return RemoteStatus("none")
    if not wake:
        cfg = dataclasses.replace(cfg, probe_timeout=min(cfg.probe_timeout, DOCTOR_PROBE_S), wake_cmd="")
    client = Client(cfg)

    def clean(msg: str) -> str:
        return printable(redact_url(msg))

    try:
        h = client.health()
    except WorkerBusy as e:
        return RemoteStatus("busy", clean(e.reason or "busy"), worker=shown, client=client)
    except EngineError as e:
        state = "refused" if "token" in e.message else ("protocol" if e.kind == "protocol" else "unreachable")
        return RemoteStatus(state, clean(e.message), worker=shown, client=client)
    m = h.get("machine")
    engines = {}
    for eid, info in (h.get("engines") if isinstance(h.get("engines"), dict) else {}).items():
        if isinstance(eid, str) and _ENGINE_ID.match(eid) and isinstance(info, dict):  # worker text reaches a terminal
            bs = [b for b in info.get("backends") or [] if b in ENGINE_BACKENDS]
            engines[eid] = {"version": printable(redact_url(info.get("version") or ""), 80), "backends": bs}
            if isinstance(info.get("models"), list):
                engines[eid]["models"] = [printable(x, 100) for x in info["models"] if isinstance(x, str)][:100]
    mem = h.get("device_memory_gb") if isinstance(h.get("device_memory_gb"), dict) else {}
    mismatches: list[str] = []
    try:
        builtin_ports = importlib.import_module("rushes.engines").builtin_ports
        local = {eng.manifest.id: eng.manifest for port in builtin_ports() for eng in port.engines().values()}
        mismatches = [
            _version_mismatch(local[eid], info)
            for eid, info in engines.items()
            if eid in local and info.get("version") != local[eid].version
        ]
    except Exception:  # noqa: BLE001 - compatibility advice must never make doctor itself fail
        pass
    st = RemoteStatus(
        "ok",
        worker=shown,
        machine=printable(redact_url(m), 80) if isinstance(m, str) else "",
        version=printable(redact_url(h.get("version") or ""), 40),
        engines=engines,
        device_memory_gb={b: v for b, v in mem.items() if b in ENGINE_BACKENDS},
        mismatches=mismatches,
        client=client,
    )
    busy = h.get("busy") or client.busy_mark()
    if busy:
        st.state, st.reason = "busy", clean(busy if isinstance(busy, str) else "busy")
    return st


def plan_backends(
    engine: Engine,
    backends: tuple[str, ...],
    accel: str,
    client: Client,
    env: Mapping[str, str] = os.environ,
    *,
    remote: str = "auto",
    families: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """The backends a run would try for ``engine``, best first, with ``client``'s worker placed as `wrap` places it
    (same gate and ranking): what `rushes doctor` shows. ``backends`` unchanged when the worker does not apply."""
    g = _gate(engine, accel, env, remote, families)
    if g is None:
        return backends
    order = _order(all_remote_backends(engine, client), backends, g[1])
    return backends if order is None else order


def _rank(backend: str) -> int:
    from ..hardware import MODEL_BACKENDS, model_backend  # noqa: PLC0415

    b = model_backend(backend)
    return MODEL_BACKENDS.index(b) if b in MODEL_BACKENDS else 0  # "gpu" (a busy worker's key placeholder): a GPU
