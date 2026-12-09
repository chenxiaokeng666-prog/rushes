"""Remote workers: run an engine on another machine's GPU over HTTP (DESIGN 8.6, 8.7; docs/remote-workers.md).

A **remote worker** is ``python -m rushes.worker serve`` on a machine with a better GPU (a desktop with an NVIDIA card,
say), the same Rushes version and the engine's runtime and weights. This module is the client side: when
``RUSHES_REMOTE_URL`` is set, `wrap` puts a ``remote:<backend>`` backend (for example ``remote:cuda``) in front of an
engine's local backends. ``BoundEngine``'s normal fallback does the rest: if the worker is unreachable, busy (its owner
is gaming) or fails on its GPU, the run moves on to the local backends, CPU last, and the fallback is recorded.

The wire protocol mirrors the subprocess protocol (JSON lines, files for bulk data), over HTTP:

    GET    /v1/ping                         -> {"ok": true}                          (no token: a liveness check)
    GET    /v1/health                       -> {"rushes_worker": 1, "version", "busy", "machine",
                                                "engines": {id: {version, backends}}, "device_memory_gb": {backend: GB}}
    HEAD   /v1/blobs/<sha256>               -> 200 if the worker has the file, 404 if not
    PUT    /v1/blobs/<sha256>?offset=N[&final=1]  body = the next chunk; final checks the sha256
    POST   /v1/run   {"rushes_worker": 1, "engine", "backend", "params", "req"}
           -> JSON lines: {"log": "..."} ... then {"ok": true, "job", "res"} or {"ok": false, "error": {kind, message}}
    GET    /v1/jobs/<job>/files/<relpath>   -> a result file
    DELETE /v1/jobs/<job>

Every request but ping carries ``Authorization: Bearer <token>``. Inputs travel once: a file in the request is uploaded
under its sha256 (in chunks, so proxies never hold a whole rush) and reused by later ranges. Requests and results are
dataclasses; ``Path`` fields become ``{"$blob": sha, "name"}`` going out and ``{"$file": relpath}`` coming back, and
the client downloads result files into the engine's scratch folder, so the result looks exactly like a local one.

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

``hardware.accel = "cpu"`` keeps everything local; ``hardware.accel = "cuda"`` (or another model backend) uses the
worker only for that backend. The profile can switch the worker off (``hardware.remote = "off"``, which wins over the
environment) or name the families it may run (``hardware.remote_families``, intersected with RUSHES_REMOTE_FAMILIES).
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
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ..util import log
from .ports import ENGINE_BACKENDS, ENGINE_ERROR_KINDS, Engine, EngineCtx, EngineError, Manifest

PROTOCOL = 1
PREFIX = "remote:"
CHUNK_BYTES = 32 << 20
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
TYPE_PREFIXES: tuple[str, ...] = ("rushes.",)  # request/result types a worker may import


# ------------------------------------------------------------------------------------------------- config
@dataclass(frozen=True)
class RemoteConfig:
    url: str
    token: str = ""
    families: frozenset[str] | None = None
    probe_timeout: float = 10.0
    chunk_bytes: int = CHUNK_BYTES
    run_idle_timeout: float = 900.0  # longest silence while a job runs (the worker sends a line every 15 s)
    wake_cmd: str = ""
    wake_timeout: float = 180.0


def config_from_env(env: Mapping[str, str] = os.environ) -> RemoteConfig | None:
    """The remote worker configured in ``env``, or None. Raises ValueError for a URL that is not http(s)."""
    url = (env.get("RUSHES_REMOTE_URL") or "").strip().rstrip("/")
    if not url:
        return None
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise ValueError(f"RUSHES_REMOTE_URL must be http:// or https://, not {url!r}")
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
                log(f"remote: wake command exited {p.returncode}: {(p.stderr or p.stdout).strip()[:200]}")
        except (OSError, subprocess.TimeoutExpired) as e:
            log(f"remote: wake command failed: {e}")

    return wake


# ------------------------------------------------------------------------------------------------- wire values
def type_name(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def resolve_type(name: str, prefixes: tuple[str, ...]) -> type:
    """A dataclass named ``module:QualName``, imported only from modules under ``prefixes``."""
    mod, _, qual = str(name).partition(":")
    if not qual or not any(mod == p.rstrip(".") or mod.startswith(p) for p in prefixes):
        raise EngineError("bad_input", f"type {name!r} is not allowed here (allowed modules: {', '.join(prefixes)})")
    try:
        obj: Any = importlib.import_module(mod)
        for part in qual.split("."):
            obj = getattr(obj, part)
    except (ImportError, AttributeError) as e:
        raise EngineError("bad_input", f"unknown type {name!r}: {e}") from e
    if not (isinstance(obj, type) and dataclasses.is_dataclass(obj)):
        raise EngineError("bad_input", f"type {name!r} is not a dataclass")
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
                raise EngineError("protocol", f"result path {v.name} is outside the job folder") from e
            if v.is_dir():
                return {"$dir": rel.as_posix(), "files": sorted(p.relative_to(v).as_posix() for p in v.rglob("*") if p.is_file())}
            return {"$file": rel.as_posix()}
        if not v.is_file():
            raise EngineError("bad_input", f"input file not found: {v}")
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
                raise EngineError("bad_input", f"{v['$type']}: unknown fields {', '.join(sorted(unknown))}")
            try:
                return cls(**{k: decode_value(x, path_for, prefixes) for k, x in fields.items()})
            except TypeError as e:
                raise EngineError("bad_input", f"{v['$type']}: {e}") from e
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
        raise EngineError("protocol", f"unsafe path from a remote worker: {rel!r}")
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

    def __init__(self, cfg: RemoteConfig, wake: Callable[[], None] | None = None):
        self.cfg = cfg
        self.wake = wake if wake is not None else (command_waker(cfg.wake_cmd) if cfg.wake_cmd else None)
        self._woken = False
        self._health: tuple[float, dict] | None = None
        self._down: EngineError | None = None  # the worker did not answer health (after the wake): not asked again
        self._have: set[str] = set()

    def _req(self, method: str, path: str, body: bytes | None = None, *, timeout: float, auth: bool = True):  # noqa: ANN202
        headers = {"User-Agent": "rushes-remote/1"}
        if auth and self.cfg.token:
            headers["Authorization"] = f"Bearer {self.cfg.token}"
        if body is not None:
            headers["Content-Type"] = "application/octet-stream"
        req = urllib.request.Request(self.cfg.url + path, data=body, method=method, headers=headers)
        try:
            return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 - scheme checked in config_from_env
        except urllib.error.HTTPError as e:
            raise self._http_error(e, method, path) from e
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            raise EngineError(
                "unavailable",
                f"remote worker {self.cfg.url} unreachable ({method} {path.split('?')[0]}): {getattr(e, 'reason', e)}",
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
        if e.code in (401, 403):
            return EngineError(
                "unavailable",
                f"remote worker refused the token ({e.code})",
                fix="set RUSHES_REMOTE_TOKEN (or _FILE) to the worker's token",
            )
        if kind:
            return EngineError(kind, f"remote worker: {msg}")
        if e.code == 404 and method == "HEAD":
            return EngineError("bad_input", "not found")
        return EngineError("unavailable", f"remote worker {method} {path.split('?')[0]}: HTTP {e.code} {msg}")

    def health(self, max_age: float = math.inf) -> dict:
        """The worker's health, asked once per client by default (``max_age`` seconds to ask again): engine choice and
        cache keys see one answer for the whole run. When it does not answer and a wake hook is set, wake its machine
        once (per client) and retry until ``wake_timeout``; still nothing is ``unavailable``, and that answer is kept
        too, so a run waits for a worker that is down at most once. A busy worker refuses jobs at run time instead."""
        if self._down is not None:
            raise self._down
        try:
            return self._health_woken(max_age)
        except EngineError as e:
            if e.kind == "unavailable":
                self._down = e
            raise

    def _health_woken(self, max_age: float) -> dict:
        try:
            return self._health_once(max_age)
        except EngineError as e:
            if e.kind != "unavailable" or self.wake is None or self._woken or "token" in e.fix:
                raise
        self._woken = True
        log(f"remote: worker {self.cfg.url} not answering; waking its machine")
        self.wake()
        deadline = time.monotonic() + self.cfg.wake_timeout
        while True:
            try:
                return self._health_once(max_age)
            except EngineError as e:
                if e.kind != "unavailable" or time.monotonic() >= deadline:
                    raise
            time.sleep(min(3.0, max(0.1, deadline - time.monotonic())))

    def _health_once(self, max_age: float) -> dict:
        now = time.monotonic()
        if self._health and now - self._health[0] < max_age:
            return self._health[1]
        with self._req("GET", "/v1/health", timeout=self.cfg.probe_timeout) as r:
            try:
                h = json.loads(r.read())
            except ValueError as e:
                raise EngineError("protocol", "remote worker health is not JSON") from e
        if not isinstance(h, dict) or h.get("rushes_worker") != PROTOCOL:
            raise EngineError(
                "protocol",
                f"remote worker speaks protocol {h.get('rushes_worker') if isinstance(h, dict) else h!r}, not {PROTOCOL}",
            )
        self._health = (now, h)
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

    def put_blob(self, sha: str, path: Path) -> None:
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

    def run(self, msg: dict, on_log: Callable[[str], None]) -> dict:
        with self._req("POST", "/v1/run", json.dumps(msg).encode(), timeout=self.cfg.run_idle_timeout) as r:
            for obj in self._broken_as_unavailable(_lines(r), "the run"):
                if "ok" not in obj:
                    if isinstance(obj.get("log"), str):
                        on_log(obj["log"])
                    continue
                if obj["ok"] is True:
                    return obj
                e = obj.get("error") if isinstance(obj.get("error"), dict) else {}
                kind = e.get("kind") if e.get("kind") in ENGINE_ERROR_KINDS else "protocol"
                raise EngineError(
                    kind, f"remote worker: {e.get('message') or 'failed without a message'}", fix=e.get("fix") or ""
                )
        raise EngineError("unavailable", "remote worker closed the connection before the result")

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
            raise EngineError("unavailable", f"remote worker connection broke during {what}: {type(e).__name__}: {e}") from e

    def delete_job(self, job: str) -> None:
        try:
            with self._req("DELETE", f"/v1/jobs/{job}", timeout=30) as r:
                r.read()
        except EngineError:
            pass  # the worker also deletes jobs nobody collected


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
            raise EngineError("protocol", f"remote worker sent a line that is not JSON: {line[:200]!r}") from e
        if not isinstance(obj, dict):
            raise EngineError("protocol", f"remote worker sent a line that is not an object: {line[:200]!r}")
        yield obj


# ------------------------------------------------------------------------------------------------- the engine
def all_remote_backends(engine: Engine, client: Client) -> tuple[str, ...]:
    """Every ``remote:<b>`` backend the worker offers for this engine (same id and version), GPU only, or ``()``."""
    try:
        h = client.health()
    except EngineError:
        return ()
    m = engine.manifest
    info = (h.get("engines") or {}).get(m.id) or {}
    if info.get("version") != m.version:
        return ()
    return tuple(PREFIX + b for b in info.get("backends") or () if b != "cpu" and b in ENGINE_BACKENDS)


def remote_backends(engine: Engine, client: Client) -> tuple[str, ...]:
    """``("remote:<b>",)`` for the worker's best GPU backend for this engine (same id and version), or ``()``."""
    return all_remote_backends(engine, client)[:1]


def machine_label(client: Client) -> str:
    """The worker's machine as its health reports it (``machine``, a short text such as the GPU's name); never a
    host name or address. ``"remote worker"`` when the worker does not say."""
    try:
        m = client.health().get("machine")
    except EngineError:
        return "remote worker"
    return m.strip()[:80] if isinstance(m, str) and m.strip() else "remote worker"


def device_memory_gb(client: Client, backend: str) -> float | None:
    """Total memory in GB of the worker's GPU for ``backend`` as its health reports it; None when the worker does not
    say (an older worker) or does not answer."""
    try:
        mem = (client.health().get("device_memory_gb") or {}).get(backend)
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


class RemoteEngine:
    """Wraps a local engine: ``remote:<b>`` backends run on the worker, every other backend runs the local engine."""

    def __init__(self, inner: Engine, client: Client):
        self.inner = inner
        self.client = client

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
        is the resolver's own unknown-memory choice. So ``model = "auto"`` is a concrete model before the cache key,
        the stage record and the request exist; the worker never resolves it on its own."""
        resolve = getattr(self.inner, "resolve_params", None)
        if resolve is None:
            return dict(params), ""
        if not backend.startswith(PREFIX):
            return resolve(params, backend)
        from .. import hardware  # noqa: PLC0415

        b = backend[len(PREFIX) :]
        with hardware.assume_device_memory(b, device_memory_gb(self.client, b)):
            out, why = resolve(params, b)
        return out, (f"{machine_label(self.client)}: {why}" if why else "")

    def run(self, req: Any, ctx: EngineCtx) -> Any:
        if not ctx.backend.startswith(PREFIX):
            return self.inner.run(req, ctx)
        m = self.manifest
        blobs: dict[str, Path] = {}
        wire = encode_value(req, blobs)
        for sha, path in blobs.items():
            if not self.client.has_blob(sha):
                ctx.log(f"uploading {path.name} ({path.stat().st_size / 1e6:.1f} MB) to the remote worker")
                self.client.put_blob(sha, path)
        msg = {
            "rushes_worker": PROTOCOL,
            "engine": m.id,
            "version": m.version,
            "backend": ctx.backend[len(PREFIX) :],
            "params": ctx.params,
            "req": wire,
        }
        r = self.client.run(msg, lambda s: ctx.log(f"remote: {s}"))
        job = str(r.get("job") or "")
        if not re.fullmatch(r"[0-9a-f]{8,64}", job):
            raise EngineError("protocol", "remote worker result without a valid job id")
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

            return decode_value(r.get("res"), fetch, self.trusted)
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
) -> tuple[Engine, tuple[str, ...]]:
    """``(engine, backends)`` with the configured worker's backend first, or unchanged when no worker applies.

    ``remote`` and ``families`` are the profile's ``hardware.remote`` / ``hardware.remote_families``: ``off`` keeps
    every engine local whatever the environment says; a non-empty family list restricts on top of
    ``RUSHES_REMOTE_FAMILIES`` (a family must be in both)."""
    if remote == "off":
        return engine, backends
    try:
        cfg = config_from_env(env)
    except ValueError:
        return engine, backends
    m = engine.manifest
    if cfg is None or m.isolation != "inproc" or (cfg.families is not None and m.family not in cfg.families):
        return engine, backends
    if families and m.family not in families:
        return engine, backends
    if not any(b != "cpu" for b in m.backends):
        return engine, backends  # a CPU-only engine gains nothing remotely
    from ..hardware import model_backend  # noqa: PLC0415

    acc = model_backend(accel or "auto")
    if acc == "cpu":
        return engine, backends
    rem = RemoteEngine(engine, shared_client(cfg))
    rb = remote_backends(engine, rem.client)
    if acc in ENGINE_BACKENDS:
        rb = tuple(b for b in rb if b == PREFIX + acc)
    if not rb:
        return engine, backends
    return rem, rb + backends
