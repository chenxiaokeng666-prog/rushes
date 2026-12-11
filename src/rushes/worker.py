"""A remote worker: serve this machine's engines (its GPU) to Rushes on other machines (docs/remote-workers.md).

    python -m rushes.worker serve --token-file TOKEN [--host 127.0.0.1] [--port 8792] [--root DIR]
                                  [--engines matte/birefnet,...] [--allow-ip 192.168.1.10] [--busy-cmd CMD]
                                  [--idle-exit 600] [--max-blob-gb 20] [--max-inflight 2]

The client side and the wire protocol are in `rushes.engines.remote`. The worker runs Rushes' own in-process engines
(the same code and version as the client, checked per request), with two bounded requests in flight, each in a folder under
``--root``; it never runs plugins. Inputs arrive as sha256-named blobs (kept up to ``--max-blob-gb``, oldest evicted
first), results are fetched by the client and the job folder deleted (or removed after an hour).

Safety: every request except ``/v1/ping`` needs the bearer token (compared in constant time); bind to a LAN address,
and allow only the client with ``--allow-ip`` and the host firewall. Request and result types are imported only from
``rushes.*``; result paths must lie inside the job folder; blob names are checked sha256 digests.

``--busy-cmd`` is how the machine's owner keeps the GPU: it runs before every job; a non-zero exit refuses the job as
``unavailable`` (its first output line is the reason), and the client falls back to its own backends. ``--idle-exit``
stops the worker after that many seconds without a request, so a supervisor can start it on demand.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import hmac
import json
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import __version__
from .engines.ports import PORTS, EngineCtx, EngineError
from .engines.remote import PROTOCOL, PROTOCOL_MINOR, SHA_RE, decode_value, encode_value, safe_relpath
from .events import relay

STREAM_HEARTBEAT_S = 5.0  # detects a disconnected streaming client promptly even when an engine is quiet
MIN_LEASE_S = 2.0
MAX_LEASE_S = 300.0
MAX_CHUNK = 256 << 20
MAX_RUN_BODY = 8 << 20  # a run request is JSON with blob references, never file data: a few KB in practice
JOB_RE = re.compile(r"^[0-9a-f]{32}$")


class JobControl:
    """A running job's renewable deadline and cooperative cancellation flag."""

    def __init__(self, jid: str, lease_s: float):
        self.jid, self.lease_s = jid, lease_s
        self.deadline = time.monotonic() + lease_s
        self.renewed = time.monotonic()  # the job's start or its last heartbeat, for the lease-expiry reason
        self.event = threading.Event()
        self.reason = ""
        self.lock = threading.Lock()

    def renew(self) -> None:
        with self.lock:
            if not self.event.is_set():
                self.renewed = time.monotonic()
                self.deadline = self.renewed + self.lease_s

    def cancel(self, reason: str) -> None:
        with self.lock:
            if not self.event.is_set():
                self.reason = reason
                self.event.set()

    def expired(self, now: float) -> bool:
        with self.lock:
            return not self.event.is_set() and now >= self.deadline

    def check(self) -> None:
        if self.event.is_set():
            raise EngineError("failed", f"remote job cancelled ({self.reason or 'client request'})")


def _log(msg: str) -> None:
    print(time.strftime("%Y-%m-%dT%H:%M:%S ") + msg, file=sys.stderr, flush=True)


def _gpu_memory() -> str:
    """``used/total MiB`` of the first NVIDIA GPU for the worker log, or ``""`` (no nvidia-smi, or it failed)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return ""
    try:
        out = subprocess.run(
            [exe, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.splitlines()[0]
        used, total = (int(float(v)) for v in out.split(","))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return ""
    return f"{used}/{total} MiB"


class DeviceSessions:
    """One model configuration resident per worker at a time. Jobs whose engine, backend and params match share it
    (a run's pipelined pieces keep overlapping); a job with a different configuration waits until the others finish,
    is told it is queued, and on its turn the previous sessions are released (their CUDA arenas freed) before its own
    are built. So two configurations never hold device memory at once. When a job ends by cancellation or an error
    and no other job shares its configuration, the sessions are released too (the GPU goes back to its owner)."""

    def __init__(self) -> None:
        self.cv = threading.Condition()
        self.key: tuple | None = None
        self.users = 0
        self.switching = False  # the previous configuration's sessions are being released: nobody enters meanwhile

    @contextlib.contextmanager
    def hold(self, key: tuple, control: "JobControl", log: Callable[[str], None]):  # noqa: ANN206
        with self.cv:
            if self.users and self.key != key:
                log("queued: the worker's GPU is busy with another model configuration")
                t0 = time.monotonic()
                while self.switching or (self.users and self.key != key):
                    self.cv.wait(1.0)
                    control.check()
                log(f"dequeued after {time.monotonic() - t0:.1f} s")
            while self.switching:  # same configuration as the one being switched to: wait for the release to end
                self.cv.wait(1.0)
                control.check()
            switch = self.key is not None and self.key != key
            self.switching = switch  # the new key is published, but no job enters until the old sessions are gone
            self.key = key
            self.users += 1
        failed = False
        try:
            if switch:
                try:
                    release_sessions()
                    _log(f"released model sessions for a new configuration; GPU {_gpu_memory() or 'unknown'}")
                finally:
                    with self.cv:
                        self.switching = False
                        self.cv.notify_all()
            yield
        except Exception:
            failed = True
            raise
        finally:
            with self.cv:
                self.users -= 1
                # A job that ended by cancellation (client request, lease expired, client gone) or an error gives the
                # device back when it was the last user: the owner's apps get the memory, and a retry builds fresh. A
                # normal finish keeps the sessions for the run's next piece.
                release = failed and self.users == 0 and self.key is not None
                if release:
                    self.key = None
                    why = (
                        f"cancelled ({getattr(control, 'reason', '') or 'client request'})"
                        if control.event.is_set()
                        else "failed"
                    )
                    release_sessions()
                    _log(f"released model sessions after a {why} job; GPU {_gpu_memory() or 'unknown'}")
                self.cv.notify_all()


def release_sessions() -> None:
    """Drop every cached ONNX session (matte, depth) and collect, so their device arenas are returned."""
    import gc  # noqa: PLC0415

    from .engines import depth, matte  # noqa: PLC0415

    matte.release_models()
    depth.release_models()
    gc.collect()


def busy_from_cmd(cmd: str) -> Callable[[], str]:
    """A busy check that runs ``cmd``: exit 0 = free (""), otherwise busy with the first output line as the reason."""
    argv: str | list[str] = cmd if os.name == "nt" else shlex.split(cmd)  # Windows parses its own command lines

    def check() -> str:
        try:
            p = subprocess.run(argv, capture_output=True, text=True, timeout=30)  # noqa: S603 - the operator's command
        except (OSError, subprocess.TimeoutExpired) as e:
            return f"busy check failed: {e}"
        if p.returncode == 0:
            return ""
        return (p.stdout.strip().splitlines() or [f"busy (exit {p.returncode})"])[0][:300]

    return check


class keep_awake:  # noqa: N801 - used as a context manager
    """Hold a Windows "system required" power request while a job runs, so the machine cannot sleep mid-job.

    ``SetThreadExecutionState`` is per thread: enter and exit in the thread that runs the job. Released on exit, so
    an idle worker never blocks sleep. A no-op elsewhere (Linux/macOS supervisors use their own inhibitors)."""

    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001

    def __enter__(self) -> None:
        self._set(self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED)

    def __exit__(self, *exc: object) -> None:
        self._set(self.ES_CONTINUOUS)

    @staticmethod
    def _set(flags: int) -> None:
        if os.name != "nt":
            return
        try:
            import ctypes  # noqa: PLC0415

            ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint32(flags))  # type: ignore[attr-defined]
        except Exception as e:  # noqa: BLE001
            _log(f"SetThreadExecutionState failed: {e}")


class Worker:
    """The worker's state; `make_server` puts it behind HTTP. ``engines``: ids to offer (None = every in-process engine
    of Rushes' core ports)."""

    def __init__(
        self,
        *,
        token: str,
        root: Path,
        engines: Sequence[str] | None = None,
        busy_check: Callable[[], str] | None = None,
        idle_exit_s: float = 0.0,
        max_blob_gb: float = 20.0,
        type_prefixes: tuple[str, ...] = ("rushes.",),
        allow_ips: Sequence[str] = (),
        job_ttl_s: float = 3600.0,
        keep_awake: Callable[[], Any] = keep_awake,
        device_memory: Callable[[str], float | None] | None = None,
        max_inflight: int = 2,
    ):
        if len(token) < 16:
            raise ValueError("the worker token must be at least 16 characters")
        self.token = token
        self.root = Path(root)
        self.blobs = self.root / "blobs"
        self.jobs = self.root / "jobs"
        for d in (self.blobs, self.jobs):
            d.mkdir(parents=True, exist_ok=True)
        for old in self.jobs.iterdir():  # jobs of an earlier run are never collected now
            shutil.rmtree(old, ignore_errors=True)
        for part in self.blobs.glob("*.part"):
            part.unlink(missing_ok=True)
        self.engine_ids = list(engines) if engines is not None else None
        self.busy_check = busy_check or (lambda: "")
        self.idle_exit_s = idle_exit_s
        self.max_blob_bytes = int(max_blob_gb * 1e9)
        self.type_prefixes = type_prefixes
        self.allow_ips = set(allow_ips)
        self.job_ttl_s = job_ttl_s
        self.keep_awake = keep_awake
        self.device_memory = device_memory  # backend -> total GB (None: unknown); default `hardware.gpu_vram_gb`
        self.gpu = threading.Lock()  # model calls are serialized; request decode/encode/network work overlaps them
        self.sessions = DeviceSessions()  # one model configuration resident at a time
        self.inflight = threading.BoundedSemaphore(max(2, int(max_inflight)))
        self.active: dict[str, JobControl] = {}
        self.active_lock = threading.Lock()
        self.pending_cancel: dict[str, float] = {}
        self._machine: str | None = None
        self.blob_lock = threading.Lock()
        self.last_request = time.monotonic()
        self.running = 0
        self.stats = {"runs": 0, "chunks": 0}
        self._probed: tuple[float, dict] | None = None
        threading.Thread(target=self._watch_leases, daemon=True, name="rushes-worker-leases").start()

    # ---- engines
    def engines(self) -> dict[str, Any]:
        if self.engine_ids is None:
            from .engines import builtin_ports  # noqa: PLC0415

            out = {}
            for p in builtin_ports():
                out.update({k: e for k, e in p.engines().items() if e.manifest.isolation == "inproc"})
            return out
        out = {}
        for eid in self.engine_ids:
            fam = eid.split("/")[0]
            if fam not in PORTS:
                try:
                    from .engines import builtin_ports  # noqa: PLC0415

                    builtin_ports()
                except Exception as e:  # noqa: BLE001
                    _log(f"loading engines: {type(e).__name__}: {e}")
            eng = PORTS[fam].engines().get(eid) if fam in PORTS else None
            if eng is not None and eng.manifest.isolation == "inproc":
                out[eid] = eng
        return out

    def health(self) -> dict:
        now = time.monotonic()
        if self._probed is None or now - self._probed[0] > 60:
            info = {}
            for eid, eng in self.engines().items():
                info[eid] = {"version": eng.manifest.version, "backends": [b for b in eng.manifest.backends if eng.probe(b)]}
            mem = self._device_memory(sorted({b for e in info.values() for b in e["backends"] if b != "cpu"}))
            from . import hardware  # noqa: PLC0415
            from .engines.ports import remote_engine_cache_material  # noqa: PLC0415

            for eid, eng in self.engines().items():
                materials = {}
                for backend in info[eid]["backends"]:
                    with hardware.assume_device_memory(backend, mem.get(backend)):
                        material = remote_engine_cache_material(eng, backend)
                    if material:
                        materials[backend] = material
                if materials:
                    info[eid]["cache_material"] = materials
            self._probed = (now, {"engines": info, "device_memory_gb": mem})
        # Model fetches happen outside the worker process. Refresh their cheap verified-stamp status on every health
        # request, even while the slower runtime/backend probes above stay cached for 60 seconds.
        from .engines.ports import manifest_models  # noqa: PLC0415
        from .models import model_path  # noqa: PLC0415

        for eid, eng in self.engines().items():
            declared = manifest_models(eng.manifest)
            if not declared:
                continue
            present = []
            for model in declared:
                try:
                    model_path(model)
                    present.append(model)
                except Exception:  # noqa: BLE001 - health reports absence; it never fails over the model store
                    pass
            self._probed[1]["engines"][eid]["models"] = present
        return {
            "rushes_worker": PROTOCOL,
            "rushes_worker_minor": PROTOCOL_MINOR,
            "version": __version__,
            "busy": self.busy_check() or False,
            "machine": self.machine(),
            "engines": self._probed[1]["engines"],
            "device_memory_gb": self._probed[1]["device_memory_gb"],
        }

    def _device_memory(self, backends: list[str]) -> dict[str, float | None]:
        """Total GPU memory per offered GPU backend (None: unknown), so a client resolves ``model = "auto"`` for this
        machine's GPU, not its own, before the request and its cache key exist."""
        if self.device_memory is None:
            from .hardware import gpu_vram_gb  # noqa: PLC0415

            self.device_memory = gpu_vram_gb
        out: dict[str, float | None] = {}
        for b in backends:
            try:
                gb = self.device_memory(b)
            except Exception:  # noqa: BLE001 - unknown memory is a valid answer
                gb = None
            out[b] = round(float(gb), 2) if isinstance(gb, (int, float)) and gb > 0 else None
        return out

    def machine(self) -> str:
        """The GPU's marketing name for ``rushes bench`` labels (never a host name); empty when it cannot be read."""
        if self._machine is None:
            name = ""
            try:
                p = subprocess.run(  # noqa: S603 - fixed command
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10
                )
                name = p.stdout.strip().splitlines()[0].strip() if p.returncode == 0 and p.stdout.strip() else ""
            except (OSError, subprocess.TimeoutExpired):
                pass
            self._machine = name
        return self._machine

    # ---- blobs
    def blob(self, sha: str) -> Path:
        return self.blobs / sha

    def put_chunk(self, sha: str, offset: int, data: bytes, final: bool) -> int:
        with self.blob_lock:
            done = self.blob(sha)
            if done.exists():
                return done.stat().st_size
            part = self.blobs / f"{sha}.part"
            have = part.stat().st_size if part.exists() else 0
            if offset != have:
                raise EngineError("bad_input", f"upload offset {offset} but {have} bytes received so far")
            self._room(sha, have + len(data), part)
            with open(part, "ab") as f:
                f.write(data)
            self.stats["chunks"] += 1
            if not final:
                return have + len(data)
            h = hashlib.sha256()
            with open(part, "rb") as f:
                while c := f.read(1 << 20):
                    h.update(c)
            if h.hexdigest() != sha:
                part.unlink(missing_ok=True)
                raise EngineError("bad_input", "uploaded file does not match its sha256")
            os.replace(part, done)
            self._evict(keep=sha)
            return done.stat().st_size

    def _room(self, sha: str, size: int, part: Path) -> None:
        """Make room for ``sha`` growing to ``size`` bytes: completed and partial uploads together stay within
        ``max_blob_gb`` (older completed blobs are evicted first); otherwise the upload is refused."""
        cap = self.max_blob_bytes
        if size > cap:
            part.unlink(missing_ok=True)
            raise EngineError("bad_input", f"file is larger than the worker's blob store (max_blob_gb = {cap / 1e9:g})")

        def used() -> int:
            return sum(p.stat().st_size for p in self.blobs.iterdir() if p != part and p.is_file())

        if used() + size <= cap:
            return
        have = part.stat().st_size if part.exists() else 0
        self._evict(keep=sha, budget=cap - (size - have))  # its counted total includes this part's ``have`` bytes
        if used() + size > cap:
            raise EngineError(
                "unavailable", f"worker blob store full: other uploads in progress use it (max_blob_gb = {cap / 1e9:g})"
            )

    def _evict(self, keep: str, budget: int | None = None) -> None:
        files = sorted((p for p in self.blobs.iterdir() if SHA_RE.match(p.name)), key=lambda p: p.stat().st_mtime)
        parts = sum(p.stat().st_size for p in self.blobs.iterdir() if p.name.endswith(".part") and p.is_file())
        total = sum(p.stat().st_size for p in files) + parts  # partial uploads count, and are not evicted here
        limit = self.max_blob_bytes if budget is None else budget
        for p in files:
            if total <= limit:
                break
            if p.name == keep:
                continue
            total -= p.stat().st_size
            p.unlink(missing_ok=True)

    # ---- jobs
    def _watch_leases(self) -> None:
        while True:
            time.sleep(0.1)
            now = time.monotonic()
            with self.active_lock:
                controls = list(self.active.values())
                self.pending_cancel = {jid: until for jid, until in self.pending_cancel.items() if until > now}
            for control in controls:
                if control.expired(now):
                    control.cancel(f"lease expired: no heartbeat for {now - control.renewed:.0f} s")

    def _start_job(self, msg: dict) -> JobControl:
        jid = str(msg.get("job") or "")
        if not JOB_RE.match(jid):
            raise EngineError("protocol", "bad client job id")
        raw_lease = msg.get("lease_s")
        if isinstance(raw_lease, bool) or not isinstance(raw_lease, (int, float)):
            raise EngineError("protocol", "bad job lease")
        lease = float(raw_lease)
        if not MIN_LEASE_S <= lease <= MAX_LEASE_S:
            raise EngineError("protocol", f"job lease must be {MIN_LEASE_S:g}..{MAX_LEASE_S:g} seconds")
        control = JobControl(jid, lease)
        with self.active_lock:
            if jid in self.active:
                raise EngineError("protocol", "job id is already running")
            self.active[jid] = control
            if self.pending_cancel.pop(jid, None) is not None:
                control.cancel("client request")
        return control

    def _finish_job(self, control: JobControl) -> None:
        with self.active_lock:
            if self.active.get(control.jid) is control:
                self.active.pop(control.jid, None)

    def heartbeat_job(self, jid: str) -> bool:
        with self.active_lock:
            control = self.active.get(jid)
        if control is None:
            return False
        control.renew()
        return True

    def cancel_job(self, jid: str, reason: str = "client request") -> bool:
        """Cancel a live job, or remember an early cancel that raced its run thread; False means result cleanup."""
        with self.active_lock:
            control = self.active.get(jid)
            if control is None and not (self.jobs / jid).exists():
                self.pending_cancel[jid] = time.monotonic() + MAX_LEASE_S
        if control is None:
            return False
        control.cancel(reason)
        return True

    def _sweep_jobs(self) -> None:
        cutoff = time.time() - self.job_ttl_s
        for d in self.jobs.iterdir():
            try:
                if d.stat().st_mtime < cutoff:
                    shutil.rmtree(d, ignore_errors=True)
            except OSError:
                pass

    def run(
        self,
        msg: dict,
        emit: Callable[[dict], None],
        started: Callable[[JobControl], None] | None = None,
    ) -> dict:
        """Run one job; returns the result line. ``emit`` sends log lines while it runs."""
        if msg.get("rushes_worker") != PROTOCOL:
            raise EngineError(
                "protocol",
                f"client speaks protocol {msg.get('rushes_worker')!r}; this worker needs protocol {PROTOCOL}: "
                "update Rushes on the client machine",
            )
        control = self._start_job(msg)
        job = self.jobs / control.jid
        try:
            if started is not None:
                started(control)
            eid, backend = str(msg.get("engine") or ""), str(msg.get("backend") or "")
            eng = self.engines().get(eid)
            if eng is None:
                raise EngineError("unavailable", f"this worker does not offer {eid or 'that engine'}")
            if msg.get("version") != eng.manifest.version:
                raise EngineError(
                    "unavailable",
                    f"worker {eid} version {eng.manifest.version}, client {msg.get('version')}: update the worker",
                )
            if not eng.probe(backend):
                raise EngineError("unavailable", f"{eid}: backend {backend!r} is not available on this worker")
            reason = self.busy_check()
            if reason:
                raise EngineError("unavailable", f"worker busy: {reason}")
            control.check()
            self._sweep_jobs()
            if job.exists():
                raise EngineError("protocol", "job folder already exists")
            inputs, out = job / "in", job / "out"
            inputs.mkdir(parents=True)
            out.mkdir()

            def path_for(kind: str, ref: dict) -> Path:
                sha = str(ref.get("$blob") or "")
                if kind != "$blob" or not SHA_RE.match(sha) or not self.blob(sha).is_file():
                    raise EngineError("bad_input", "request refers to a file that was not uploaded")
                name = safe_relpath(str(ref.get("name") or "input")).name
                dst = inputs / sha[:12] / name
                dst.parent.mkdir(exist_ok=True)
                if not dst.exists():
                    try:
                        os.link(self.blob(sha), dst)
                    except OSError:
                        shutil.copy2(self.blob(sha), dst)
                os.utime(self.blob(sha))  # recently used blobs are evicted last
                return dst

            req = decode_value(msg.get("req"), path_for, self.type_prefixes)
            raw_params = msg.get("params")
            params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
            self._check_params(eid, eng, params)
            from .compute import thread_count  # noqa: PLC0415
            from .engines.matte import MatteLowBatchReq, MatteLowBatchRes, MatteLowReq  # noqa: PLC0415

            split = isinstance(req, (MatteLowReq, MatteLowBatchReq))

            def job_log(line: object) -> None:
                text = str(line)[:500]
                _log(f"job {control.jid[:8]} {eid}: {text}")
                emit({"log": text})

            def job_warn(line: object) -> None:
                """A warning for the client's run events (protocol 3 minor addition: older clients skip the line)."""
                text = str(line)[:500]
                _log(f"job {control.jid[:8]} {eid}: WARNING: {text}")
                emit({"warning": text})

            def job_diagnostics(found: dict) -> None:
                """What actually ran (the inference batch widths): an optional line older clients skip."""
                emit({"diagnostics": found})

            ctx = EngineCtx(
                backend=backend,
                scratch=out,
                params=params,
                log=job_log,
                threads=thread_count(),
                infer_lock=self.gpu if split else None,
                cancelled=control.event.is_set,
                warn=job_warn,
                diagnostics=job_diagnostics,
            )
            session_key = (eid, backend, json.dumps(params, sort_keys=True, default=str))
            with self.inflight, self.keep_awake(), self.sessions.hold(session_key, control, job_log):
                control.check()
                gate = contextlib.nullcontext() if split else self.gpu
                _log(f"job {control.jid[:8]} {eid} on {backend} starts; GPU {_gpu_memory() or 'unknown'}")
                with gate:
                    reason = self.busy_check()  # again after this request has reached its bounded execution slot
                    if reason:
                        raise EngineError("unavailable", f"worker busy: {reason}")
                    self.stats["runs"] += 1
                    t0 = time.monotonic()
                    try:
                        with relay(emit):
                            if isinstance(req, MatteLowBatchReq) and not getattr(eng, "remote_batch", False):
                                results = []
                                for i, item in enumerate(req.requests):
                                    control.check()
                                    sub = out / f"batch-{i}"
                                    sub.mkdir()
                                    subctx = EngineCtx(
                                        backend,
                                        sub,
                                        params,
                                        ctx.log,
                                        threads=ctx.threads,
                                        infer_lock=self.gpu,
                                        cancelled=control.event.is_set,
                                        warn=job_warn,
                                        diagnostics=job_diagnostics,
                                    )
                                    results.append(eng.run(item, subctx))
                                res = MatteLowBatchRes(results)
                            else:
                                res = eng.run(req, ctx)
                    except EngineError:
                        raise
                    except MemoryError as e:
                        raise EngineError("oom", f"{eid} ran out of memory on the worker") from e
                    except Exception as e:  # noqa: BLE001 - reported to the client, which decides
                        raise EngineError("failed", f"{eid} on the worker's {backend}: {type(e).__name__}: {e}") from e
                    control.check()
                    job_log(f"{eid} on {backend}: {time.monotonic() - t0:.2f} s; GPU {_gpu_memory() or 'unknown'}")
            wire = encode_value(res, {}, files_root=out)
            shutil.rmtree(inputs, ignore_errors=True)
            return {"ok": True, "job": control.jid, "res": wire}
        except BaseException as e:
            shutil.rmtree(job, ignore_errors=True)
            if control.event.is_set() and isinstance(e, EngineError):  # the engine only saw a flag: say who and why
                raise EngineError("failed", f"worker ended the job: {control.reason or 'client request'}") from e
            raise
        finally:
            self._finish_job(control)

    @staticmethod
    def _check_params(eid: str, eng: Any, params: dict) -> None:
        """The engine's own params schema decides, as `select.check_params` does on the client: an unknown key or a bad
        value is ``bad_input`` before anything runs (an authenticated client is still not trusted with the engine)."""
        import jsonschema  # noqa: PLC0415

        schema = eng.manifest.params_schema or {"type": "object"}
        errs = sorted(jsonschema.Draft202012Validator(schema).iter_errors(params), key=str)
        if errs:
            e = errs[0]
            where = ".".join(str(x) for x in e.absolute_path)
            raise EngineError("bad_input", f"{eid}: params{'.' + where if where else ''}: {e.message}")

    def job_file(self, jid: str, rel: str) -> Path:
        if not JOB_RE.match(jid):
            raise EngineError("bad_input", "bad job id")
        p = (self.jobs / jid / "out").joinpath(*safe_relpath(rel).parts)
        if not p.is_file():
            raise EngineError("bad_input", "no such file")
        return p

    def delete_job(self, jid: str) -> None:
        if JOB_RE.match(jid):
            shutil.rmtree(self.jobs / jid, ignore_errors=True)

    # ---- lifecycle
    def serve(self, server: ThreadingHTTPServer) -> None:
        """Serve until stopped, or until ``idle_exit_s`` passes without a request (and no job is running)."""
        if self.idle_exit_s > 0:

            def idle() -> None:
                while True:
                    time.sleep(min(5.0, self.idle_exit_s / 3))
                    if self.running == 0 and time.monotonic() - self.last_request > self.idle_exit_s:
                        _log(f"idle for {self.idle_exit_s:g} s; exiting")
                        server.shutdown()
                        return

            threading.Thread(target=idle, daemon=True).start()
        try:
            server.serve_forever()
        finally:
            server.server_close()


def _stream_run(worker: Worker, msg: dict, write: Callable[[dict], None]) -> None:
    """Run one request and stream its objects; ``write`` raises ``OSError`` when the HTTP client disconnects."""
    lines: queue.Queue[dict | None] = queue.Queue()
    result: list[dict] = []
    controls: list[JobControl] = []
    from .utilization import CpuSampler, snapshot  # noqa: PLC0415

    sampler = CpuSampler()
    sampler_enabled = True

    def utilization_sample() -> dict | None:
        nonlocal sampler_enabled
        if not sampler_enabled:
            return None
        try:
            return snapshot(sampler)
        except Exception as e:  # noqa: BLE001 - optional diagnostics never fail a worker job
            sampler_enabled = False
            _log(f"utilization sampling disabled ({type(e).__name__}: {e})")
            return None

    def work() -> None:
        try:
            result.append(worker.run(msg, lines.put, controls.append))
        except EngineError as e:
            err = {"kind": e.kind, "message": e.message, "fix": e.fix}
            if controls and controls[0].event.is_set() and controls[0].reason.startswith("lease expired"):
                err["lease_expired"] = True  # optional field: the client may re-lease (older clients ignore it)
            result.append({"ok": False, "error": err})
        except Exception as e:  # noqa: BLE001
            result.append({"ok": False, "error": {"kind": "failed", "message": f"{type(e).__name__}: {e}"}})
        finally:
            lines.put(None)

    threading.Thread(target=work, daemon=True).start()
    try:
        while True:
            try:
                item = lines.get(timeout=STREAM_HEARTBEAT_S)
            except queue.Empty:
                sample = utilization_sample()
                item = {"utilization": sample or {}}
            worker.last_request = time.monotonic()
            if item is None:
                break
            write(item)
        if (sample := utilization_sample()) is not None:
            result[0]["utilization"] = sample
        write(result[0])
    except OSError:
        _log("client went away during a run")
        jid = controls[0].jid if controls else str(msg.get("job") or "")
        if JOB_RE.match(jid):
            worker.cancel_job(jid, "client disconnected")


def make_server(worker: Worker, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        server_version = "rushes-worker"

        def log_message(self, format: str, *args: Any) -> None:
            _log(f"{self.client_address[0]} {format % args}")

        def _json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _err(self, code: int, e: EngineError) -> None:
            self._json(code, {"ok": False, "error": {"kind": e.kind, "message": e.message, "fix": e.fix}})

        def _gate(self) -> bool:
            worker.last_request = time.monotonic()
            if worker.allow_ips and self.client_address[0] not in worker.allow_ips:
                self._json(403, {"ok": False, "error": {"kind": "unavailable", "message": "client not allowed"}})
                return False
            path = urllib.parse.urlsplit(self.path).path
            if path == "/v1/ping":
                return True
            got = self.headers.get("Authorization", "")
            if not hmac.compare_digest(got.encode(), f"Bearer {worker.token}".encode()):
                self._json(401, {"ok": False, "error": {"kind": "unavailable", "message": "bad or missing token"}})
                return False
            return True

        def _route(self) -> tuple[str, dict[str, list[str]]]:
            u = urllib.parse.urlsplit(self.path)
            return u.path, urllib.parse.parse_qs(u.query)

        def do_HEAD(self) -> None:  # noqa: N802
            if not self._gate():
                return
            path, _ = self._route()
            m = re.fullmatch(r"/v1/blobs/([0-9a-f]{64})", path)
            if m and worker.blob(m.group(1)).is_file():
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if not self._gate():
                return
            path, _ = self._route()
            if path == "/v1/ping":
                return self._json(200, {"ok": True})
            if path == "/v1/health":
                return self._json(200, worker.health())
            m = re.fullmatch(r"/v1/jobs/([0-9a-f]{32})/files/(.+)", path)
            if not m:
                return self._json(404, {"ok": False, "error": {"kind": "bad_input", "message": "not found"}})
            try:
                f = worker.job_file(m.group(1), urllib.parse.unquote(m.group(2)))
            except EngineError as e:
                return self._err(404, e)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(f.stat().st_size))
            self.end_headers()
            with open(f, "rb") as fh:
                shutil.copyfileobj(fh, self.wfile, 1 << 20)

        def do_PUT(self) -> None:  # noqa: N802
            if not self._gate():
                return
            path, q = self._route()
            m = re.fullmatch(r"/v1/blobs/([0-9a-f]{64})", path)
            n = int(self.headers.get("Content-Length") or 0)
            if not m or n > MAX_CHUNK:
                return self._json(400, {"ok": False, "error": {"kind": "bad_input", "message": "bad upload"}})
            data = self.rfile.read(n)
            try:
                size = worker.put_chunk(m.group(1), int((q.get("offset") or ["0"])[0]), data, bool(q.get("final")))
            except (EngineError, ValueError) as e:
                err = e if isinstance(e, EngineError) else EngineError("bad_input", str(e))
                return self._err(400, err)
            self._json(200, {"ok": True, "size": size})

        def do_DELETE(self) -> None:  # noqa: N802
            if not self._gate():
                return
            path, _ = self._route()
            m = re.fullmatch(r"/v1/jobs/([0-9a-f]{32})", path)
            if m:
                if not worker.cancel_job(m.group(1)):
                    worker.delete_job(m.group(1))
            self._json(200, {"ok": True})

        def do_POST(self) -> None:  # noqa: N802
            if not self._gate():
                return
            path, _ = self._route()
            heartbeat = re.fullmatch(r"/v1/jobs/([0-9a-f]{32})/heartbeat", path)
            if heartbeat:
                ok = worker.heartbeat_job(heartbeat.group(1))
                return self._json(200 if ok else 404, {"ok": ok})
            if path != "/v1/run":
                return self._json(404, {"ok": False, "error": {"kind": "bad_input", "message": "not found"}})
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0 or n > MAX_RUN_BODY:
                self.close_connection = True  # the body is never read
                return self._json(413, {"ok": False, "error": {"kind": "bad_input", "message": "run request too large"}})
            try:
                msg = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                msg = None
            if not isinstance(msg, dict):
                return self._json(400, {"ok": False, "error": {"kind": "protocol", "message": "body is not a JSON object"}})
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            worker.running += 1
            try:

                def write(item: dict) -> None:
                    self.wfile.write((json.dumps(item) + "\n").encode())
                    self.wfile.flush()

                _stream_run(worker, msg, write)
            finally:
                worker.running -= 1

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv


def preload_gpu_runtime() -> None:
    """Load CUDA/cuDNN from the NVIDIA pip wheels (``onnxruntime-gpu[cuda,cudnn]``) before any session exists.

    Without it onnxruntime lists the CUDA provider but cannot create it when the libraries are not on the system path
    (the usual case on Windows), and sessions quietly run on CPU."""
    import importlib.util  # noqa: PLC0415

    if importlib.util.find_spec("onnxruntime") is None:
        return
    import onnxruntime as ort  # noqa: PLC0415

    if "CUDAExecutionProvider" in ort.get_available_providers() and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as e:  # noqa: BLE001 - the provider check at run time reports the real problem
            _log(f"onnxruntime.preload_dlls failed: {type(e).__name__}: {e}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rushes.worker", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="serve engines over HTTP")
    s.add_argument("--host", default="127.0.0.1", help="address to bind (a LAN address; never a public one)")
    s.add_argument("--port", type=int, default=8792)
    s.add_argument("--token-file", required=True, help="file holding the shared token (at least 16 characters)")
    s.add_argument("--root", default=None, help="work folder (default: <user cache>/rushes/worker)")
    s.add_argument("--engines", default=None, help="comma list of engine ids to offer (default: all core engines)")
    s.add_argument("--allow-ip", action="append", default=[], help="only this client address (repeatable)")
    s.add_argument("--busy-cmd", default=None, help="command run before each job; non-zero exit = busy, refuse")
    s.add_argument("--idle-exit", type=float, default=0.0, help="exit after this many idle seconds (0 = never)")
    s.add_argument("--max-blob-gb", type=float, default=20.0, help="input files kept for reuse, oldest evicted first")
    s.add_argument("--max-inflight", type=int, default=2, help="bounded concurrent requests (minimum and default 2)")
    a = ap.parse_args(argv)
    from .range_cache import user_cache_dir  # noqa: PLC0415

    root = Path(a.root) if a.root else user_cache_dir() / "worker"
    worker = Worker(
        token=Path(a.token_file).read_text().strip(),
        root=root,
        engines=[e.strip() for e in a.engines.split(",") if e.strip()] if a.engines else None,
        busy_check=busy_from_cmd(a.busy_cmd) if a.busy_cmd else None,
        idle_exit_s=a.idle_exit,
        max_blob_gb=a.max_blob_gb,
        allow_ips=a.allow_ip,
        max_inflight=a.max_inflight,
    )
    preload_gpu_runtime()
    srv = make_server(worker, a.host, a.port)
    _log(f"rushes worker {__version__} on {a.host}:{a.port}, root {root}, engines {', '.join(worker.engines()) or 'none'}")
    worker.serve(srv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
