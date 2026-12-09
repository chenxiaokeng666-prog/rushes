"""The subprocess adapter: an engine in any language, out of process, speaking JSON lines on stdio (DESIGN 8.6).

One request line per process: Rushes writes ``{"rushes_engine": 1, "op": ...}``, closes stdin and reads lines until
the result (``{"ok": ...}``); ``{"progress": x}`` lines before it go to the log. Bulk data travels as files in the
per-job scratch folder (``req.out_dir``). The plugin gets a scrubbed environment: PATH, HOME, locale, GPU variables
and the names passed in ``env_allow``. A line that is not a JSON object, or an exit without a result, is a
``protocol`` error.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .ports import ENGINE_ERROR_KINDS, EngineCtx, EngineError, Manifest, port, validate_manifest_fields

PROTOCOL = 1
DEFAULT_IDLE_TIMEOUT_S = 600.0
POSIX = os.name == "posix"
ENV_KEEP = {"PATH", "HOME", "LANG", "LANGUAGE", "TZ", "TMPDIR", "LD_LIBRARY_PATH", "VK_ICD_FILENAMES"}
ENV_PREFIXES = ("LC_", "CUDA_", "NVIDIA_", "HIP_", "ROCR_", "HSA_", "GPU_")


def scrubbed_env(extra: Sequence[str] = ()) -> dict[str, str]:
    keep = ENV_KEEP | set(extra)
    return {k: v for k, v in os.environ.items() if k in keep or k.startswith(ENV_PREFIXES)}


def _jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        obj = dataclasses.asdict(obj)
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj.resolve())
    return obj


class SubprocessEngine:
    """An out-of-process engine. ``timeout`` bounds manifest and probe; a run may take any time but must print a
    progress or result line at least every ``idle_timeout_s`` seconds (manifest field, default 600)."""

    def __init__(self, cmd: Sequence[str | Path], *, env_allow: Sequence[str] = (), timeout: float = 60.0):
        self.cmd = [str(c) for c in cmd]
        self.env_allow = tuple(env_allow)
        self.timeout = timeout
        self.idle_timeout_s = DEFAULT_IDLE_TIMEOUT_S
        self._manifest: Manifest | None = None

    @property
    def name(self) -> str:
        return Path(self.cmd[-1]).name

    @property
    def manifest(self) -> Manifest:
        if self._manifest is None:
            r = self._call({"op": "manifest"}, timeout=self.timeout)
            m = r.get("manifest")
            if not isinstance(m, dict):
                raise EngineError("protocol", f"{self.name}: manifest reply without a manifest object")
            raw: dict[str, Any] = {"params_schema": {"type": "object", "properties": {}}, **m, "isolation": "subprocess"}
            try:
                validate_manifest_fields(raw)
                idle = raw.get("idle_timeout_s", DEFAULT_IDLE_TIMEOUT_S)
                if not isinstance(idle, (int, float)) or isinstance(idle, bool) or idle <= 0:
                    raise ValueError("idle_timeout_s must be a positive number")
            except ValueError as e:
                raise EngineError("protocol", f"{self.name}: bad manifest: {e}") from e
            self.idle_timeout_s = float(idle)
            self._manifest = Manifest(
                id=raw["id"],
                family=raw["family"],
                version=raw["version"],
                licence=raw["licence"],
                isolation="subprocess",
                backends=tuple(raw["backends"]),
                params_schema=raw["params_schema"],
                weights=tuple(raw.get("weights") or ()),
                unit="range" if raw.get("unit") == "range" else "whole",
                overlap_s=float(raw.get("overlap_s", 0.0)),
                mem_gb=float(raw.get("mem_gb", 1.0)),
            )
        return self._manifest

    def probe(self, backend: str) -> bool:
        try:
            if backend not in self.manifest.backends:
                return False
            return self._call({"op": "probe", "backend": backend}, timeout=self.timeout).get("available") is True
        except Exception:  # noqa: BLE001 - a probe never raises
            return False

    def run(self, req: Any, ctx: EngineCtx) -> Any:
        ctx.scratch.mkdir(parents=True, exist_ok=True)
        _ = self.manifest  # loads idle_timeout_s
        idle = self.idle_timeout_s
        payload = {**_jsonable(req), "out_dir": str(ctx.scratch.resolve())}
        msg = {"op": "run", "req": payload, "backend": ctx.backend, "params": _jsonable(ctx.params)}
        r = self._call(msg, timeout=idle, on_progress=lambda p: ctx.log(f"progress {p}"), timeout_kind="failed")
        if "res" not in r:
            raise EngineError("protocol", f"{self.name}: result without res")
        return r["res"]

    def _call(
        self,
        msg: dict,
        *,
        timeout: float,
        on_progress: Callable[[Any], None] | None = None,
        timeout_kind: str = "unavailable",
    ) -> dict:
        """One request in, lines out until the result. ``timeout`` is the longest silence allowed on stdout."""
        name = self.name
        with tempfile.TemporaryFile() as err:

            def tail() -> str:
                err.seek(0)
                t = err.read()[-500:].decode(errors="replace").strip()
                return f"; stderr: {t}" if t else ""

            try:
                proc = subprocess.Popen(  # noqa: S603 - the command comes from an opted-in plugin
                    self.cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=err,
                    env=scrubbed_env(self.env_allow),
                    encoding="utf-8",
                    errors="replace",
                    start_new_session=POSIX,
                )
            except OSError as e:
                raise EngineError("unavailable", f"{name}: cannot start: {e}") from e
            last = [time.monotonic()]
            timed_out = threading.Event()
            done = threading.Event()

            def watchdog() -> None:
                while not done.wait(min(1.0, timeout / 4)):
                    if time.monotonic() - last[0] > timeout:
                        timed_out.set()
                        _kill(proc)
                        return

            threading.Thread(target=watchdog, daemon=True).start()
            result: dict | None = None
            try:
                assert proc.stdin and proc.stdout
                try:
                    proc.stdin.write(json.dumps({"rushes_engine": PROTOCOL, **msg}) + "\n")
                    proc.stdin.close()
                except BrokenPipeError as e:
                    raise EngineError("protocol", f"{name}: closed stdin before reading the request{tail()}") from e
                for line in proc.stdout:
                    last[0] = time.monotonic()
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        obj = None
                    if not isinstance(obj, dict):
                        raise EngineError("protocol", f"{name}: not a JSON object on stdout: {line[:200]!r}{tail()}")
                    if "ok" not in obj:
                        if "progress" in obj and on_progress:
                            on_progress(obj["progress"])
                        continue
                    result = obj
                    break
            finally:
                done.set()
                _kill(proc)
                proc.wait()
            if timed_out.is_set() and result is None:
                raise EngineError(timeout_kind, f"{name}: no output for {timeout:g} s during {msg['op']}; killed{tail()}")
            if result is None:
                raise EngineError("protocol", f"{name}: exited ({proc.returncode}) without a result{tail()}")
            if result.get("ok") is True:
                return result
            e = result.get("error")
            e = e if isinstance(e, dict) else {"message": str(e) if e is not None else ""}
            kind = str(e.get("kind")) if e.get("kind") in ENGINE_ERROR_KINDS else "protocol"
            raise EngineError(kind, f"{name}: {e.get('message') or 'failed without a message'}{tail()}")


def _kill(proc: subprocess.Popen) -> None:
    """Kill the plugin and anything it started. On POSIX the whole process group goes, even after the plugin itself
    exited (called before ``wait()``, so the group id cannot have been reused)."""
    try:
        if POSIX:
            os.killpg(proc.pid, signal.SIGKILL)
        elif proc.poll() is None:
            proc.kill()
    except OSError:
        pass


def discover(allow: set[str], *, path: str | None = None) -> list[SubprocessEngine]:
    """Register opted-in plugins found on PATH as ``rushes-engine-<name>`` (``<name>`` = the id after the family).

    Only ids in ``plugins.allow`` are looked up, so no executable runs unless a profile opted in to it.
    """
    found = []
    for eid in sorted(allow):
        family = eid.split("/")[0]
        if eid in port(family).engines():
            continue
        exe = shutil.which(f"rushes-engine-{eid.split('/')[-1]}", path=path)
        if not exe:
            continue
        eng = SubprocessEngine([exe])
        try:
            if eng.manifest.id != eid:
                continue
            port(eng.manifest.family).register(eng)
        except EngineError:
            continue
        found.append(eng)
    return found
