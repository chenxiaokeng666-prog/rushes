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
import subprocess
import tempfile
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .ports import ENGINE_ERROR_KINDS, EngineCtx, EngineError, Manifest, port

PROTOCOL = 1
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
    def __init__(self, cmd: Sequence[str | Path], *, env_allow: Sequence[str] = (), timeout: float = 60.0):
        self.cmd = [str(c) for c in cmd]
        self.env_allow = tuple(env_allow)
        self.timeout = timeout  # for manifest and probe; run has no time limit (long jobs checkpoint)
        self._manifest: Manifest | None = None

    @property
    def manifest(self) -> Manifest:
        if self._manifest is None:
            r = self._call({"op": "manifest"}, timeout=self.timeout)
            try:
                m = dict(r["manifest"])
                self._manifest = Manifest(
                    id=str(m["id"]),
                    family=str(m["family"]),
                    version=str(m["version"]),
                    licence=str(m["licence"]),
                    isolation="subprocess",
                    backends=tuple(m["backends"]),
                    params_schema=dict(m.get("params_schema") or {"type": "object", "properties": {}}),
                    weights=tuple(m.get("weights") or ()),
                    unit=m.get("unit", "whole"),
                    overlap_s=float(m.get("overlap_s", 0.0)),
                    mem_gb=float(m.get("mem_gb", 1.0)),
                )
            except (KeyError, TypeError, ValueError) as e:
                raise EngineError("protocol", f"{self.cmd[-1]}: bad manifest: {e!r}") from e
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
        payload = {**_jsonable(req), "out_dir": str(ctx.scratch.resolve())}
        msg = {"op": "run", "req": payload, "backend": ctx.backend, "params": _jsonable(ctx.params)}
        r = self._call(msg, timeout=None, on_progress=lambda p: ctx.log(f"progress {p}"))
        if "res" not in r:
            raise EngineError("protocol", f"{self.cmd[-1]}: result without res")
        return r["res"]

    def _call(self, msg: dict, *, timeout: float | None, on_progress: Callable[[Any], None] | None = None) -> dict:
        name = Path(self.cmd[-1]).name
        with tempfile.TemporaryFile() as err:
            try:
                proc = subprocess.Popen(  # noqa: S603 - the command comes from an opted-in plugin
                    self.cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=err,
                    env=scrubbed_env(self.env_allow),
                    text=True,
                )
            except OSError as e:
                raise EngineError("unavailable", f"{name}: cannot start: {e}") from e
            timer = threading.Timer(timeout, proc.kill) if timeout else None
            if timer:
                timer.start()
            result: dict | None = None
            try:
                assert proc.stdin and proc.stdout
                proc.stdin.write(json.dumps({"rushes_engine": PROTOCOL, **msg}) + "\n")
                proc.stdin.close()
                for line in proc.stdout:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        obj = None
                    if not isinstance(obj, dict):
                        raise EngineError("protocol", f"{name}: not a JSON object on stdout: {line[:200]!r}")
                    if "ok" not in obj:
                        if "progress" in obj and on_progress:
                            on_progress(obj["progress"])
                        continue
                    result = obj
                    break
            except BrokenPipeError as e:
                raise EngineError("protocol", f"{name}: closed stdin before reading the request") from e
            finally:
                if timer:
                    timer.cancel()
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
            if result is None:
                err.seek(0)
                tail = err.read()[-500:].decode(errors="replace").strip()
                raise EngineError(
                    "protocol", f"{name}: exited ({proc.returncode}) without a result" + (f": {tail}" if tail else "")
                )
        if result.get("ok") is True:
            return result
        e = result.get("error") or {}
        kind = str(e.get("kind")) if e.get("kind") in ENGINE_ERROR_KINDS else "protocol"
        raise EngineError(kind, f"{name}: {e.get('message') or 'failed without a message'}")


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
