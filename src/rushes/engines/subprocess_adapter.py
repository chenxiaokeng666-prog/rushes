"""The subprocess adapter: an engine in any language, out of process, speaking JSON lines on stdio (DESIGN 8.6).

One request line per process: Rushes writes ``{"rushes_engine": 1, "op": ...}``, closes stdin and reads lines until
the result (``{"ok": ...}``); ``{"progress": x}`` lines before it go to the log. Bulk data travels as files in the
per-job scratch folder (``req.out_dir``). The plugin gets a scrubbed environment: PATH, HOME, locale, GPU variables,
the variables Windows needs to start a program (``SYSTEMROOT``, ``TEMP``, ...), its own ``RUSHES_ENGINE_<NAME>_*``
settings and the names passed in ``env_allow``. A line that is not a JSON object, or an exit without a result, is a
``protocol`` error.

A port may prepare a request before it goes out (``Port(prepare=...)``): the matte port seeds an engine that declares
``first_frame_mask`` with a first-frame subject mask (`rushes.engines.matte.seed_request`).

When the engine's port declares a typed result (``Port(result=MatteRes)``), ``res`` is turned into it: every field
must be present (or have a default), and a ``Path`` field must name a file inside the job's scratch folder.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import typing
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .. import procs, util
from ..util import log
from .ports import ENGINE_ERROR_KINDS, PORTS, EngineCtx, EngineError, Manifest, port, validate_manifest_fields

PROTOCOL = 1
DEFAULT_IDLE_TIMEOUT_S = 600.0
POSIX = os.name == "posix"
ENV_KEEP = {"PATH", "HOME", "LANG", "LANGUAGE", "TZ", "TMPDIR", "LD_LIBRARY_PATH", "VK_ICD_FILENAMES"}
# What a program needs to start on Windows (no secrets): the system folders, temp, the user profile folders, PATHEXT,
# USERNAME (getpass.getuser() falls back to the POSIX-only pwd module without it; PyTorch calls it on import).
ENV_KEEP_WINDOWS = {
    "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "PROGRAMDATA",
    "PATHEXT", "COMSPEC", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "USERNAME",
}  # fmt: skip
ENV_PREFIXES = ("LC_", "CUDA_", "NVIDIA_", "HIP_", "ROCR_", "HSA_", "GPU_")


def scrubbed_env(extra: Sequence[str] = (), prefixes: Sequence[str] = ()) -> dict[str, str]:
    """The plugin's environment: ``ENV_KEEP`` (plus ``ENV_KEEP_WINDOWS`` on Windows), GPU and locale prefixes,
    ``extra`` names and names starting with ``prefixes``."""
    keep = ENV_KEEP | set(extra) | (ENV_KEEP_WINDOWS if os.name == "nt" else set())
    pre = ENV_PREFIXES + tuple(prefixes)
    return {k: v for k, v in os.environ.items() if k.upper() in keep or k in keep or k.startswith(pre)}


def settings_prefix(exe: str | Path) -> str:
    """``RUSHES_ENGINE_<NAME>_``: the environment variables an installed plugin may read (``rushes-engine-matanyone2``
    -> ``RUSHES_ENGINE_MATANYONE2_``), so its settings reach it through the scrubbed environment."""
    name = Path(exe).stem.removeprefix("rushes-engine-")
    return "RUSHES_ENGINE_" + "".join(c if c.isalnum() else "_" for c in name).upper() + "_"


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

    def __init__(
        self,
        cmd: Sequence[str | Path],
        *,
        env_allow: Sequence[str] = (),
        env_prefixes: Sequence[str] = (),
        timeout: float = 60.0,
    ):
        self.cmd = [str(c) for c in cmd]
        self.env_allow = tuple(env_allow)
        self.env_prefixes = tuple(env_prefixes)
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
                terms=str(raw.get("terms") or ""),
                first_frame_mask=bool(raw.get("first_frame_mask", False)),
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
        m = self.manifest  # loads idle_timeout_s
        _result_type(m.family)  # imports the core ports in a fresh process
        prepare = PORTS[m.family].prepare if m.family in PORTS else None
        if prepare is not None:
            req = prepare(req, ctx, m)
        idle = self.idle_timeout_s
        payload = {**_jsonable(req), "out_dir": str(ctx.scratch.resolve())}
        msg = {"op": "run", "req": payload, "backend": ctx.backend, "params": _jsonable(ctx.params)}
        r = self._call(msg, timeout=idle, on_progress=lambda p: ctx.log(f"progress {p}"), timeout_kind="failed")
        if "res" not in r:
            raise EngineError("protocol", f"{self.name}: result without res")
        return typed_result(self.manifest.family, r["res"], ctx.scratch, self.name)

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
                with _LIVE_LOCK:  # started and registered as one step: kill_live never misses a plugin
                    proc = subprocess.Popen(  # noqa: S603 - the command comes from an opted-in plugin
                        _launch(self.cmd),
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=err,
                        env=scrubbed_env(self.env_allow, self.env_prefixes),
                        encoding="utf-8",
                        errors="replace",
                        start_new_session=POSIX,
                        creationflags=procs.start_flags(),  # Windows: suspended until it is in its Job Object
                    )
                    try:
                        procs.put_in_job(proc)  # Windows: the plugin and what it starts go together
                    except OSError:
                        proc.wait()
                        raise
                    _LIVE.add(proc)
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
                procs.close_job(proc)  # Windows: release the job handle (anything left in it ends too)
                with _LIVE_LOCK:
                    _LIVE.discard(proc)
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


def _result_type(family: str) -> type | None:
    if family not in PORTS:  # a spawned process (rushes bench) may not have imported the core ports yet
        from . import builtin_ports  # noqa: PLC0415

        builtin_ports()
    p = PORTS.get(family)
    return p.result if p is not None else None


def typed_result(family: str, res: Any, scratch: Path, name: str = "plugin") -> Any:
    """``res`` as the family's typed result (``Port.result``), or unchanged when the family has none.

    Missing fields without a default, unknown fields and a ``Path`` outside ``scratch`` are ``protocol`` errors: a
    plugin can only hand back files it wrote in its own job folder."""
    rt = _result_type(family)
    if rt is None:
        return res
    if not isinstance(res, dict):
        raise EngineError("protocol", f"{name}: res must be an object for the {family} family")
    hints = typing.get_type_hints(rt)
    fields = {f.name: f for f in dataclasses.fields(rt)}
    extra = sorted(set(res) - set(fields))
    if extra:
        raise EngineError("protocol", f"{name}: unknown result field(s) {', '.join(extra)} for {rt.__name__}")
    root = Path(scratch).resolve()
    kw: dict[str, Any] = {}
    for k, f in fields.items():
        if k not in res:
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                raise EngineError("protocol", f"{name}: result lacks {k!r} ({rt.__name__})")
            continue
        v = res[k]
        if Path in (hints.get(k), *typing.get_args(hints.get(k))) and v is not None:
            p = Path(str(v))
            p = (root / p if not p.is_absolute() else p).resolve()
            if not p.is_relative_to(root) or not p.exists():
                raise EngineError("protocol", f"{name}: result {k} must be a file in the job folder, got {v!r}")
            v = p
        elif hints.get(k) is int and not (isinstance(v, int) and not isinstance(v, bool)):
            raise EngineError("protocol", f"{name}: result {k} must be an integer, got {v!r}")
        kw[k] = v
    return rt(**kw)


# Plugins run in their own session (so `_kill` can take their whole group), which puts them outside the caller's
# process group: a signal to that group, or the caller's death, does not reach them on its own. Two guards close it:
# on Linux each plugin is started through a launcher that arms PR_SET_PDEATHSIG(SIGKILL), so it dies when the thread that started it dies (even by
# SIGKILL), and `kill_live()` lets a caller's signal handler (rushes.agent.child) take down every live plugin group.
_LIVE: set[subprocess.Popen] = set()
_LIVE_LOCK = threading.Lock()


# The death signal is armed by a small exec launcher, not a preexec_fn: plugins start from stage threads (ADR 0020),
# and Python code between fork and exec can deadlock in a threaded process. The launcher (the same interpreter, -I -S:
# no site, no user paths) arms PR_SET_PDEATHSIG(SIGKILL), re-checks that its parent is still the one that started it,
# and execs the plugin, which keeps the signal (it is not set-uid).
_LAUNCHER = (
    "import ctypes,os,sys\n"
    "ctypes.CDLL(None,use_errno=True).prctl(1,9,0,0,0)\n"
    "os.getppid()==int(sys.argv[1]) or os._exit(137)\n"
    "os.execv(sys.argv[2],sys.argv[2:])\n"
)


def _launch(cmd: list[str]) -> list[str]:
    """``cmd`` behind the death-signal launcher on Linux (as is elsewhere). The program is resolved here, so a missing
    one is an OSError at start (``unavailable``), not a launcher exit."""
    exe = cmd[0] if os.sep in cmd[0] else (shutil.which(cmd[0]) or cmd[0])
    if not os.path.isfile(exe) or not os.access(exe, os.X_OK):
        raise FileNotFoundError(f"no such program: {cmd[0]}")
    if not sys.platform.startswith("linux"):
        return [exe, *cmd[1:]]
    return [sys.executable, "-I", "-S", "-c", _LAUNCHER, str(os.getpid()), exe, *cmd[1:]]


def kill_live() -> None:
    """SIGKILL every live plugin's process group (for a signal handler about to exit, or an interrupted run)."""
    with _LIVE_LOCK:
        live = list(_LIVE)
    for proc in live:
        _kill(proc)


def _kill(proc: subprocess.Popen) -> None:
    """Kill the plugin and anything it started. On POSIX the whole process group goes, even after the plugin itself
    exited (called before ``wait()``, so the group id cannot have been reused)."""
    job = getattr(proc, "_rushes_job", None)
    try:
        if POSIX:
            os.killpg(proc.pid, signal.SIGKILL)
        elif job is not None:  # Windows: the Job Object, grandchildren included
            procs.terminate_job(job)
        elif proc.poll() is None:
            proc.kill()
    except OSError:
        pass


def terms_marker(m: Manifest) -> Path:
    """Rushes' own record that it showed ``m``'s terms on this machine (a new text shows again)."""
    digest = hashlib.sha256(m.terms.encode()).hexdigest()[:12]
    return util.user_cache_dir() / "plugins" / f"{m.id.replace('/', '-')}.terms-shown-{digest}"


def announce(m: Manifest, via: str) -> None:
    """The licence banner of a loaded plugin, one log line every time; the first time a plugin with terms (a
    non-commercial licence, say) is loaded on this machine, Rushes also prints the terms on stderr itself, even when
    quiet: the plugin's own stderr is captured, so a notice there would never be seen. The marker is written even
    when stderr goes nowhere (a service, a redirected job): the terms are also in the log banner, in qa.json and in
    every bench result, so they are recorded wherever the output goes."""
    log(f"licence: {m.id} {m.version} ({m.licence}), opted in via {via}" + (f": {m.terms}" if m.terms else ""))
    if not m.terms:
        return
    marker = terms_marker(m)
    if marker.exists():
        return
    name = m.id.split("/")[-1]
    print(
        f"\nrushes: {m.id} {m.version} is licensed {m.licence}, not under Rushes' licence. Its terms:\n  {m.terms}\n"
        f"  Full text: rushes-engine-{name} --licence. Shown once on this machine ({marker}).\n",
        file=sys.stderr,
        flush=True,
    )
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(m.terms + "\n")
    except OSError:
        pass  # a read-only cache: the terms show again next time


def discover(allow: set[str], *, path: str | None = None, via: str | None = "plugins.allow") -> list[SubprocessEngine]:
    """Register opted-in plugins found on PATH as ``rushes-engine-<name>`` (``<name>`` = the id after the family).

    Only ids in ``plugins.allow`` are looked up, so no executable runs unless a profile opted in to it. Each plugin
    found is announced (`announce`: its licence banner, and its terms the first time on this machine) as opted in via
    ``via``; ``via=None`` loads it silently (a worker process of a command that already announced it).
    """
    found = []
    for eid in sorted(allow):
        family = eid.split("/")[0]
        if eid in port(family).engines():
            continue
        exe = shutil.which(f"rushes-engine-{eid.split('/')[-1]}", path=path)
        if not exe:
            continue
        eng = SubprocessEngine([exe], env_prefixes=(settings_prefix(exe),))
        try:
            if eng.manifest.id != eid:
                continue
            port(eng.manifest.family).register(eng)
        except EngineError:
            continue
        if via is not None:
            announce(eng.manifest, via)
        found.append(eng)
    return found
