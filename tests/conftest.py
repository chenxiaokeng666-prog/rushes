import contextlib
import io
import json
import os
import shutil
import socket
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "sample-take"
os.environ.setdefault("RUSHES_QUIET", "1")
# the suite decides the schedule itself (hardware.schedule, --serial): a RUSHES_SERIAL=1 in the shell would turn the
# DAG tests (and the session sample run) serial
os.environ.pop("RUSHES_SERIAL", None)
# CI runs deterministic only: no test probes a developer's local LLM server (tests that want one turn this on and
# start their own fake, tests/fake_llm.py)
os.environ["RUSHES_LLM_DETECT"] = "0"


@pytest.fixture
def sample_take(tmp_path: Path) -> Path:
    d = tmp_path / "take"
    d.mkdir()
    for f in ("take.mp4", "transcript.json"):
        shutil.copy(SAMPLE / f, d / f)
    return d


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


os.environ.setdefault("RUSHES_VALIDATE_ARTIFACTS", "1")  # CI validates every artifact write

_REAL_MODELS = None  # the developer's model store, kept for `slow` tests (they skip when a model is missing)
_REAL_HYPERFRAMES = None  # the developer's pinned HyperFrames install, kept for `node` tests (they skip without it)


@pytest.fixture(autouse=True)
def _isolated_user_cache(tmp_path, monkeypatch, request):
    """Every test gets its own user cache (range cache, encoder probe) and an empty model store, so no test reads or
    fills the developer's ~/.cache/rushes. `slow` tests keep the real model store: they exist to run real models."""
    global _REAL_MODELS, _REAL_HYPERFRAMES
    if _REAL_MODELS is None:
        from rushes.models import models_dir
        from rushes.tools import install_dir

        _REAL_MODELS = str(models_dir())
        _REAL_HYPERFRAMES = str(install_dir())
    # a developer's remote worker (RUSHES_REMOTE_URL, _TOKEN, _WAKE, ...) never reaches a test: tests that want one
    # start their own and set the variables themselves
    for k in [k for k in os.environ if k.startswith("RUSHES_REMOTE_")]:
        monkeypatch.delenv(k)
    from rushes.engines.remote import reset_clients

    reset_clients()  # shared per-URL clients keep their health answer for the process: never across tests
    from rushes.llm import reset_probes

    reset_probes()  # cached local-LLM endpoint answers never cross tests either
    monkeypatch.setenv("RUSHES_LLM_DETECT", "0")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    monkeypatch.setenv("RUSHES_CACHE", str(tmp_path / "user-cache"))
    real = request.node.get_closest_marker("slow") is not None
    monkeypatch.setenv("RUSHES_MODELS", _REAL_MODELS if real else str(tmp_path / "models"))
    if request.node.get_closest_marker("node") is not None:
        monkeypatch.setenv("RUSHES_HYPERFRAMES_DIR", str(_REAL_HYPERFRAMES))
    else:
        monkeypatch.setenv("RUSHES_HYPERFRAMES_DIR", str(tmp_path / "no-hyperframes"))
        monkeypatch.setenv("RUSHES_DATA", str(tmp_path / "user-data"))  # no private Node of the developer's


@pytest.fixture
def ctx_factory(tmp_path: Path):
    """A Ctx on a bare profile holding only the given flat keys (plus hardware.accel and plugins.allow)."""
    from rushes.pipeline import Ctx
    from rushes.profiles import Profile

    def make(**values):
        prof = Profile(name="t", path=tmp_path / "t.toml", values={"hardware.accel": "auto", "plugins.allow": [], **values})
        take = tmp_path / "take"
        take.mkdir(exist_ok=True)
        return Ctx(take=take, outdir=take / "_rushes" / "t", profile=prof)

    return make


# ------------------------------------------------------------------------------------------------ one sample-take run
# The CC0 sample take goes through every stage once per test session (once per xdist worker group: the first worker
# builds it under a file lock, the others reuse it). Tests get a private copy of the take and its run folder, so they
# may re-run, corrupt or re-gate it freely. The run happens with the network blocked (every socket connect is recorded)
# and an empty model store, so it also proves `rushes run` never downloads.
SAMPLE_ARGS = [
    "--profile",
    "talking-head",
    "--hardware",
    "cpu",
    "--set",
    "render.width=640",
    "--set",
    "render.height=360",
    # The shared empty-model fixture exercises the classic fast path; presenter-finish stages have their own model tests.
    "--set",
    "matte.enabled=false",
    "--set",
    "skin.enabled=false",
    "--set",
    "bokeh.enabled=false",
]


@dataclass
class SampleRun:
    take: Path  # the take folder (take.mp4, transcript.json)
    out: Path  # its run folder, every stage done
    rc: int  # exit code of the session's `rushes run --json`
    envelope: dict  # its JSON envelope
    network: list[str]  # socket calls attempted during that run (must stay empty)
    seconds: float = 0.0  # wall time of that run
    base: Path | None = None  # the copy's root: session.json and access.json (what each stage read and wrote)


def _blocked(calls: list[str]):
    def refuse(name):
        def f(*a, **k):
            calls.append(f"{name}{a[1:2] if name == 'connect' else a[:1]}")
            raise OSError("network blocked by the test session")

        return f

    return refuse


def _build_sample_run(base: Path) -> None:
    from rushes.cli import main

    from .access_recorder import recording

    take = base / "take"
    take.mkdir(parents=True)
    for f in ("take.mp4", "transcript.json"):
        shutil.copy(SAMPLE / f, take / f)
    calls: list[str] = []
    refuse = _blocked(calls)
    buf = io.StringIO()
    with pytest.MonkeyPatch.context() as mp, contextlib.redirect_stdout(buf):
        mp.setenv("RUSHES_MODELS", str(base / "models"))  # an empty model store: nothing may be fetched
        mp.setenv("RUSHES_CACHE", str(base / "usercache"))
        mp.setenv("RUSHES_VALIDATE_ARTIFACTS", "1")
        mp.setattr(socket.socket, "connect", refuse("connect"))
        mp.setattr(socket.socket, "connect_ex", refuse("connect_ex"))
        mp.setattr(socket, "create_connection", refuse("create_connection"))
        mp.setattr(socket, "getaddrinfo", refuse("getaddrinfo"))
        t0 = time.perf_counter()
        with recording(base / "out") as access:  # ADR 0020: the declarations are checked against this
            rc = main(["run", str(take), *SAMPLE_ARGS, "--out", str(base / "out"), "--json"])
        seconds = time.perf_counter() - t0
    info = {"rc": rc, "envelope": json.loads(buf.getvalue()), "network": calls, "seconds": seconds}
    (base / "access.json").write_text(json.dumps(access, indent=1))
    (base / "session.json").write_text(json.dumps(info))


def _chmod_tree(root: Path, writable: bool) -> None:
    """Make a tree read-only (the session base: no test may change it) or writable again (a test's private copy)."""
    for d, dirs, files in os.walk(root):
        for name in [*dirs, *files]:
            p = Path(d) / name
            if not p.is_symlink():
                p.chmod((p.stat().st_mode | 0o200) if writable else (p.stat().st_mode & ~0o222))
    root.chmod((root.stat().st_mode | 0o200) if writable else (root.stat().st_mode & ~0o222))


@pytest.fixture(scope="session")
def _sample_run_base(tmp_path_factory) -> Path:
    if not has_ffmpeg():
        pytest.skip("needs ffmpeg")
    root = tmp_path_factory.getbasetemp()
    if os.environ.get("PYTEST_XDIST_WORKER"):
        root = root.parent  # shared by every worker of this session
    base = root / "sample-run"
    with open(root / "sample-run.lock", "w") as lock:
        if os.name == "posix":
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        failed = root / "sample-run.failed"
        if not (base / "session.json").exists() and not failed.exists():
            shutil.rmtree(base, ignore_errors=True)
            try:
                _build_sample_run(base)
            except BaseException:  # the marker stops every other worker from building (and failing) it again
                failed.write_text(traceback.format_exc())
                raise
            _chmod_tree(base, writable=False)
        if failed.exists():
            pytest.fail(f"the session's sample-take run failed to build:\n{failed.read_text()}", pytrace=False)
    return base


@pytest.fixture
def sample_run(_sample_run_base, tmp_path, monkeypatch) -> SampleRun:
    """A private copy of the session's finished sample-take run (take folder + run folder, mtimes kept), with the same
    empty model store and user cache settings, so re-running a stage sees the engines the session run saw."""
    dst = tmp_path / "sample"
    shutil.copytree(_sample_run_base, dst, symlinks=True, ignore=shutil.ignore_patterns("usercache", "models", "*.lock"))
    _chmod_tree(dst, writable=True)
    monkeypatch.setenv("RUSHES_MODELS", str(dst / "models"))
    monkeypatch.setenv("RUSHES_CACHE", str(dst / "usercache"))
    info = json.loads((dst / "session.json").read_text())
    return SampleRun(dst / "take", dst / "out", info["rc"], info["envelope"], info["network"], info["seconds"], dst)
