"""bench: per engine and backend speed, memory, stability and halo of a matte on a clip (DESIGN 13, ADR 0009)."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from rushes.engines.matte import MATTE, fake_engine
from rushes.engines.remote import PROTOCOL, Client, RemoteConfig
from rushes.picture.halo import halo_score

from .conftest import has_ffmpeg

ffmpeg_only = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
FIELDS = ("engine", "backend", "status", "frames", "fps", "peak_rss_gb", "stability", "halo", "wall_s")


@pytest.fixture
def clip(tmp_path):
    """A static scene (so every frame pair counts for stability): a bright disc on a dark background, lossless."""
    p = tmp_path / "clip.mp4"
    graph = "color=c=0x202020:s=160x90:r=30,drawbox=x=50:y=15:w=60:h=60:color=0xe0e0e0:t=fill"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", graph, "-t", "1", "-c:v", "libx264", "-qp", "0", p],
        check=True,
        capture_output=True,
    )
    return p


@pytest.fixture
def fakes():
    made = []

    def make(pattern, id, **manifest):  # noqa: A002
        eng = fake_engine(pattern, id=id)
        if manifest:
            from dataclasses import replace

            eng.manifest = replace(eng.manifest, **manifest)
        MATTE.register(eng)
        made.append(eng)
        return eng

    yield make
    for e in made:
        MATTE._engines.pop(e.manifest.id, None)


@ffmpeg_only
def test_bench_with_fake_engines_reports_all_fields(clip, fakes, tmp_path):
    from rushes.bench import bench

    fakes("disc", "matte/fake-steady")
    fakes("flicker", "matte/fake-flicker")
    gpu = fakes("disc", "matte/fake-gpu", backends=("cuda", "cpu"))
    gpu.prober(lambda b: b == "cpu")  # listed for CUDA, no provider on this machine
    out = tmp_path / "bench"
    res = bench("matte", ["matte/fake-steady", "matte/fake-flicker", "matte/fake-gpu"], clip, out)

    rows = {(r["engine"], r["backend"]): r for r in res["rows"]}
    for key in (("matte/fake-steady", "cpu"), ("matte/fake-flicker", "cpu"), ("matte/fake-gpu", "cpu")):
        r = rows[key]
        assert all(f in r for f in FIELDS), r
        assert r["status"] == "ok" and r["frames"] == 30
        assert r["fps"] > 0 and r["wall_s"] > 0 and r["peak_rss_gb"] > 0
        assert r["rtf"] == pytest.approx(r["wall_s"] / res["clip"]["seconds"], rel=1e-3)
        assert 0.0 <= r["halo"] <= 1.0
    assert rows[("matte/fake-steady", "cpu")]["stability"] == 0.0
    assert rows[("matte/fake-flicker", "cpu")]["stability"] > 0.0005  # the flicker pattern flips pixels
    g = rows[("matte/fake-gpu", "gpu")]  # a row that cannot run is reported "not run", never dropped
    assert g["status"] == "not_run" and "no GPU execution provider" in g["reason"] and g["fps"] is None
    # the placeholder does not know which GPU class it stands for: no iGPU or dGPU budget is pinned on it
    assert g["budget_rtf"] is None and g["budget_met"] is False
    assert json.loads((out / "bench-matte.json").read_text())["rows"] == res["rows"]


def test_halo_score_grows_with_background_in_the_edge_band():
    """Source: bright subject (0.8) on dark background (0.2). An exact matte scores near 0; one that stretches 4 px
    into the background (a halo) scores clearly higher; the score is normalised (0..1)."""
    h, w = 120, 160
    luma = np.full((h, w), 0.2, np.float32)
    luma[:, 60:100] = 0.8
    exact = np.zeros((h, w), np.float32)
    exact[:, 60:100] = 1.0
    wide = np.zeros((h, w), np.float32)
    wide[:, 56:104] = 1.0
    good, bad = halo_score(exact, luma), halo_score(wide, luma)
    assert good is not None and bad is not None
    assert good < 0.1 and bad > 3 * good and 0 <= bad <= 1
    assert halo_score(np.ones((h, w), np.float32), luma) is None  # no edge: no score


def test_utilization_threshold_logic():
    from rushes.bench import utilization_gate

    cpu = {"backend": "cpu", "utilization": {"allotted_cores": 10, "cpu_busy_cores_steady": {"mean": 8.1}}}
    assert utilization_gate(cpu)["passed"]
    cpu["utilization"]["cpu_busy_cores_steady"]["mean"] = 7.9
    assert not utilization_gate(cpu)["passed"]
    gpu = {"backend": "cuda", "utilization": {"gpu_busy_pct_steady": {"mean": 85.0}}}
    assert utilization_gate(gpu)["passed"]
    gpu["utilization"]["gpu_busy_pct_steady"]["mean"] = 84.9
    assert not utilization_gate(gpu)["passed"]
    assert utilization_gate(cpu, io_bound={"reason": "decode", "read_mbps": 450})["passed"]


@ffmpeg_only
def test_bench_never_forks_a_multi_threaded_parent(clip, fakes, tmp_path):
    """Each row runs in a spawned process (no os.fork from a parent with threads: Python warns, and it can deadlock);
    the child reports its own peak RSS (getrusage RUSAGE_SELF), not pages inherited from the parent."""
    import threading
    import warnings

    from rushes.bench import bench

    fakes("disc", "matte/fake-threads")
    stop = threading.Event()
    t = threading.Thread(target=stop.wait, daemon=True)
    t.start()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = bench("matte", ["matte/fake-threads"], clip, tmp_path / "bench")
    finally:
        stop.set()
    assert not [w for w in caught if "fork" in str(w.message)], [str(w.message) for w in caught]
    (row,) = res["rows"]
    assert row["status"] == "ok" and 0 < row["peak_rss_gb"] < 4


@ffmpeg_only
def test_bench_writes_partial_json_after_each_engine(clip, fakes, tmp_path, monkeypatch):
    """A stopped run keeps the finished rows: after engine one the JSON file already exists with that row."""
    import rushes.bench as b

    fakes("disc", "matte/fake-one")
    fakes("disc", "matte/fake-two")
    out = tmp_path / "bench"
    seen: list[list[str]] = []
    real = b.measure

    def spy(*a, **k):
        f = out / "bench-matte.json"
        seen.append([r["engine"] for r in json.loads(f.read_text())["rows"]] if f.exists() else [])
        return real(*a, **k)

    monkeypatch.setattr(b, "measure", spy)
    b.bench("matte", ["matte/fake-one", "matte/fake-two"], clip, out)
    assert seen == [[], ["matte/fake-one"]]


# ------------------------------------------------------------------------------------------------- remote rows
class FakeClient(Client):
    """A remote worker in memory: runs the wrapped fake engine on its own 'machine' folder; a `Client` whose network
    methods are replaced (the busy policy, the wait budget and the rest come from Client)."""

    def __init__(self, engine_id, backends=("cuda", "cpu"), version="1", machine="Test GPU 9000", up=True):
        super().__init__(RemoteConfig(url="http://fake-worker.invalid"))
        self.engine_id, self.up = engine_id, up
        self.h = {
            "rushes_worker": PROTOCOL,
            "busy": False,
            "machine": machine,
            "engines": {engine_id: {"version": version, "backends": list(backends)}},
        }
        self.jobs: dict[str, object] = {}
        self.engine = None

    def health(self, max_age=30.0, *, wait_s=0):
        from rushes.engines import EngineError

        if not self.up:
            raise EngineError("unavailable", "worker down")
        return self.h

    def has_blob(self, sha):
        return True

    def put_blob(self, sha, path):  # pragma: no cover - has_blob is always True
        raise AssertionError

    def run(self, msg, on_log, *, wait_s=0, cancelled=None):
        from rushes.engines import EngineCtx
        from rushes.engines.matte import MATTE
        from rushes.engines.remote import decode_value, encode_value

        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / "runs.log", "a") as f:  # bench runs each row in a child process: the parent only sees files
            f.write(msg["backend"] + "\n")
        eng = self.engine or MATTE._engines[msg["engine"]]  # pickled along: the child has no test registrations
        req = decode_value(msg["req"], lambda kind, ref: self.clip, ("rushes.",))
        job = msg.get("job") or "ab" * 8  # protocol 3: the client names the job and checks the reply
        root = self.root / job
        root.mkdir(parents=True, exist_ok=True)
        res = eng.run(req, EngineCtx(backend="cpu", scratch=root, params=msg["params"], log=on_log))
        self.jobs[job] = root
        return {"ok": True, "job": job, "res": encode_value(res, {}, files_root=root)}

    def get_file(self, job, rel, dst):
        import shutil

        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.jobs[job] / rel, dst)

    def delete_job(self, job):
        pass


@pytest.fixture
def worker(clip, tmp_path):
    def make(engine_id, **kw):
        from rushes.engines.matte import MATTE

        c = FakeClient(engine_id, **kw)
        c.clip, c.root, c.engine = clip, tmp_path / "worker", MATTE._engines.get(engine_id)
        c.runs_log = c.root / "runs.log"
        return c

    return make


@ffmpeg_only
def test_bench_adds_a_row_per_remote_backend_through_remote_engine(clip, fakes, worker, tmp_path, monkeypatch):
    from rushes.bench import bench, table

    monkeypatch.setenv("RUSHES_REMOTE_URL", "http://10.0.0.7:9999/secret-host")  # must never reach the output
    local = fakes("disc", "matte/fake-r", backends=("cuda", "rocm", "cpu"))
    local.prober(lambda b: b == "cpu")  # no GPU here: only the worker has one
    c = worker("matte/fake-r", backends=("cuda", "rocm", "cpu"))
    out = tmp_path / "bench"
    res = bench("matte", ["matte/fake-r"], clip, out, remote_client=c)
    rows = {r["backend"]: r for r in res["rows"]}
    assert set(rows) == {"remote:cuda", "remote:rocm", "cpu"}  # one per remote backend; no "gpu not run" row
    assert c.runs_log.read_text().split() == ["cuda", "rocm"]  # the request really went through RemoteEngine -> client
    r = rows["remote:cuda"]
    assert r["status"] == "ok" and r["frames"] == 30 and r["fps"] > 0 and r["peak_rss_gb"] > 0
    assert r["rtf"] == pytest.approx(r["wall_s"] / res["clip"]["seconds"], rel=1e-3)
    assert r["stability"] == 0.0 and 0.0 <= r["halo"] <= 1.0 and r["machine"] == "Test GPU 9000"
    assert "Test GPU 9000" in table(res)
    assert r["budget_rtf"] is None  # a fake engine has no DESIGN 13 budget; the real one is held to the dgpu figure
    blob = (out / "bench-matte.json").read_text() + table(res)
    assert "10.0.0.7" not in blob and "secret-host" not in blob


@ffmpeg_only
def test_backend_filter_selects_only_the_remote_row(clip, fakes, worker, tmp_path):
    from rushes.bench import bench

    fakes("disc", "matte/fake-r", backends=("cuda", "cpu"))
    c = worker("matte/fake-r")
    res = bench("matte", ["matte/fake-r"], clip, tmp_path / "b", backends=["remote:cuda"], remote_client=c)
    assert [(r["backend"], r["status"]) for r in res["rows"]] == [("remote:cuda", "ok")]


@ffmpeg_only
def test_no_remote_rows_when_off_unconfigured_or_unreachable(clip, fakes, worker, tmp_path, monkeypatch):
    from rushes.bench import bench

    monkeypatch.delenv("RUSHES_REMOTE_URL", raising=False)
    gpu = fakes("disc", "matte/fake-r", backends=("cuda", "cpu"))
    gpu.prober(lambda b: b == "cpu")
    c = worker("matte/fake-r")
    for kw in ({"remote": "off", "remote_client": c}, {}, {"remote_client": worker("matte/fake-r", up=False)}):
        res = bench("matte", ["matte/fake-r"], clip, tmp_path / "b", **kw)
        assert [r["backend"] for r in res["rows"]] == ["cpu", "gpu"]  # as before: cpu, plus the not-run gpu row
    assert not c.runs_log.exists()


@ffmpeg_only
def test_remote_version_mismatch_and_cpu_only_engines_get_no_remote_row(clip, fakes, worker, tmp_path):
    from rushes.bench import bench

    fakes("disc", "matte/fake-v", backends=("cuda", "cpu"))
    fakes("disc", "matte/fake-cpu")
    res = bench("matte", ["matte/fake-v"], clip, tmp_path / "b", remote_client=worker("matte/fake-v", version="2"))
    assert all(not r["backend"].startswith("remote:") for r in res["rows"])
    res = bench("matte", ["matte/fake-cpu"], clip, tmp_path / "c", remote_client=worker("matte/fake-cpu"))
    assert [r["backend"] for r in res["rows"]] == ["cpu"]


def test_machine_label_never_a_host_name():
    from rushes.engines.remote import machine_label

    class C(Client):
        def __init__(self, h):
            super().__init__(RemoteConfig(url="http://fake-worker.invalid"))
            self.h = h

        def health(self, max_age=0.0, *, wait_s=0):
            return self.h

    assert machine_label(C({"machine": " NVIDIA RTX "})) == "NVIDIA RTX"
    assert machine_label(C({})) == "remote worker"
    assert machine_label(C({"machine": 5})) == "remote worker"


def test_remote_cuda_row_is_held_to_the_discrete_gpu_budget():
    from rushes.bench import _budget

    row = {"engine": "matte/birefnet", "backend": "remote:cuda", "status": "ok", "rtf": 14.4}
    _budget(row)
    assert row["budget_rtf"] == 1.5 and row["budget_met"] is False
    row = {"engine": "matte/birefnet", "backend": "remote:cuda", "status": "ok", "rtf": 1.4}
    _budget(row)
    assert row["budget_met"] is True


@ffmpeg_only
def test_cmd_bench_writes_the_envelope_and_the_result_file(clip, fakes, tmp_path, capsys):
    """`rushes bench matte --json` end to end through the CLI: v1 envelope, one row per backend, the result file."""
    from rushes.cli import main

    fakes("disc", "matte/fake-cli")
    out = tmp_path / "bench-cli"
    rc = main(["bench", "matte", "--clip", str(clip), "--engines", "matte/fake-cli", "--out", str(out), "--no-remote", "--json"])
    env = json.loads(capsys.readouterr().out)
    assert rc == 0 and env["ok"] is True and env["command"] == "bench" and env["rushes_json"] == 1
    rows = env["data"]["rows"]
    assert [(r["engine"], r["backend"], r["status"]) for r in rows] == [("matte/fake-cli", "cpu", "ok")]
    assert json.loads((out / "bench-matte.json").read_text())["rows"] == rows


def test_cmd_bench_missing_clip_is_a_usage_error(tmp_path, capsys):
    from rushes.cli import main

    rc = main(["bench", "matte", "--clip", str(tmp_path / "nope.mp4"), "--out", str(tmp_path / "o"), "--json"])
    env = json.loads(capsys.readouterr().out)
    assert rc == 2 and env["ok"] is False and env["error"]["kind"] == "usage"


def test_gpu_placeholder_row_pins_no_budget():
    """The "gpu" placeholder (no GPU provider here) stands for no GPU class in particular, so neither the iGPU nor the
    dGPU budget is pinned on it; a named backend that did not run keeps its class's budget, not met."""
    from rushes.bench import _blank, _budget

    row = _blank("matte/birefnet", "gpu", "not_run", "no GPU", {})
    _budget(row)
    assert row["budget_rtf"] is None and row["budget_met"] is False
    row = _blank("matte/birefnet", "cuda", "not_run", "no GPU", {})
    _budget(row)
    assert row["budget_rtf"] == 1.5 and row["budget_met"] is False


def test_table_without_peak_rss():
    """Windows has no ru_maxrss: an ok row with peak_rss_gb None prints "-" instead of failing."""
    from rushes.bench import table

    row = {"engine": "matte/x", "backend": "cuda", "status": "ok", "params": {}, "fps": 2.0, "rtf": 1.0, "budget_rtf": None,
           "budget_met": False, "peak_rss_gb": None, "stability": 0.001, "halo": 0.2, "wall_s": 10.0}  # fmt: skip
    assert "| - |" in table({"rows": [row]})


def test_engine_found_by_id_in_a_fresh_process():
    """A spawned bench child (Windows: an engine that does not pickle) rebuilds a core engine by id with nothing
    imported yet."""
    import subprocess
    import sys

    code = "from rushes.bench import _engine; print(_engine('matte', 'matte/birefnet').manifest.id)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "matte/birefnet"
