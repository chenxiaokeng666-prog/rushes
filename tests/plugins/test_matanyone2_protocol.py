"""The MatAnyone 2 plugin (plugins/rushes-matanyone2) against the subprocess engine protocol, with the model mocked.

The plugin runs as a real program (`matanyone2_mocked.py`: the plugin's own code with deterministic fake models), so
these tests cover what Rushes sees: manifest, probes, typed range results, errors, the licence gate and the licence
in qa.json. The real model's numbers are in docs/explanation/matting-benchmark.md.
"""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rushes.contract import RushesError
from rushes.engines import EngineError, select
from rushes.engines.matte import MATTE, MatteReq, MatteRes, read_alpha
from rushes.engines.ports import EngineCtx
from rushes.engines.subprocess_adapter import SubprocessEngine, settings_prefix
from rushes.engines.testing import engine_contract
from rushes.pipeline import Ctx
from rushes.profiles import Profile
from tests.conftest import has_ffmpeg

pytestmark = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")

HERE = Path(__file__).resolve().parent
MOCKED = HERE / "matanyone2_mocked.py"
PLUGIN_SRC = HERE.parent.parent / "plugins" / "rushes-matanyone2" / "src"
SWITCHES = ("MA2_MOCK_CUDA", "MA2_MOCK_NO_RUNTIME", "MA2_MOCK_NO_PERSON", "MA2_MOCK_CHATTY")
PREFIX = "RUSHES_ENGINE_MATANYONE2_"


@pytest.fixture(autouse=True)
def _plugin_home(tmp_path, monkeypatch):
    monkeypatch.setenv(PREFIX + "HOME", str(tmp_path / "plugin-home"))
    for k in SWITCHES:
        monkeypatch.delenv(k, raising=False)
    yield
    MATTE._engines.pop("matte/matanyone2", None)  # discovery registers it on the shared port


def engine(*, real: bool = False) -> SubprocessEngine:
    if real:  # the plugin exactly as installed, without the fakes: this environment has no torch / MatAnyone 2
        cmd = [sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
               "from rushes_matanyone2.protocol import main; sys.exit(main([]))", str(PLUGIN_SRC)]  # fmt: skip
        return SubprocessEngine(cmd, env_prefixes=(PREFIX,))
    return SubprocessEngine([sys.executable, str(MOCKED)], env_allow=SWITCHES, env_prefixes=(PREFIX,))


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("clip") / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x54:rate=30:duration=1.2", "-pix_fmt", "yuv420p",
         "-c:v", "libx264", "-g", "10", str(p)],
        check=True,
    )  # fmt: skip
    return p


def _ectx(tmp_path: Path, backend: str = "cpu", **params) -> EngineCtx:
    scratch = tmp_path / f"scratch-{backend}"
    scratch.mkdir(exist_ok=True)
    p = {**engine().manifest.param_defaults(), **params}
    return EngineCtx(backend=backend, scratch=scratch, params=p, log=lambda s: None)


def test_engine_contract_passes_with_model_mocked(clip):
    engine_contract(engine(), MatteReq(rush=clip, f0=3, f1=9, fps=30.0))


def test_manifest_is_a_noncommercial_range_plugin():
    m = engine().manifest
    assert (m.id, m.family, m.isolation, m.unit) == ("matte/matanyone2", "matte", "subprocess", "range")
    assert m.backends == ("cuda", "cpu") and m.overlap_s > 0
    assert m.licence == "LicenseRef-S-Lab-License-1.0"
    assert "NON-COMMERCIAL" in m.terms and "S-Lab License 1.0" in m.terms
    assert m.param_defaults() == {"seed": "auto", "max_size": 1080, "warmup": 10, "erode_dilate": 10, "prompt": "person"}


def test_run_returns_typed_alpha_in_scratch(clip, tmp_path):
    ectx = _ectx(tmp_path)
    res = engine().run(MatteReq(rush=clip, f0=2, f1=12, fps=30.0), ectx)
    assert isinstance(res, MatteRes) and res.frames == 10
    assert res.alpha.is_relative_to(ectx.scratch.resolve()) and res.alpha.suffix == ".mkv"
    frames = list(read_alpha(res.alpha))
    assert len(frames) == 10 and frames[0].shape == (54, 96)
    assert frames[0][27, 48] > 0.7 and frames[0][2, 2] == 0  # the (fake SAM 3) subject in the middle, none at the corner


def test_model_output_on_stdout_never_breaks_the_protocol(clip, tmp_path, monkeypatch):
    """Model libraries print (PyTorch's hub download did, on the first real run): stdout carries protocol lines only."""
    monkeypatch.setenv("MA2_MOCK_CHATTY", "1")
    res = engine().run(MatteReq(rush=clip, f0=0, f1=3, fps=30.0), _ectx(tmp_path))
    assert isinstance(res, MatteRes) and res.frames == 3


def test_user_seed_mask_is_used(clip, tmp_path):
    from PIL import Image

    m = np.zeros((27, 48), np.uint8)  # half size: the plugin resizes a mask to the clip
    m[:, :12] = 255
    Image.fromarray(m).save(tmp_path / "seed.png")
    for seed in ("auto", "mask"):
        res = engine().run(MatteReq(rush=clip, f0=0, f1=3, fps=30.0, seed_mask=tmp_path / "seed.png"), _ectx(tmp_path, seed=seed))
        a = next(read_alpha(res.alpha))
        assert a[:, :20].min() > 0.7 and a[:, 30:].max() == 0, seed  # the left strip, not the fake SAM 3 ellipse


def test_seed_mask_param_without_mask_is_bad_input(clip, tmp_path):
    with pytest.raises(EngineError) as e:
        engine().run(MatteReq(rush=clip, f0=0, f1=3, fps=30.0), _ectx(tmp_path, seed="mask"))
    assert e.value.kind == "bad_input" and "seed_mask" in e.value.message


def test_no_person_found_is_bad_input(clip, tmp_path, monkeypatch):
    monkeypatch.setenv("MA2_MOCK_NO_PERSON", "1")
    with pytest.raises(EngineError) as e:
        engine().run(MatteReq(rush=clip, f0=0, f1=3, fps=30.0), _ectx(tmp_path))
    assert e.value.kind == "bad_input" and "person" in e.value.message


def test_bad_params_and_ranges_are_bad_input(clip, tmp_path):
    for req, params in (
        (MatteReq(rush=clip, f0=5, f1=5, fps=30.0), {}),
        (MatteReq(rush=clip, f0=0, f1=3, fps=30.0), {"max_size": -1}),
        (MatteReq(rush=clip, f0=0, f1=3, fps=30.0), {"nonsense": 1}),
        (MatteReq(rush=tmp_path / "missing.mp4", f0=0, f1=3, fps=30.0), {}),
    ):
        with pytest.raises(EngineError) as e:
            engine().run(req, _ectx(tmp_path, **params))
        assert e.value.kind == "bad_input", (req, params, e.value.message)


def test_gpu_runtime_error_is_unavailable_so_rushes_falls_back(clip, tmp_path, monkeypatch):
    monkeypatch.setenv("MA2_MOCK_CUDA", "fail")
    eng = engine()
    assert eng.probe("cuda") is True
    with pytest.raises(EngineError) as e:
        eng.run(MatteReq(rush=clip, f0=0, f1=3, fps=30.0), _ectx(tmp_path, "cuda"))
    assert e.value.kind == "unavailable" and "CUDA error" in e.value.message


def test_without_the_model_runtime_probes_fail_and_run_is_unavailable(clip, tmp_path):
    eng = engine(real=True)
    assert eng.manifest.id == "matte/matanyone2"
    assert eng.probe("cpu") is False and eng.probe("cuda") is False
    with pytest.raises(EngineError) as e:
        eng.run(MatteReq(rush=clip, f0=0, f1=3, fps=30.0), _ectx(tmp_path))
    assert e.value.kind == "unavailable" and "not installed" in e.value.message


def test_result_outside_scratch_is_a_protocol_error(tmp_path):
    from rushes.engines.subprocess_adapter import typed_result

    outside = tmp_path / "elsewhere.mkv"
    outside.write_bytes(b"x")
    (tmp_path / "s").mkdir()
    for res in ({"alpha": str(outside), "frames": 1}, {"alpha": "alpha.mkv"}, {"alpha": "a", "frames": 1, "x": 2}, [1]):
        with pytest.raises(EngineError) as e:
            typed_result("matte", res, tmp_path / "s")
        assert e.value.kind == "protocol", res


def test_decode_matches_rushes_grid(clip):
    """The plugin decodes ranges itself (it cannot import Rushes); it must land on the same frames Rushes renders."""
    from rushes.engines.matte import decode_range as rushes_decode

    sys.path.insert(0, str(PLUGIN_SRC))
    try:
        from rushes_matanyone2.video import decode_range as plugin_decode
        from rushes_matanyone2.video import fps_rational
    finally:
        sys.path.remove(str(PLUGIN_SRC))
    from rushes.media import fps_rational as rushes_fps_rational

    for f0, f1, fps in ((0, 5, 30.0), (31, 38, 30.0), (20, 30, 24.0), (34, 40, 29.97)):  # 34..40 runs into the tail clone
        a, b = list(plugin_decode(clip, f0, f1, fps)), list(rushes_decode(clip, f0, f1, fps))
        assert len(a) == len(b) > 0 and all(np.array_equal(x, y) for x, y in zip(a, b)), (f0, f1, fps)
    for r in (29.97, 23.976, 25.0, 26.89, 59.94):
        assert fps_rational(r) == rushes_fps_rational(r)


# ------------------------------------------------------------------------------------------------ in a Rushes run
@pytest.fixture
def on_path(tmp_path, monkeypatch) -> Path:
    """``rushes-engine-matanyone2`` on PATH, as installing the plugin's wheel puts it there."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "rushes-engine-matanyone2"
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{MOCKED}" "$@"\n')
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    return exe


def _ctx(tmp_path: Path, **values) -> Ctx:
    prof = Profile(name="t", path=tmp_path / "t.toml", values={"hardware.accel": "auto", "plugins.allow": [], **values})
    take = tmp_path / "take"
    take.mkdir(exist_ok=True)
    ctx = Ctx(take=take, outdir=take / "_rushes" / "t", profile=prof)
    ctx.stage = "matte"
    return ctx


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell wrapper")
def test_profile_without_plugins_allow_gets_licence_blocked(tmp_path, on_path):
    with pytest.raises(RushesError) as e:
        select("matte", _ctx(tmp_path, **{"matte.engine": "matte/matanyone2"}))
    assert e.value.kind == "licence_blocked" and 'plugins.allow = ["matte/matanyone2"]' in e.value.fix
    with pytest.raises(RushesError) as e:  # the short name too
        select("matte", _ctx(tmp_path, **{"matte.engine": "matanyone2"}))
    assert e.value.kind == "licence_blocked"
    assert "matte/matanyone2" not in MATTE.engines()  # never started: not discovered, not registered


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell wrapper")
def test_opted_in_run_records_licence_terms_for_qa(tmp_path, on_path, clip, monkeypatch):
    from rushes.engines import subprocess_adapter
    from rushes.stages.qa import engines_block

    logged: list[str] = []
    monkeypatch.setattr(subprocess_adapter, "log", lambda *a: logged.append(" ".join(map(str, a))))
    ctx = _ctx(tmp_path, **{"matte.engine": "matte/matanyone2", "plugins.allow": ["matte/matanyone2"]})
    bound = select("matte", ctx)
    assert bound.manifest.id == "matte/matanyone2" and bound.backends == ("cpu",)
    assert any("S-Lab License 1.0" in line for line in logged)  # logged on every load, from the manifest
    res = bound.run(MatteReq(rush=clip, f0=6, f1=15, fps=30.0), ctx)  # through the range cache: padded, then trimmed
    assert isinstance(res, MatteRes) and res.frames == 9 and len(list(read_alpha(res.alpha))) == 9
    state = {"stages": {"matte": {"status": "done", **ctx.state["stages"]["matte"]}}}
    plugins = engines_block(state, {}, {}, lambda t: None)["plugins"]
    assert [p["engine"] for p in plugins] == ["matte/matanyone2"]
    assert plugins[0]["licence"] == "LicenseRef-S-Lab-License-1.0"
    assert "NON-COMMERCIAL" in plugins[0]["terms"] and "flags: nc" in plugins[0]["terms"]
    json.dumps(plugins)


# ------------------------------------------------------------------------------------------------ the command line
def _cli(*args: str, home: Path) -> subprocess.CompletedProcess:
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); from rushes_matanyone2.protocol import main; sys.exit(main(sys.argv[2:]))"
    )
    env = {**os.environ, PREFIX + "HOME": str(home)}
    return subprocess.run([sys.executable, "-c", code, str(PLUGIN_SRC), *args], capture_output=True, text=True, env=env)


def test_licence_and_fetch_need_acceptance(tmp_path):
    r = _cli("--licence", home=tmp_path)
    assert r.returncode == 0 and "S-Lab License 1.0" in r.stdout and "non-commercial purpose" in r.stdout
    r = _cli("--fetch-weights", home=tmp_path)
    assert r.returncode == 3 and "--accept-licence" in r.stdout and not (tmp_path / "matanyone2.pth").exists()


def test_licence_notice_printed_on_first_run_only(tmp_path):
    def manifest_call() -> subprocess.CompletedProcess:
        code = "import sys; sys.path.insert(0, sys.argv[1]); from rushes_matanyone2.protocol import main; sys.exit(main([]))"
        env = {**os.environ, PREFIX + "HOME": str(tmp_path)}
        return subprocess.run(
            [sys.executable, "-c", code, str(PLUGIN_SRC)],
            input='{"rushes_engine": 1, "op": "manifest"}\n',
            capture_output=True,
            text=True,
            env=env,
        )

    first, second = manifest_call(), manifest_call()
    assert "NON-COMMERCIAL" in first.stderr and (tmp_path / "licence-notice-shown").exists()
    assert "NON-COMMERCIAL" not in second.stderr
    assert json.loads(second.stdout)["manifest"]["id"] == "matte/matanyone2"


def test_settings_prefix():
    assert settings_prefix("/usr/bin/rushes-engine-matanyone2") == PREFIX
    assert settings_prefix("C:/venv/Scripts/rushes-engine-my-model.exe") == "RUSHES_ENGINE_MY_MODEL_"


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell wrapper")
def test_bench_runs_the_plugin_with_a_seed_mask_and_records_its_licence(tmp_path, on_path, clip):
    """Naming the plugin on the bench command line is the opt-in; its rows and result carry its licence terms."""
    from PIL import Image

    from rushes.bench import bench

    m = np.zeros((54, 96), np.uint8)
    m[10:50, 30:70] = 255
    Image.fromarray(m).save(tmp_path / "seed.png")
    res = bench("matte", ["matte/matanyone2"], clip, tmp_path / "out", start=0.1, seconds=0.5, seed_mask=tmp_path / "seed.png")
    rows = {r["backend"]: r for r in res["rows"]}
    assert rows["cpu"]["status"] == "ok" and rows["cpu"]["frames"] == 15
    assert rows["cpu"]["licence"] == "LicenseRef-S-Lab-License-1.0" and "NON-COMMERCIAL" in rows["cpu"]["terms"]
    assert rows["gpu"]["status"] == "not_run"  # cuda listed, no GPU here: a row, never dropped
    assert res["plugins"][0]["engine"] == "matte/matanyone2"
    assert 0.2 < rows["cpu"]["area"] < 0.4  # the seed box (about 31 % of the frame), not the fake SAM 3 ellipse
    on_disk = json.loads((tmp_path / "out" / "bench-matte.json").read_text())
    assert "NON-COMMERCIAL" in on_disk["plugins"][0]["terms"]
