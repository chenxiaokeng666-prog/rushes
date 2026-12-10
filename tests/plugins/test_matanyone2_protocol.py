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
from rushes.engines.matte import MATTE, MatteReq, MatteRes, read_alpha, run_matte
from rushes.engines.ports import EngineCtx, FnEngine, Manifest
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


def _ectx(tmp_path: Path, backend: str = "cpu", take: Path | None = None, **params) -> EngineCtx:
    scratch = tmp_path / f"scratch-{backend}"
    scratch.mkdir(exist_ok=True)
    p = {**engine().manifest.param_defaults(), **params}
    return EngineCtx(backend=backend, scratch=scratch, params=p, log=lambda s: None, take=take)


def _strip_engine(eid: str, side: str = "left", fail: str | None = None) -> FnEngine:
    """A built-in-style matte engine whose alpha is one vertical third of the frame (or that fails with ``fail``)."""

    def run(req: MatteReq, ctx: EngineCtx) -> MatteRes:
        if fail:
            raise EngineError(fail, f"{eid}: not here")

        def infer(rgb: np.ndarray) -> np.ndarray:
            a = np.zeros(rgb.shape[:2], np.float32)
            w = rgb.shape[1]
            if side == "left":
                a[:, : w // 3] = 1.0
            else:
                a[:, 2 * w // 3 :] = 1.0
            return a

        return run_matte(req, ctx, infer, work_width=96)

    m = Manifest(id=eid, family="matte", version="1", licence="MIT", isolation="inproc", backends=("cpu",),
                 params_schema={"type": "object", "properties": {}}, unit="range", overlap_s=0.0, mem_gb=0.1)  # fmt: skip
    return FnEngine(m, run)


@pytest.fixture(autouse=True)
def seed_engines(monkeypatch, tmp_path):
    """The built-in engines that seed ``seed = "auto"`` (BiRefNet, MediaPipe) need model files the tests do not have:
    a weightless "left third" engine stands in for them."""
    from rushes.engines import matte as matte_mod

    monkeypatch.setenv("RUSHES_CACHE", str(tmp_path / "usercache"))  # Rushes' marker of the terms it showed
    eng = _strip_engine("matte/seed-left")
    MATTE.register(eng)
    monkeypatch.setattr(matte_mod, "SEED_ENGINES", ("matte/seed-left",))
    yield eng
    MATTE._engines.pop("matte/seed-left", None)


def test_engine_contract_passes_with_model_mocked(clip):
    engine_contract(engine(), MatteReq(rush=clip, f0=3, f1=9, fps=30.0))


def test_manifest_is_a_noncommercial_range_plugin():
    m = engine().manifest
    assert (m.id, m.family, m.isolation, m.unit) == ("matte/matanyone2", "matte", "subprocess", "range")
    assert m.backends == ("cuda", "cpu") and m.overlap_s > 0
    assert m.licence == "LicenseRef-S-Lab-License-1.0"
    assert "NON-COMMERCIAL" in m.terms and "S-Lab License 1.0" in m.terms
    assert m.param_defaults() == {
        "seed": "auto", "seed_mask": "", "max_size": 1080, "warmup": 10, "erode_dilate": 10, "prompt": "person"
    }  # fmt: skip
    assert m.first_frame_mask is True


def test_run_returns_typed_alpha_in_scratch(clip, tmp_path):
    ectx = _ectx(tmp_path)
    res = engine().run(MatteReq(rush=clip, f0=2, f1=12, fps=30.0), ectx)
    assert isinstance(res, MatteRes) and res.frames == 10
    assert res.alpha.is_relative_to(ectx.scratch.resolve()) and res.alpha.suffix == ".mkv"
    frames = list(read_alpha(res.alpha))
    assert len(frames) == 10 and frames[0].shape == (54, 96)
    assert frames[0][27, 10] > 0.7 and frames[0][27, 80] == 0  # seeded by the built-in engine (left third)


def test_model_output_on_stdout_never_breaks_the_protocol(clip, tmp_path, monkeypatch):
    """Model libraries print (PyTorch's hub download did, on the first real run): stdout carries protocol lines only."""
    monkeypatch.setenv("MA2_MOCK_CHATTY", "1")
    res = engine().run(MatteReq(rush=clip, f0=0, f1=3, fps=30.0), _ectx(tmp_path))
    assert isinstance(res, MatteRes) and res.frames == 3


def _mask_png(path: Path, cols: slice) -> Path:
    from PIL import Image

    m = np.zeros((27, 48), np.uint8)  # half size: the plugin resizes a mask to the clip
    m[:, cols] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(m).save(path)
    return path


def test_request_seed_mask_wins_for_auto_and_mask(clip, tmp_path):
    """A request that carries a seed mask (rushes bench --seed-mask) uses it as is."""
    seed = _mask_png(tmp_path / "seed.png", slice(18, 30))
    for mode in ("auto", "mask"):
        res = engine().run(MatteReq(rush=clip, f0=0, f1=3, fps=30.0, seed_mask=seed), _ectx(tmp_path, seed=mode))
        a = next(read_alpha(res.alpha))
        assert a[:, 40:56].min() > 0.7 and a[:, :30].max() == 0 and a[:, 66:].max() == 0, mode


def test_auto_seed_comes_from_the_best_builtin_engine(clip, tmp_path, monkeypatch):
    """seed = "auto" (the default): Rushes mattes the range's first frame with the first built-in engine that runs,
    thresholds it at 0.5 and hands the plugin that mask."""
    from rushes.engines import matte as matte_mod

    MATTE.register(_strip_engine("matte/seed-none", fail="unavailable"))
    MATTE.register(_strip_engine("matte/seed-right", side="right"))
    try:
        monkeypatch.setattr(matte_mod, "SEED_ENGINES", ("matte/seed-none", "matte/seed-right", "matte/seed-left"))
        res = engine().run(MatteReq(rush=clip, f0=4, f1=8, fps=30.0), _ectx(tmp_path))
        a = next(read_alpha(res.alpha))
        assert a[:, 80:].min() > 0.7 and a[:, :50].max() == 0  # the right third: the first engine that ran
        assert list((tmp_path / "scratch-cpu").rglob("seed*.png"))  # written in the job folder, where the plugin may read
    finally:
        MATTE._engines.pop("matte/seed-none", None)
        MATTE._engines.pop("matte/seed-right", None)


def test_auto_seed_without_any_builtin_engine_is_unavailable(clip, tmp_path, monkeypatch):
    from rushes.engines import matte as matte_mod

    monkeypatch.setattr(matte_mod, "SEED_ENGINES", ("matte/not-installed",))
    with pytest.raises(EngineError) as e:
        engine().run(MatteReq(rush=clip, f0=0, f1=3, fps=30.0), _ectx(tmp_path))
    assert e.value.kind == "unavailable" and "seed" in e.value.message and "seed_mask" in e.value.fix


def test_mask_seed_is_a_file_confined_to_the_take(clip, tmp_path):
    take = tmp_path / "take"
    _mask_png(take / "masks" / "first.png", slice(0, 12))
    ectx = _ectx(tmp_path, take=take, seed="mask", seed_mask="masks/first.png")
    a = next(read_alpha(engine().run(MatteReq(rush=clip, f0=0, f1=3, fps=30.0), ectx).alpha))
    assert a[:, :20].min() > 0.7 and a[:, 30:].max() == 0
    outside = _mask_png(tmp_path / "outside.png", slice(0, 12))
    (take / "link.png").symlink_to(outside)
    for bad in ("../outside.png", str(outside), "link.png", "masks/missing.png", "", "C:x.png", "C:\\x.png",
                "\\\\host\\share\\x.png", "masks\\..\\..\\outside.png", "/etc/passwd"):  # fmt: skip
        with pytest.raises(EngineError) as e:
            engine().run(MatteReq(rush=clip, f0=0, f1=3, fps=30.0), _ectx(tmp_path, take=take, seed="mask", seed_mask=bad))
        assert e.value.kind == "bad_input" and "seed_mask" in e.value.message, bad
    with pytest.raises(EngineError) as e:  # no take folder (a bench run without --seed-mask)
        engine().run(MatteReq(rush=clip, f0=0, f1=3, fps=30.0), _ectx(tmp_path, seed="mask", seed_mask="masks/first.png"))
    assert e.value.kind == "bad_input"


def test_sam3_seed_is_opt_in_and_left_to_the_plugin(clip, tmp_path, monkeypatch):
    from rushes.engines import matte as matte_mod

    monkeypatch.setattr(matte_mod, "SEED_ENGINES", ())  # Rushes computes no seed for sam3
    a = next(read_alpha(engine().run(MatteReq(rush=clip, f0=0, f1=3, fps=30.0), _ectx(tmp_path, seed="sam3")).alpha))
    assert a[27, 48] > 0.7 and a[2, 2] == 0  # the (fake) SAM 3 ellipse in the middle


def test_plugin_alone_refuses_auto_without_a_seed_from_rushes(clip, tmp_path):
    """The plugin never guesses: auto and mask need the mask Rushes provides; a request without one is bad input."""
    msg = {"rushes_engine": 1, "op": "run", "backend": "cpu", "params": {"seed": "auto"},
           "req": {"rush": str(clip), "f0": 0, "f1": 3, "fps": 30.0, "out_dir": str(tmp_path / "o")}}  # fmt: skip
    (tmp_path / "o").mkdir()
    r = subprocess.run([sys.executable, str(MOCKED)], input=json.dumps(msg) + "\n", capture_output=True, text=True,
                       env={**os.environ, PREFIX + "HOME": str(tmp_path)})  # fmt: skip
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["ok"] is False and out["error"]["kind"] == "bad_input" and "seed" in out["error"]["message"]


def test_no_person_found_is_bad_input(clip, tmp_path, monkeypatch):
    monkeypatch.setenv("MA2_MOCK_NO_PERSON", "1")
    with pytest.raises(EngineError) as e:
        engine().run(MatteReq(rush=clip, f0=0, f1=3, fps=30.0), _ectx(tmp_path, seed="sam3"))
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


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell wrapper")
def test_rushes_run_mattes_with_the_plugin_seeded_by_a_builtin_engine(tmp_path, on_path, monkeypatch, capfd):
    """End to end through ``rushes run``: the profile opts in, Rushes prints the terms, seeds every piece's range from
    the built-in engine (seed = "auto") and the plugin mattes it; matte.json and the stage record name the plugin."""
    import shutil

    from rushes import util
    from rushes.cli import main
    from tests.conftest import SAMPLE, SAMPLE_ARGS

    take = tmp_path / "take"
    take.mkdir()
    for f in ("take.mp4", "transcript.json"):
        shutil.copy(SAMPLE / f, take / f)
    monkeypatch.setenv("RUSHES_MODELS", str(tmp_path / "models"))  # no BiRefNet / MediaPipe model files here
    monkeypatch.setattr(util, "QUIET", False)
    sets = [
        "matte.enabled=true",
        "bokeh.enabled=true",
        "matte.engine='matte/matanyone2'",
        "plugins.allow=['matte/matanyone2']",
    ]
    args = ["run", str(take), *SAMPLE_ARGS, *[a for kv in sets for a in ("--set", kv)], "--to", "matte"]
    rc = main([*args, "--out", str(tmp_path / "out")])
    err = capfd.readouterr().err
    assert rc == 0, err[-3000:]
    assert "NON-COMMERCIAL" in err and "rushes-engine-matanyone2 --licence" in err  # Rushes printed the terms
    assert "seeded frame" in err and "matte/seed-left" in err
    doc = json.loads(next((tmp_path / "out").rglob("matte.json")).read_text())
    done = [r for r in doc["pieces"].values() if not r.get("skipped")]
    assert doc["engine"] == "matte/matanyone2" and done and all(r["engine"] == "matte/matanyone2" for r in done)
    state = json.loads(next((tmp_path / "out").rglob("state.json")).read_text())
    used = state["stages"]["matte"]["engines"]
    assert [e["engine"] for e in used] == ["matte/matanyone2"] and "NON-COMMERCIAL" in used[0]["terms"]


def _cached_run(ctx: Ctx, clip: Path) -> tuple[np.ndarray, dict]:
    bound = select("matte", ctx)
    res = bound.run(MatteReq(rush=clip, f0=6, f1=12, fps=30.0), ctx)
    return next(read_alpha(res.alpha)), dict(bound.record(ctx)["range_cache"])


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell wrapper")
def test_editing_the_seed_mask_file_runs_the_range_again(tmp_path, on_path, clip):
    """seed = mask: the range cache keys the mask file's content, not only its path."""
    vals = {"matte.engine": "matte/matanyone2", "plugins.allow": ["matte/matanyone2"], "matte.params.seed": "mask",
            "matte.params.seed_mask": "masks/first.png"}  # fmt: skip
    _mask_png(tmp_path / "take" / "masks" / "first.png", slice(0, 12))
    a1, c1 = _cached_run(_ctx(tmp_path, **vals), clip)
    a2, c2 = _cached_run(_ctx(tmp_path, **vals), clip)
    assert (c1, c2) == ({"hits": 0, "misses": 1}, {"hits": 1, "misses": 0})  # unchanged mask: a hit
    assert np.array_equal(a1, a2)
    _mask_png(tmp_path / "take" / "masks" / "first.png", slice(36, 48))  # edited in place, same path
    a3, c3 = _cached_run(_ctx(tmp_path, **vals), clip)
    assert c3 == {"hits": 0, "misses": 1} and a3[:, 80:].min() > 0.7 and a3[:, :50].max() == 0


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell wrapper")
def test_a_different_auto_seed_engine_changes_the_cache_key(tmp_path, on_path, clip, monkeypatch):
    from rushes.engines import matte as matte_mod

    vals = {"matte.engine": "matte/matanyone2", "plugins.allow": ["matte/matanyone2"]}
    a1, c1 = _cached_run(_ctx(tmp_path, **vals), clip)
    _, c2 = _cached_run(_ctx(tmp_path, **vals), clip)
    assert (c1["misses"], c2["hits"]) == (1, 1)
    MATTE.register(_strip_engine("matte/seed-right", side="right"))  # a better seed engine is installed
    try:
        monkeypatch.setattr(matte_mod, "SEED_ENGINES", ("matte/seed-right", "matte/seed-left"))
        a3, c3 = _cached_run(_ctx(tmp_path, **vals), clip)
    finally:
        MATTE._engines.pop("matte/seed-right", None)
    assert c3 == {"hits": 0, "misses": 1} and a3[:, 80:].min() > 0.7 and a1[:, 80:].max() == 0


def test_engines_without_a_seed_keep_their_cache_key(ctx_factory, monkeypatch, clip):
    """The port's key hook adds material only for engines that declare first_frame_mask."""
    from rushes.engines.matte import fake_engine
    from rushes.range_cache import RangeCache

    seen: list[dict] = []
    real = RangeCache.key

    def spy(self, rh, f0, f1, fp, material, **kw):  # noqa: ANN001, ANN202
        seen.append(material)
        return real(self, rh, f0, f1, fp, material, **kw)

    monkeypatch.setattr(RangeCache, "key", spy)
    MATTE.register(fake_engine(id="matte/fake-key"))
    try:
        ctx = ctx_factory(**{"matte.engine": "matte/fake-key", "stages.skip": []})
        ctx.stage = "matte"
        select("matte", ctx).run(MatteReq(rush=clip, f0=0, f1=3, fps=30.0), ctx)
    finally:
        MATTE._engines.pop("matte/fake-key", None)
    assert seen and all(set(m) == {"params", "req", "pad"} for m in seen)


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


def test_protocol_requests_never_print_or_mark_the_notice(tmp_path):
    """Rushes captures a plugin's stderr, so a notice there would be invisible: protocol requests stay quiet and leave
    the plugin's marker alone; Rushes prints the terms itself (test_rushes_prints_terms_on_first_load_only)."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); from rushes_matanyone2.protocol import main; sys.exit(main(sys.argv[2:]))"
    )
    env = {**os.environ, PREFIX + "HOME": str(tmp_path)}
    r = subprocess.run([sys.executable, "-c", code, str(PLUGIN_SRC)], input='{"rushes_engine": 1, "op": "manifest"}\n',
                       capture_output=True, text=True, env=env)  # fmt: skip
    assert json.loads(r.stdout)["manifest"]["id"] == "matte/matanyone2"
    assert "NON-COMMERCIAL" not in r.stderr and not (tmp_path / "licence-notice-shown").exists()
    first = subprocess.run([sys.executable, "-c", code, str(PLUGIN_SRC), "--check"], capture_output=True, text=True, env=env)
    second = subprocess.run([sys.executable, "-c", code, str(PLUGIN_SRC), "--check"], capture_output=True, text=True, env=env)
    assert "NON-COMMERCIAL" in first.stderr and "NON-COMMERCIAL" not in second.stderr  # a person at a terminal: once


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell wrapper")
def test_rushes_prints_terms_on_first_load_only(tmp_path, on_path, monkeypatch, capfd):
    """The first time Rushes loads an opted-in non-commercial plugin on a machine it prints the terms itself (even with
    RUSHES_QUIET), and keeps a marker in its user cache; later loads print the one-line banner only."""
    from rushes import util
    from rushes.engines.subprocess_adapter import discover

    monkeypatch.setenv("RUSHES_CACHE", str(tmp_path / "usercache"))
    monkeypatch.setattr(util, "QUIET", True)
    discover({"matte/matanyone2"})
    err = capfd.readouterr().err
    assert "NON-COMMERCIAL" in err and "matte/matanyone2" in err and "S-Lab" in err
    assert list((tmp_path / "usercache" / "plugins").glob("*matanyone2*"))
    MATTE._engines.pop("matte/matanyone2", None)
    discover({"matte/matanyone2"})
    assert "NON-COMMERCIAL" not in capfd.readouterr().err


def test_settings_prefix():
    assert settings_prefix("/usr/bin/rushes-engine-matanyone2") == PREFIX
    assert settings_prefix("C:/venv/Scripts/rushes-engine-my-model.exe") == "RUSHES_ENGINE_MY_MODEL_"


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell wrapper")
def test_bench_runs_the_plugin_with_a_seed_mask_and_records_its_licence(tmp_path, on_path, clip, capsys, monkeypatch):
    """Naming the plugin on the bench command line is the opt-in; its rows and result carry its licence terms."""
    from PIL import Image

    from rushes import util
    from rushes.bench import bench

    monkeypatch.setattr(util, "QUIET", False)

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
    assert "licence: matte/matanyone2" in capsys.readouterr().err  # the same one-line banner as core engines
    on_disk = json.loads((tmp_path / "out" / "bench-matte.json").read_text())
    assert "NON-COMMERCIAL" in on_disk["plugins"][0]["terms"]
