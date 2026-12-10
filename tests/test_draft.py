"""The draft tier (v0.3 R1): a fast proxy in work/draft/, never out/, sharing only tier-independent stages."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from PIL import Image

from rushes.artifacts import write_artifact
from rushes.cli import main
from rushes.draft import (
    HEIGHTS,
    SHARED_STAGES,
    SUBTREE_STAGES,
    DraftCtx,
    draft_dir,
    draft_profile,
    draft_size,
    placeholder_png,
    render_draft,
    run_draft,
)
from rushes.media import count_frames
from rushes.pipeline import STAGE_NAMES, Ctx, load_state, run
from rushes.profiles import load

from .conftest import has_ffmpeg

e2e = pytest.mark.e2e if has_ffmpeg() else pytest.mark.skip(reason="needs ffmpeg")


@given(
    w=st.integers(min_value=16, max_value=8192),
    h=st.integers(min_value=16, max_value=8192),
    height=st.sampled_from(HEIGHTS),
)
def test_draft_size_keeps_aspect_and_even(w, h, height):
    w, h = w // 2 * 2, h // 2 * 2  # render sizes are even
    dw, dh = draft_size(w, h, height)
    assert dw % 2 == 0 and dh % 2 == 0 and dw >= 2
    assert dh == min(height, h) and dw <= max(w, 2)  # never larger than the full tier
    exact = w * dh / h
    assert abs(dw - exact) <= 1.0 + 1e-9 or (dw == 2 and exact < 2)  # nearest even pixel; 2 px is the floor


def test_draft_profile_turns_heavy_stages_off():
    full = load(
        "talking-head",
        hardware="cpu",
        overrides=["matte.enabled=true", "skin.enabled=true", "bokeh.enabled=true", "captions.max_chars=20"],
    )
    d = draft_profile(full, 480)
    assert (d.get("matte.enabled"), d.get("skin.enabled"), d.get("bokeh.enabled")) == (False, False, False)
    assert (d.get("render.width"), d.get("render.height")) == (854, 480)
    changed = {k for k in full.values if full.values[k] != d.values.get(k)}
    assert changed == {"matte.enabled", "skin.enabled", "bokeh.enabled", "render.width", "render.height"}
    assert full.get("matte.enabled") is True and full.get("render.height") == 1080  # the full profile is untouched


def test_placeholder_png_has_text_and_size(tmp_path):
    dst = tmp_path / "card.png"
    placeholder_png(dst, 300, 100, "lower-third", ["A title", "a subtitle"])
    im = np.asarray(Image.open(dst).convert("RGBA"))
    assert im.shape == (100, 300, 4)
    assert im[..., 3].min() > 0  # a flat, opaque-ish box (no transparent room)
    inner = im[20:-20, 20:-20, :3].reshape(-1, 3)
    assert len(np.unique(inner, axis=0)) > 2  # text is drawn, not one flat colour


# ------------------------------------------------------------------------------------------------- end to end
@pytest.fixture
def fake_graphics():
    from rushes.engines.graphics import GRAPHICS, fake_engine

    eng = fake_engine()
    GRAPHICS.register(eng)
    yield eng
    GRAPHICS._engines.pop(eng.manifest.id, None)


SAMPLE_SET = ["render.width=640", "render.height=360"]  # the session sample run's overrides (conftest SAMPLE_ARGS)
LOWER_THIRD = 'graphics.lower_third={template="lower-third/clean", at="first_sentence", title="Draft title", subtitle="sub"}'


def _snap(root: Path) -> dict[str, tuple[int, int]]:
    return {f.relative_to(root).as_posix(): (f.stat().st_size, f.stat().st_mtime_ns) for f in root.rglob("*") if f.is_file()}


def _ctx(take: Path, out: Path, extra: list[str] | None = None) -> Ctx:
    return Ctx(take=take, outdir=out, profile=load("talking-head", hardware="cpu", overrides=[*SAMPLE_SET, *(extra or [])]))


_TIMED = """
import json, sys, time
from pathlib import Path
from rushes.draft import cpu_seconds, run_draft
from rushes.pipeline import Ctx, run
from rushes.profiles import load
take, out, overrides = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])
import importlib, pkgutil, rushes  # warm: module imports are paid once per process, not per run (as in a test worker)
for m in pkgutil.walk_packages(rushes.__path__, "rushes."):
    if m.name.endswith("__main__"):
        continue
    try:
        importlib.import_module(m.name)
    except Exception:
        pass
ctx = Ctx(take=take, outdir=out, profile=load("talking-head", hardware="cpu", overrides=overrides))
t0 = time.perf_counter()
rec = run_draft(ctx)
secs = time.perf_counter() - t0
from rushes.pipeline import load_state
shared_at = {k: v["at"] for k, v in load_state(ctx)["stages"].items()}
wrote_out = (out / "out").exists()
t0, c0 = time.perf_counter(), cpu_seconds()
ok = bool(run(ctx))
print(json.dumps({"rec": rec, "secs": secs, "ok": ok, "rest": time.perf_counter() - t0,
                  "rest_cpu": cpu_seconds() - c0, "shared": shared_at, "wrote_out": wrote_out}, default=str))
"""


@e2e
def test_single_pass_lead_pad_is_frame_exact_for_picture_audio_and_captions(tmp_path):
    fps, edit_frames, pad_frames = 30, 24, 7
    flash_frame, caption_frame = 14, 6
    take = tmp_path / "take"
    take.mkdir()
    source = take / "take.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=black:s=160x90:r={fps}",
            "-vf",
            f"geq=lum='if(eq(N,{flash_frame}),235,16+5*N)':cb=128:cr=128",
            "-frames:v",
            str(edit_frames),
            "-c:v",
            "ffv1",
            str(source),
        ],
        check=True,
        capture_output=True,
    )
    profile = load("talking-head", hardware="cpu", overrides=["render.width=160", "render.height=90"])
    dctx = DraftCtx(take=take, outdir=tmp_path / "draft", profile=profile)
    ing = {
        "main": str(source),
        "duration": edit_frames / fps,
        "width": 160,
        "height": 90,
        "fps": fps,
        "codec": "ffv1",
        "rotation": 0,
        "audio_streams": 0,
        "offsets": {},
        "warnings": [],
    }
    piece = {
        "rush": "main",
        "src0": 0.0,
        "src1": edit_frames / fps,
        "out0": 0.0,
        "out1": edit_frames / fps,
        "f0": 0,
        "f1": edit_frames,
        "sids": [0],
    }
    edl = {
        "engine": "test",
        "fps": fps,
        "out_fps": fps,
        "source": str(source),
        "pieces": [piece],
        "runtime": edit_frames / fps,
        "source_duration": edit_frames / fps,
        "cut_sentences": [],
        "kept_sentences": [0],
        "chapters": [],
        "reject": [],
        "warnings": [],
        "lead_pad_s": pad_frames / fps,
    }
    plan = {"layout": "single", "fit": "pad", "pre": [], "width": 160, "height": 90, "pip": None}
    write_artifact(dctx.w("ingest.json"), "ingest", ing)
    write_artifact(dctx.w("edl.json"), "edl", edl)
    write_artifact(dctx.w("picture.json"), "picture", plan)
    write_artifact(dctx.w("words_out.json"), "words_out", [[caption_frame / fps, 0.4, "CAPTION"]])
    dctx.w("captions.ass").write_text(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 160\nPlayResY: 90\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding\n"
        "Style: Default,DejaVu Sans,24,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,5,"
        "5,5,5,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        f"Dialogue: 0,0:00:00.{caption_frame * 100 // fps:02d},0:00:00.40,Default,,0,0,0,,CAPTION\n"
    )
    sr = 48_000
    samples = np.zeros(round(edit_frames / fps * sr), dtype="<i2")
    click_at = round(flash_frame / fps * sr)
    click = 0.8 * np.sin(2 * np.pi * 1000 * np.arange(480) / sr)
    samples[click_at : click_at + len(click)] = np.round(click * np.iinfo(np.int16).max).astype("<i2")
    with wave.open(str(dctx.w("mix.wav")), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(samples.tobytes())

    rec = render_draft(dctx)
    draft = Path(rec["file"])

    def gray_frames(path: Path) -> np.ndarray:
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
            check=True,
            capture_output=True,
        ).stdout
        return np.frombuffer(raw, np.uint8).reshape(-1, 90, 160)

    source_frames, draft_frames = gray_frames(source), gray_frames(draft)
    assert rec["path"] == "fast" and len(draft_frames) == count_frames(draft) == pad_frames + edit_frames
    assert np.abs(draft_frames[pad_frames].astype(int) - source_frames[0]).mean() < 4
    assert np.abs(draft_frames[pad_frames + 1].astype(int) - source_frames[1]).mean() < 4
    assert np.abs(draft_frames[-1].astype(int) - source_frames[-1]).mean() < 4
    flash_out = int(np.argmax(draft_frames.mean(axis=(1, 2)) > 220))
    assert flash_out == pad_frames + flash_frame

    raw_audio = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(draft), "-map", "0:a:0", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        check=True,
        capture_output=True,
    ).stdout
    audio = np.frombuffer(raw_audio, "<f4")
    audio_onset = int(np.flatnonzero(np.abs(audio) > 0.1)[0] * fps / sr)
    assert abs(audio_onset - flash_out) <= 1
    captioned = draft_frames.std(axis=(1, 2)) > 8
    assert int(np.flatnonzero(captioned)[0]) == pad_frames + caption_frame


@e2e
def test_cold_draft_is_fast_never_writes_out_and_full_run_reuses_it(sample_take, sample_run, tmp_path):
    """The draft and then the full run, in a process of their own: CPU seconds (`cpu_seconds`, process-wide) count
    only their own threads and ffmpeg children there. Inside a pytest-xdist worker they also counted whatever other
    tests left running in that process (the gate once measured a 9.8 CPU s draft as 68 s)."""
    import sys

    ctx = _ctx(sample_take, tmp_path / "run")
    p = subprocess.run(  # noqa: S603 - this interpreter
        [sys.executable, "-c", _TIMED, str(sample_take), str(ctx.outdir), json.dumps(SAMPLE_SET)],
        capture_output=True, text=True, timeout=1200,
    )  # fmt: skip
    assert p.returncode == 0, p.stderr[-2000:]
    got = json.loads(p.stdout.strip().splitlines()[-1])
    rec, secs, shared = got["rec"], got["secs"], got["shared"]
    assert not got["wrote_out"], "the draft wrote out/"
    edl = json.loads((ctx.outdir / "work" / "edl.json").read_text())
    video = Path(rec["video"]["file"])
    assert video == ctx.outdir / "work" / "draft" / "draft.mp4"
    assert count_frames(video) == sum(p["f1"] - p["f0"] for p in edl["pieces"]) + round(
        float(edl.get("lead_pad_s") or 0) * float(edl["out_fps"])
    )  # frame-exact proxy
    assert rec["video"]["height"] <= 480 and rec["video"]["captions_burned"]
    assert rec["video"]["path"] == "fast"  # the short held lead-in stays in the single-pass draft renderer
    assert json.loads((ctx.outdir / "work" / "draft" / "draft.json").read_text())["tier"] == "draft"
    assert set(shared) == set(SHARED_STAGES)  # nothing tier-dependent ran in the run folder (before the full run)
    assert got["ok"]  # the full tier after the draft: every stage, qa included
    # acceptance: the cold draft takes <= 25 % of the cold full CPU run of the take. A cold full run = the shared stages
    # (measured inside the draft) + everything the full run did after it. Compared in CPU seconds (that process and its
    # ffmpeg children), so parallel tests and other load on the machine do not skew the ratio; wall time is reported.
    d_cpu, full_cpu = rec["cpu_seconds"]["total"], rec["cpu_seconds"]["shared"] + got["rest_cpu"]
    why = f"draft {d_cpu:.1f} CPU s / {secs:.1f} s wall vs full {full_cpu:.1f} CPU s / {rec['seconds']['shared'] + got['rest']:.1f} s wall"
    assert d_cpu <= 0.25 * full_cpu, (why, rec["cpu_seconds"])
    assert json.loads((ctx.outdir / "out" / "qa.json").read_text())["pass"]
    st = load_state(ctx)["stages"]
    for k in SHARED_STAGES:
        assert st[k]["at"] == shared[k], f"{k} should be served from the draft-time cache"
    plain = json.loads((sample_run.out / "state.json").read_text())["stages"]
    for k in STAGE_NAMES:
        assert st[k]["key"] == plain[k]["key"], f"{k}: the full run after a draft differs from a plain full run"
    assert count_frames(ctx.outdir / "out" / "master.mp4") == sum(p["f1"] - p["f0"] for p in edl["pieces"]) + round(
        float(edl.get("lead_pad_s") or 0) * float(edl["out_fps"])
    )
    tl = sorted(p.name for p in (ctx.outdir / "out").glob("timeline.*"))
    assert tl and tl == sorted(p.name for p in (sample_run.out / "out").glob("timeline.*"))  # held back, then published
    assert not (ctx.outdir / "work" / "draft" / "held").exists()


@e2e
def test_draft_after_full_run_leaves_out_and_full_records_alone(sample_run):
    ctx = _ctx(sample_run.take, sample_run.out)
    out_before = _snap(sample_run.out / "out")
    stages_before = load_state(ctx)["stages"]
    run_draft(ctx)
    assert _snap(sample_run.out / "out") == out_before
    assert load_state(ctx)["stages"] == stages_before  # every shared stage was cached; nothing else was touched
    dctx = DraftCtx(take=ctx.take, outdir=draft_dir(ctx), profile=draft_profile(ctx.profile, 480))
    sub = {k: v["at"] for k, v in load_state(dctx)["stages"].items()}
    assert set(sub) == set(SUBTREE_STAGES)
    run_draft(ctx)  # a second draft: the subtree stages are cached too
    assert {k: v["at"] for k, v in load_state(dctx)["stages"].items()} == sub
    assert run(ctx)  # and the full tier is still fully cached after two drafts
    assert {k: v["at"] for k, v in load_state(ctx)["stages"].items()} == {k: v["at"] for k, v in stages_before.items()}


@e2e
def test_downscaled_draft_matches_the_full_tiers_placements(sample_run, fake_graphics):
    """720p full tier, 480p draft: the real graphics stage (fake engine) and the real captions stage place the cards
    and cues in the run folder; the draft's placeholders and caption cues sit at the same normalised boxes."""
    hd = ["render.width=1280", "render.height=720", "graphics.enabled=true", 'graphics.engine="graphics/fake"', LOWER_THIRD]
    ctx = _ctx(sample_run.take, sample_run.out, hd)
    assert run(ctx, stop="captions")  # the full tier up to captions: real graphics placement, real caption placement
    full_ovs = json.loads((ctx.w("overlays") / "graphics.json").read_text())["overlays"]
    full_caps = json.loads(ctx.w("captions.json").read_text())["placement"]["cues"]
    assert full_ovs, "the full tier placed no card"

    rec = run_draft(ctx)
    edl = json.loads(ctx.w("edl.json").read_text())
    W, H = rec["video"]["width"], rec["video"]["height"]
    assert (W, H) == (854, 480)  # downscaled from 1280x720
    assert count_frames(Path(rec["video"]["file"])) == sum(p["f1"] - p["f0"] for p in edl["pieces"]) + round(
        float(edl.get("lead_pad_s") or 0) * float(edl["out_fps"])
    )
    ph = {p["id"]: p for p in rec["placeholders"]}
    for o in full_ovs:  # same ids, same boxes as the real cards
        b = o["box"]
        assert ph[o["id"]]["box"] == pytest.approx([b["x"], b["y"], b["w"], b["h"]], abs=1e-9), o["id"]
        png = Image.open(ph[o["id"]]["clip"])
        assert png.size == (max(2, round(b["w"] * W / 2) * 2), max(2, round(b["h"] * H / 2) * 2))
    dctx = DraftCtx(take=ctx.take, outdir=draft_dir(ctx), profile=draft_profile(ctx.profile, 480))
    draft_caps = json.loads(dctx.w("captions.json").read_text())["placement"]["cues"]
    assert rec["video"]["captions_burned"] and draft_caps
    assert [(c["t0"], c["baseline"]) for c in draft_caps] == [(c["t0"], c["baseline"]) for c in full_caps]
    assert "Dialogue:" in dctx.w("captions.ass").read_text()

    # the first card is drawn: its amber edge shows in the proxy at the cue's middle
    o = full_ovs[0]
    t = (o["out0"] + o["out1"]) / 2
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", rec["video"]["file"], "-frames:v", "1"]
    raw = subprocess.run([*cmd, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    frame = np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(int)
    x, y, w, _ = (o["box"][k] for k in ("x", "y", "w", "h"))
    y0 = round(y * H)
    rows = frame[max(0, y0 - 1) : y0 + 4, round(x * W) + 4 : round((x + w) * W) - 4]  # the 2 px edge, rounding aside
    amber = (np.abs(rows - np.array([255, 184, 28])).sum(axis=2) < 90).mean(axis=1)
    assert amber.max() > 0.8, amber


@e2e
def test_cli_draft_and_run_tier_draft(sample_run, capsys):
    take, out = str(sample_run.take), str(sample_run.out)
    args = ["--profile", "talking-head", "--hardware", "cpu", *(a for s in SAMPLE_SET for a in ("--set", s)), "--out", out]
    assert main(["draft", take, *args, "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert env["rushes_json"] == 1 and env["command"] == "draft" and env["ok"]
    assert env["data"]["draft"].endswith("work/draft/draft.mp4") and env["data"]["tier"] == "draft"
    assert main(["run", take, *args, "--tier", "draft", "--height", "480", "--json"]) == 0
    env2 = json.loads(capsys.readouterr().out)
    assert env2["command"] == "run" and env2["data"]["draft"] == env["data"]["draft"]
    assert main(["run", take, *args, "--tier", "draft", "--only", "cut", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["kind"] == "usage"


@e2e
def test_draft_failure_is_an_envelope_and_leaves_no_proxy(sample_run, capsys):
    take, out = str(sample_run.take), str(sample_run.out)
    args = ["--hardware", "cpu", *(a for s in SAMPLE_SET for a in ("--set", s)), "--out", out]
    assert main(["draft", take, *args, "--json"]) == 0
    proxy = Path(json.loads(capsys.readouterr().out)["data"]["draft"])
    assert proxy.exists()
    out_before = _snap(sample_run.out / "out")
    rc = main(["draft", take, *args, "--set", 'scan.words=["Welcome"]', "--json"])  # scan finds a listed word: fails
    env = json.loads(capsys.readouterr().out)
    assert rc == 1 and not env["ok"] and env["error"]["stage"] == "scan" and env["error"]["fix"]
    assert not proxy.exists()  # no older proxy stays behind as if it were current
    assert not (proxy.parent / "draft.json").exists()  # nor its record
    assert _snap(sample_run.out / "out") == out_before


def _fail_args(sample_run) -> tuple[str, list[str]]:
    return str(sample_run.take), [
        "--hardware",
        "cpu",
        *(a for s in SAMPLE_SET for a in ("--set", s)),
        "--out",
        str(sample_run.out),
    ]


@e2e
@pytest.mark.parametrize(("target", "stage"), [("render_draft", "draft:render"), ("place_placeholders", "draft:graphics")])
def test_draft_step_failure_names_the_step(sample_run, capsys, monkeypatch, target, stage):
    import rushes.draft as D
    from rushes.pipeline import StageFailed

    take, args = _fail_args(sample_run)
    assert main(["draft", take, *args, "--json"]) == 0
    proxy = Path(json.loads(capsys.readouterr().out)["data"]["draft"])

    def boom(*a, **k):
        raise StageFailed("planted failure", fix="planted fix")

    monkeypatch.setattr(D, target, boom)
    assert main(["draft", take, *args, "--json"]) == 1
    env = json.loads(capsys.readouterr().out)
    assert env["error"]["stage"] == stage and env["error"]["fix"] == "planted fix"
    assert not proxy.exists() and not (proxy.parent / "draft.json").exists()


@e2e
def test_draft_frame_count_gate_removes_the_proxy(sample_run, capsys, monkeypatch):
    import rushes.draft as D

    take, args = _fail_args(sample_run)
    monkeypatch.setattr(D, "count_frames", lambda p: 1)  # the encode "lost" frames
    assert main(["draft", take, *args, "--json"]) == 1
    env = json.loads(capsys.readouterr().out)
    assert env["error"]["kind"] == "gate_failed" and env["error"]["stage"] == "draft:render"
    assert not (draft_dir(_ctx(sample_run.take, sample_run.out)) / "draft.mp4").exists()


@pytest.mark.parametrize(
    "extra",
    [["--height", "720"], ["--tier", "draft", "--to", "cut"], ["--tier", "draft", "--events", "-"]],
)
def test_run_tier_flag_misuse_is_a_usage_error(tmp_path, capsys, extra):
    take = tmp_path / "take"
    take.mkdir()
    assert main(["run", str(take), "--hardware", "cpu", *extra, "--json"]) == 2  # nothing runs
    assert json.loads(capsys.readouterr().out)["error"]["kind"] == "usage"


@pytest.mark.parametrize("which", ["shared", "subtree"])
def test_an_interrupted_draft_holds_its_locks_until_straggling_threads_end(tmp_path, monkeypatch, which):
    """Re-review: a draft's interrupted _run that leaves a stage thread behind keeps the run folder's lock (and the
    subtree's) until that thread ends, as rushes run does."""
    import threading
    import time as _time

    from rushes import draft
    from rushes.cache import RunLock
    from rushes.contract import RushesError

    take = tmp_path / "take"
    take.mkdir()
    ctx = _ctx(take, take / "_rushes" / "t")
    release = threading.Event()
    stuck = threading.Thread(target=release.wait, daemon=True)
    stuck.start()
    calls = []

    def fake_run(c, start, stop, force, only):
        calls.append(c)
        if (which == "shared") == (len(calls) == 1):
            c._shared["stragglers"] = [stuck]
            raise KeyboardInterrupt
        return True

    monkeypatch.setattr(draft, "_run", fake_run)
    monkeypatch.setattr(draft, "seed", lambda *a: None)
    with pytest.raises(KeyboardInterrupt):
        draft.run_draft(ctx)
    locked = [ctx.outdir] + ([draft.draft_dir(ctx)] if which == "subtree" else [])
    for d in locked:
        with pytest.raises(RushesError):
            RunLock(d).__enter__()
    release.set()
    stuck.join(5)
    for d in locked:
        end = _time.monotonic() + 5
        while True:
            try:
                with RunLock(d):
                    break
            except RushesError:
                assert _time.monotonic() < end, f"{d} never released"
                _time.sleep(0.05)
