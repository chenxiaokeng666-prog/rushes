"""The draft tier (v0.3 R1): a fast proxy in work/draft/, never out/, sharing only tier-independent stages."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from PIL import Image

from rushes.cli import main
from rushes.draft import (
    HEIGHTS,
    SHARED_STAGES,
    SUBTREE_STAGES,
    DraftCtx,
    cpu_seconds,
    draft_dir,
    draft_profile,
    draft_size,
    placeholder_png,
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
    assert abs(dw - w * dh / h) <= 1.0 + 1e-9  # the full tier's aspect, to the nearest even pixel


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
SAMPLE_SET = ["render.width=640", "render.height=360"]  # the session sample run's overrides (conftest SAMPLE_ARGS)
LOWER_THIRD = 'graphics.lower_third={template="lower-third/clean", at="first_sentence", title="Draft title", subtitle="sub"}'


def _snap(root: Path) -> dict[str, tuple[int, int]]:
    return {f.relative_to(root).as_posix(): (f.stat().st_size, f.stat().st_mtime_ns) for f in root.rglob("*") if f.is_file()}


def _ctx(take: Path, out: Path, extra: list[str] | None = None) -> Ctx:
    return Ctx(take=take, outdir=out, profile=load("talking-head", hardware="cpu", overrides=[*SAMPLE_SET, *(extra or [])]))


@e2e
def test_cold_draft_is_fast_never_writes_out_and_full_run_reuses_it(sample_take, sample_run, tmp_path):
    ctx = _ctx(sample_take, tmp_path / "run")
    t0 = time.perf_counter()
    rec = run_draft(ctx)
    secs = time.perf_counter() - t0
    assert not (ctx.outdir / "out").exists(), "the draft wrote out/"
    edl = json.loads((ctx.outdir / "work" / "edl.json").read_text())
    video = Path(rec["video"]["file"])
    assert video == ctx.outdir / "work" / "draft" / "draft.mp4"
    assert count_frames(video) == sum(p["f1"] - p["f0"] for p in edl["pieces"])  # frame-exact proxy
    assert rec["video"]["height"] <= 480 and rec["video"]["captions_burned"]
    assert json.loads((ctx.outdir / "work" / "draft" / "draft.json").read_text())["tier"] == "draft"

    shared = {k: v["at"] for k, v in load_state(ctx)["stages"].items()}
    assert set(shared) == set(SHARED_STAGES)  # nothing tier-dependent ran in the run folder
    t0, c0 = time.perf_counter(), cpu_seconds()
    assert run(ctx)  # the full tier after the draft: every stage, qa included
    rest, rest_cpu = time.perf_counter() - t0, cpu_seconds() - c0
    # acceptance: the cold draft takes <= 25 % of the cold full CPU run of the take. A cold full run = the shared stages
    # (measured inside the draft) + everything the full run did after it. Compared in CPU seconds (this process and its
    # ffmpeg children), so parallel tests and other load on the machine do not skew the ratio; wall time is reported.
    d_cpu, full_cpu = rec["cpu_seconds"]["total"], rec["cpu_seconds"]["shared"] + rest_cpu
    why = (
        f"draft {d_cpu:.1f} CPU s / {secs:.1f} s wall vs full {full_cpu:.1f} CPU s / {rec['seconds']['shared'] + rest:.1f} s wall"
    )
    assert d_cpu <= 0.25 * full_cpu, why
    assert json.loads((ctx.outdir / "out" / "qa.json").read_text())["pass"]
    st = load_state(ctx)["stages"]
    for k in SHARED_STAGES:
        assert st[k]["at"] == shared[k], f"{k} should be served from the draft-time cache"
    plain = json.loads((sample_run.out / "state.json").read_text())["stages"]
    for k in STAGE_NAMES:
        assert st[k]["key"] == plain[k]["key"], f"{k}: the full run after a draft differs from a plain full run"
    assert count_frames(ctx.outdir / "out" / "master.mp4") == sum(p["f1"] - p["f0"] for p in edl["pieces"])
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
def test_placeholders_use_final_placement(sample_run):
    from rushes.stages import graphics as G

    ctx = _ctx(sample_run.take, sample_run.out, ["graphics.enabled=true", LOWER_THIRD])
    rec = run_draft(ctx)
    ph = {p["id"]: p for p in rec["placeholders"]}
    assert "gfx-000-lower-third" in ph, rec["placeholders"]
    dctx = DraftCtx(take=ctx.take, outdir=draft_dir(ctx), profile=draft_profile(ctx.profile, 480))
    cue = next(c for c in G.cues(dctx) if c["id"] == "gfx-000-lower-third")
    edl = json.loads((dctx.w("edl.json")).read_text())
    from rushes.timeline import from_dicts, output_fps

    faces = G._faces(dctx, from_dicts(edl["pieces"], output_fps(edl)), cue["out0"], cue["out1"])
    assert tuple(ph["gfx-000-lower-third"]["box"]) == G.place(cue, faces, [], 640, 360)  # the full tier's box
    clip = Path(ph["gfx-000-lower-third"]["clip"])
    assert clip.suffix == ".png" and clip.is_relative_to(draft_dir(ctx))
    reg = json.loads((dctx.w("overlays") / "graphics.json").read_text())["overlays"]
    assert [o["id"] for o in reg] == list(ph)  # captions in the subtree keep clear of them
    assert not (ctx.outdir / "work" / "graphics").exists() or not any((ctx.outdir / "work" / "graphics").glob("*.png"))
    # the box is drawn: its amber edge shows in the proxy at the cue's middle
    W, H = rec["video"]["width"], rec["video"]["height"]
    t = (cue["out0"] + cue["out1"]) / 2
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{t:.3f}",
            "-i",
            rec["video"]["file"],
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    frame = np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(int)
    x, y, w, h = ph["gfx-000-lower-third"]["box"]
    edge = frame[round(y * H) + 1, round(x * W) + 4 : round((x + w) * W) - 4]
    assert np.mean(np.abs(edge - np.array([255, 184, 28])).sum(axis=1) < 90) > 0.8, edge[:5]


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
