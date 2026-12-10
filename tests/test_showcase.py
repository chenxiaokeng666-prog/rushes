"""The deterministic showcase planner and its network-free, render-free CLI orchestration."""

import json
import shutil
from pathlib import Path

import pytest

from rushes.cli import main
from rushes.contract import RushesError
from rushes.pipeline import Ctx, mark
from rushes.profiles import Profile
from rushes.showcase import LAYERS, Window, build_showcase, layers_for, pick_windows, render_layer


def _run(root: Path, *, passed: bool = True) -> Path:
    run = root / "run"
    (run / "work" / "overlays").mkdir(parents=True)
    (run / "out").mkdir()
    (run / "state.json").write_text(
        json.dumps(
            {
                "schema": "rushes.state/2",
                "profile": "recorded",
                "profile_values": {
                    "stages.skip": [],
                    "captions.burn": True,
                    "moves.style": "subtle",
                    "moves.max_per_min": 2,
                    "matte.enabled": True,
                    "bokeh.enabled": True,
                    "camoverlay.enabled": False,
                    "graphics.enabled": True,
                    "broll.enabled": True,
                    "sound.music": "auto",
                    "sound.ambience": "room",
                    "sound.sfx": "subtle",
                },
            }
        )
    )
    (run / "out" / "qa.json").write_text(json.dumps({"pass": passed, "failed": [] if passed else ["loudness"]}))
    (run / "work" / "edl.json").write_text(
        json.dumps(
            {
                "out_fps": 30,
                "runtime": 42,
                "pieces": [
                    {"src0": 0, "src1": 8, "out0": 0, "out1": 8, "f0": 0, "f1": 240},
                    {"src0": 12, "src1": 24, "out0": 8, "out1": 20, "f0": 240, "f1": 600},
                    {"src0": 27, "src1": 49, "out0": 20, "out1": 42, "f0": 600, "f1": 1260},
                ],
            }
        )
    )
    (run / "work" / "sentences.json").write_text(json.dumps([{"t0": 0, "t1": 4}, {"t0": 7, "t1": 10}, {"t0": 10, "t1": 12}]))
    (run / "work" / "captions.ass").write_text(
        "Dialogue: 0,0:00:06.00,0:00:08.00,Default,,0,0,0,,First\nDialogue: 0,0:00:08.00,0:00:10.00,Default,,0,0,0,,Second\n"
    )
    (run / "work" / "moves.json").write_text(json.dumps({"fps": 30, "moves": [{"f0": 300, "f1": 450}]}))
    (run / "work" / "broll.json").write_text(json.dumps({"spans": [{"out0": 24, "out1": 30}]}))
    (run / "work" / "overlays" / "graphics.json").write_text(json.dumps({"overlays": [{"id": "card", "out0": 25, "out1": 29}]}))
    return run


def test_layer_order_labels_and_profile_filtering():
    assert [(x.id, x.label) for x in LAYERS] == [
        ("raw", "Raw"),
        ("cuts", "Cuts + fillers"),
        ("audio", "Audio mastered"),
        ("captions", "Captions"),
        ("moves", "Camera moves"),
        ("matte", "Matte + bokeh + camera overlay"),
        ("graphics", "Graphics + B-roll"),
        ("soundscape", "Soundscape (SFX + music + ambience)"),
        ("final", "Final"),
    ]
    profile = {
        "stages": {"skip": []},
        "captions": {"burn": True},
        "moves": {"style": "subtle", "max_per_min": 1},
        "matte": {"enabled": False},
        "bokeh": {"enabled": False},
        "camoverlay": {"enabled": False},
        "graphics": {"enabled": False},
        "broll": {"enabled": False},
        "sound": {"music": "none", "ambience": "none", "sfx": "off"},
    }
    assert [x.id for x in layers_for(profile, None)] == ["raw", "cuts", "audio", "captions", "moves", "final"]
    assert [x.id for x in layers_for(profile, ["final", "cuts", "raw"])] == ["raw", "cuts", "final"]
    profile["stages"]["skip"] = ["sfx"]
    profile["sound"]["music"] = "auto"
    assert "soundscape" in [x.id for x in layers_for(profile, None)]


def test_run_state_records_the_effective_profile_for_later_showcase(tmp_path):
    take = tmp_path / "take"
    take.mkdir()
    profile = Profile("synthetic", tmp_path / "synthetic.toml", {"matte.enabled": False, "stages.skip": ["graphics"]})
    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=profile)
    mark(ctx, "ingest", "done")
    state = json.loads((ctx.outdir / "state.json").read_text())
    assert state["profile_values"] == profile.values


def test_pick_windows_is_deterministic_and_path_independent(tmp_path):
    run = _run(tmp_path / "a")
    selected = layers_for(json.loads((run / "state.json").read_text())["profile_values"], None)
    one = pick_windows(run, selected, 75)
    two = pick_windows(run, selected, 75)
    copy = tmp_path / "elsewhere"
    shutil.copytree(run, copy)
    three = pick_windows(copy, selected, 75)
    assert one == two == three
    assert all(0 <= w.start < w.end <= 42 for w in one)
    assert sum(w.duration for w in one) + len(one) * 0.8 - (len(one) - 1) * 0.25 == pytest.approx(75)
    audio = next(w for w in one if w.layer == "audio")
    assert audio.start <= 4 <= audio.end
    assert next(w for w in one if w.layer == "moves").start <= 10 <= next(w for w in one if w.layer == "moves").end
    assert next(w for w in one if w.layer == "graphics").start >= 21


def test_pick_windows_distributes_requested_length_across_few_layers(tmp_path):
    run = _run(tmp_path)
    selected = layers_for(json.loads((run / "state.json").read_text())["profile_values"], ["raw", "final"])
    windows = pick_windows(run, selected, 75)
    assert [window.duration for window in windows] == pytest.approx([36.825, 36.825])
    assert sum(window.duration for window in windows) + 2 * 0.8 - 0.25 == pytest.approx(75)


def test_pick_windows_uses_intro_free_edl_time_and_ignores_delivery_offsets(tmp_path):
    run = _run(tmp_path)
    doc = json.loads((run / "work" / "edl.json").read_text())
    doc |= {
        "runtime": 43,
        "intro": {"place": "after_hook", "at_frame": 120, "frames": 30},
        "master_offset_s": 5,
        "master_tail_s": 7,
    }
    (run / "work" / "edl.json").write_text(json.dumps(doc))
    selected = layers_for(json.loads((run / "state.json").read_text())["profile_values"], ["raw", "final"])
    windows = pick_windows(run, selected, 75)
    assert [window.duration for window in windows] == pytest.approx([36.825, 36.825])
    assert all(0 <= window.start < window.end <= 42 for window in windows)


def test_pick_windows_refuses_length_longer_than_layers_can_supply(tmp_path):
    run = _run(tmp_path)
    doc = json.loads((run / "work" / "edl.json").read_text())
    doc["runtime"] = 20
    (run / "work" / "edl.json").write_text(json.dumps(doc))
    selected = layers_for(json.loads((run / "state.json").read_text())["profile_values"], ["raw", "final"])
    with pytest.raises(RushesError, match="cannot reach 60 seconds"):
        pick_windows(run, selected, 60)


def test_build_showcase_second_run_is_all_cache_hits(tmp_path, monkeypatch):
    run = _run(tmp_path)
    rendered: list[str] = []

    def render(_run_dir, layer, _window, out):
        rendered.append(layer.id)
        Path(out).write_bytes((layer.id + "\n").encode())
        return Path(out)

    def assemble(clips, labels, out):
        Path(out).write_bytes(b"".join(Path(p).read_bytes() for p in clips) + "|".join(labels).encode())
        return Path(out)

    monkeypatch.setattr("rushes.showcase.render_layer", render)
    monkeypatch.setattr("rushes.showcase.assemble", assemble)
    out = tmp_path / "reel.mp4"
    first = build_showcase(run, out=out)
    assert rendered == [x["layer"] for x in first["layers"]]
    assert not any(x["cache_hit"] for x in first["layers"])
    rendered.clear()
    second = build_showcase(run, out=out)
    assert rendered == []
    assert all(x["cache_hit"] for x in second["layers"])
    assert json.loads(out.with_suffix(".json").read_text()) == second


def test_render_layer_uses_selected_normal_window_path_and_stage_switches(tmp_path, monkeypatch):
    take = tmp_path / "take"
    take.mkdir()
    source = take / "source.bin"
    source.write_bytes(b"synthetic")
    run = tmp_path / "run"
    (run / "work").mkdir(parents=True)
    (run / "out").mkdir()
    (run / "state.json").write_text(
        json.dumps(
            {
                "schema": "rushes.state/2",
                "profile": "recorded",
                "take": str(take),
                "profile_values": {
                    "stages.skip": [],
                    "captions.burn": True,
                    "matte.enabled": False,
                    "skin.enabled": False,
                    "bokeh.enabled": False,
                    "render.audio_bitrate": "128k",
                },
            }
        )
    )
    (run / "work" / "ingest.json").write_text(json.dumps({"main": str(source), "fps": 30}))
    (run / "work" / "edl.json").write_text(
        json.dumps(
            {
                "out_fps": 30,
                "runtime": 21,
                "master_offset_s": 2,
                "master_tail_s": 3,
                "intro": {"place": "after_hook", "at_frame": 150, "frames": 30},
                "pieces": [
                    {"src0": 0, "src1": 5, "out0": 0, "out1": 5, "f0": 0, "f1": 150},
                    {"src0": 5, "src1": 20, "out0": 6, "out1": 21, "f0": 180, "f1": 630},
                ],
            }
        )
    )
    (run / "work" / "picture.json").write_text(json.dumps({"width": 640, "height": 360, "fit": "pad", "pre": []}))
    (run / "work" / "mix.wav").write_bytes(b"mastered")
    (run / "work" / "voice_edit.wav").write_bytes(b"cut audio")
    (run / "work" / "voice.wav").write_bytes(b"raw audio")
    (take / "edits.json").write_text(json.dumps({"schema": "rushes.edits/2", "profile": {"render.audio_bitrate": "999k"}}))
    called = {}

    def window_path(ctx, ing, edl, plan, ass, writer, colour, **kwargs):
        called.update(profile=ctx.profile.values, audio=ctx.w("mix.wav").read_bytes(), edl=edl, range=kwargs["frame_range"])
        Path(kwargs["dst"]).write_bytes(b"clip")

    monkeypatch.setattr("rushes.stages.render.window_path", window_path)
    monkeypatch.setattr("rushes.media.probe", lambda path: {})
    monkeypatch.setattr("rushes.media.video_stream", lambda value: {})
    monkeypatch.setattr("rushes.media.output_colour", lambda value: object())
    out = tmp_path / "clip.mp4"
    render_layer(run, LAYERS[1], Window("cuts", 4, 10), out)
    assert out.read_bytes() == b"clip" and called["range"] == (120, 330)
    assert called["audio"] == b"cut audio"
    assert called["profile"]["captions.burn"] is False
    assert called["profile"]["render.audio_bitrate"] == "128k"
    assert {"captions", "moves", "graphics", "sfx"} <= set(called["profile"]["stages.skip"])

    def trim_audio(src, start, frames, fps, dst):
        Path(dst).write_bytes(Path(src).read_bytes())

    monkeypatch.setattr("rushes.render.compose.trim_audio", trim_audio)
    called.clear()
    render_layer(run, LAYERS[0], Window("raw", 4, 10), out)
    assert called["range"] is None and called["edl"]["runtime"] == 6
    assert (
        not {
            "intro",
            "lead_pad_s",
            "tail_pad_s",
            "master_offset_s",
            "master_tail_s",
            "fade_in_s",
            "fade_out_s",
        }
        & called["edl"].keys()
    )


@pytest.mark.parametrize("qa", [None, {"pass": False, "failed": ["loudness"]}])
def test_showcase_refuses_missing_or_failed_qa_without_output(tmp_path, capsys, qa):
    run = _run(tmp_path)
    if qa is None:
        (run / "out" / "qa.json").unlink()
    else:
        (run / "out" / "qa.json").write_text(json.dumps(qa))
    out = tmp_path / "never.mp4"
    rc = main(["showcase", str(run), "--out", str(out), "--json"])
    env = json.loads(capsys.readouterr().out)
    assert rc == 1 and env["error"]["kind"] == "gate_failed"
    assert not out.exists() and not out.with_suffix(".json").exists()


def test_showcase_length_is_cli_bounded(tmp_path, capsys):
    run = _run(tmp_path)
    rc = main(["showcase", str(run), "--length", "45", "--json"])
    env = json.loads(capsys.readouterr().out)
    assert rc == 2 and env["error"]["kind"] == "usage"


@pytest.mark.parametrize("name", ["master.mp4", "nested/reel.mp4"])
def test_showcase_refuses_explicit_output_inside_any_runs_out_folder(tmp_path, name):
    run = _run(tmp_path / "source")
    other = _run(tmp_path / "other")
    target = other / "out" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"original video")
    sidecar = target.with_suffix(".json")
    sidecar.write_bytes(b"original metadata")
    with pytest.raises(RushesError, match="run's out"):
        build_showcase(run, out=target)
    assert target.read_bytes() == b"original video"
    assert sidecar.read_bytes() == b"original metadata"
