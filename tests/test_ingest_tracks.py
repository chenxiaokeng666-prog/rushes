"""ingest.audio_track (finding 13): auto picks the raw mic track of a multi-track recording by its title, an index or a
title substring overrides it, and the choice is recorded (ingest.json, log, considering/decided events)."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

ffmpeg_only = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

OBS = ["Mix (polished)", "Mic raw (edit)", "iPad", "Desktop"]


def _streams(titles: list[str | None], handlers: list[str | None] | None = None) -> list[dict]:
    hs = handlers or [None] * len(titles)
    return [
        {"index": i + 1, "codec_type": "audio", "tags": {k: v for k, v in (("title", t), ("handler_name", h)) if v}}
        for i, (t, h) in enumerate(zip(titles, hs, strict=True))
    ]


def test_auto_prefers_the_raw_edit_mic_track_over_the_mix():
    from rushes.stages.ingest import choose_audio_track

    c = choose_audio_track(_streams(OBS), "auto")
    assert (c.index, c.title, c.mode) == (1, "Mic raw (edit)", "auto")
    assert "edit" in c.reason and "raw" in c.reason
    assert [k["title"] for k in c.candidates] == OBS
    scores = {k["title"]: k["score"] for k in c.candidates}
    assert scores["Mix (polished)"] < 0 and scores["Desktop"] < 0 and scores["iPad"] == 0


@pytest.mark.parametrize(
    ("titles", "want"),
    [
        (["Desktop", "Voice"], 1),
        (["Game", "Music", "Mic"], 2),
        (["Mic", "Mic raw"], 1),  # raw outranks a plain mic
        (["Raw mic", "Edit track"], 1),  # edit is the strongest word
        (["Microphone mix", "Mic"], 1),  # a mix of the mic is avoided
        ([None, None], 0),  # no titles: the first stream
        (["Desktop", "Game"], 0),  # nothing marks a voice: the first stream
    ],
)
def test_auto_ranking(titles, want):
    from rushes.stages.ingest import choose_audio_track

    assert choose_audio_track(_streams(titles), "auto").index == want


def test_auto_reads_the_handler_name_when_there_is_no_title():
    from rushes.stages.ingest import choose_audio_track

    c = choose_audio_track(_streams([None, None], ["SoundHandler", "Mic raw"]), "auto")
    assert c.index == 1 and c.title == "Mic raw"


def test_index_and_title_overrides():
    from rushes.pipeline import StageFailed
    from rushes.stages.ingest import choose_audio_track

    s = _streams(OBS)
    assert choose_audio_track(s, 3).index == 3 and choose_audio_track(s, 3).mode == "index"
    assert choose_audio_track(s, "2").index == 2  # a number written as text is an index
    c = choose_audio_track(s, "ipad")
    assert (c.index, c.mode) == (2, "title")
    with pytest.raises(StageFailed, match="Mic raw"):  # the error lists the titles there are
        choose_audio_track(s, "lavalier")
    with pytest.raises(StageFailed, match="4 audio stream"):
        choose_audio_track(s, 7)


def _multitrack(path, titles: list[str], freqs: list[int], seconds: float = 2.0) -> None:  # noqa: ANN001
    """An OBS-like MKV: a lavfi picture and one titled audio stream per tone (each track its own frequency)."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate=30:duration={seconds}"]
    for f in freqs:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency={f}:duration={seconds}"]
    cmd += ["-map", "0:v"]
    for i in range(len(freqs)):
        cmd += ["-map", f"{i + 1}:a"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac"]
    for i, t in enumerate(titles):
        cmd += [f"-metadata:s:a:{i}", f"title={t}"]
    subprocess.run([*cmd, str(path)], check=True)


def _dominant_hz(wav) -> float:  # noqa: ANN001
    x, sr = sf.read(str(wav), dtype="float32")
    sp = np.abs(np.fft.rfft(x[:sr]))
    return float(np.argmax(sp) * sr / (2 * (len(sp) - 1)))


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []

    def __getattr__(self, name: str):  # noqa: ANN204
        return lambda *a, **k: self.calls.append((name, a, k))


def _ingest(tmp_path, **values):  # noqa: ANN001, ANN202
    from rushes.artifacts import read_artifact
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.ingest import ingest

    take = tmp_path / "take"
    take.mkdir(exist_ok=True)
    _multitrack(take / "program.mkv", OBS, [300, 700, 1100, 1500])
    prof = load("talking-head", hardware="cpu")
    if values:
        from rushes.profiles import with_take_values

        prof = with_take_values(prof, values, "test")
    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=prof)
    ctx.events = _Recorder()  # type: ignore[assignment]
    ctx.stage = "ingest"
    ingest(ctx)
    return ctx, read_artifact(ctx.w("ingest.json"), "ingest")


@ffmpeg_only
def test_ingest_auto_extracts_the_raw_mic_track_and_records_why(tmp_path):
    ctx, ing = _ingest(tmp_path)
    assert _dominant_hz(ctx.w("voice.wav")) == pytest.approx(700, abs=5)  # stream 1, not the mix on stream 0
    t = ing["audio_track"]
    assert (t["index"], t["title"], t["mode"]) == (1, "Mic raw (edit)", "auto")
    assert t["override_key"] == "ingest.audio_track" and t["decision_id"].startswith("track:")
    assert len(t["candidates"]) == 4 and t["reason"]
    names = [c[0] for c in ctx.events.calls]
    assert "considering" in names and "decided" in names
    dec = next(c for c in ctx.events.calls if c[0] == "decided")
    assert dec[2]["chosen"]["index"] == 1 and dec[2]["decision_id"] == t["decision_id"]


@ffmpeg_only
def test_ingest_title_override(tmp_path):
    ctx, ing = _ingest(tmp_path, **{"ingest.audio_track": "desktop"})
    assert _dominant_hz(ctx.w("voice.wav")) == pytest.approx(1500, abs=5)
    assert ing["audio_track"]["mode"] == "title"


@ffmpeg_only
def test_ingest_index_override(tmp_path):
    ctx, ing = _ingest(tmp_path, **{"ingest.audio_track": 0})
    assert _dominant_hz(ctx.w("voice.wav")) == pytest.approx(300, abs=5)
    assert ing["audio_track"]["mode"] == "index"


@ffmpeg_only
def test_picture_delay_override_wins_and_is_recorded_without_a_probe(tmp_path, monkeypatch):
    monkeypatch.setattr("rushes.models.model_path", lambda _model: pytest.fail("override must not need a model"))
    _ctx, ing = _ingest(tmp_path, **{"rushes.main.video_delay_ms": 250})
    assert ing["video_delays"]["main"] == {
        "video_delay_ms": 250.0,
        "source": "override",
        "reason": "profile override",
    }


def test_confident_auto_picture_delay_record_uses_natural_lead(tmp_path, monkeypatch):
    from rushes.stages.ingest import delay_record

    rows = [{"t": i * 12, "lag_frames": 6, "lag_ms": 200, "corr": 0.4, "peak_ratio": 3.0, "face": 0.9} for i in range(6)]
    result = {
        "windows": rows,
        "used": 6,
        "lag_ms": 200,
        "spread_frames": 0,
        "low_confidence": False,
        "signal": "jawOpen",
    }
    monkeypatch.setattr("rushes.sync_probe.measure", lambda *_args, **_kwargs: result)
    rec = delay_record("auto", tmp_path / "cam.mp4", 30.0, tmp_path / "face_landmarker.task")
    assert rec["source"] == "measured" and rec["video_delay_ms"] == 333
    assert rec["measurement"]["strong_windows"] == 6 and rec["measurement"]["spread_frames"] == 0


def test_audio_track_is_a_reviewed_safe_set_key():
    from rushes.schema import SPEC
    from rushes.setkeys import is_safe_set_key

    assert is_safe_set_key("ingest.audio_track")
    typ, _desc, _extra = SPEC["ingest"]["audio_track"]
    assert typ == ["integer", "string"]
    assert is_safe_set_key("rushes.main.video_delay_ms") and is_safe_set_key("rushes.cam.video_delay_ms")


@ffmpeg_only
def test_track_decision_events_validate_against_the_event_schema(tmp_path, monkeypatch):
    import io
    import json as _json

    from rushes.events import Events, check_sequence
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.ingest import ingest

    monkeypatch.setenv("RUSHES_VALIDATE_ARTIFACTS", "1")
    take = tmp_path / "take"
    take.mkdir()
    _multitrack(take / "program.mkv", OBS, [300, 700, 1100, 1500])
    buf = io.StringIO()
    ev = Events([buf], work_file=False)
    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=load("talking-head", hardware="cpu"), events=ev)
    ev.start_run(ctx.outdir, ["ingest"], take=str(take), profile="talking-head")
    ev.stage_start("ingest")
    ctx.stage = "ingest"
    ingest(ctx)
    ev.done("miss")
    ev.end_run(True, None)
    events = [_json.loads(line) for line in buf.getvalue().splitlines()]
    assert not check_sequence(events)
    dec = [e for e in events if e["type"] == "decided"]
    assert len(dec) == 1 and dec[0]["decision_id"].startswith("track:") and dec[0]["chosen"]["index"] == 1
