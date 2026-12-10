"""Finding 10 (ADR 0020): speech recognition is the ``asr`` engine family, so a remote worker with CUDA takes it."""

from __future__ import annotations

import importlib.util
import threading
from pathlib import Path

import pytest

from rushes.engines import asr as asr_mod
from rushes.engines.asr import ASR, AsrRes
from rushes.pipeline import load_stages, placement
from rushes.stages import transcribe as tr
from rushes.worker import Worker, make_server

TOKEN = "test-token-0123456789"
WORDS = [{"w": "hello", "t0": 0.1, "t1": 0.4}, {"w": "there.", "t0": 0.5, "t1": 0.9}]


@pytest.fixture
def fake_whisper(monkeypatch):
    """faster-whisper replaced by a recorder: any backend 'works' (the worker and the client share this process)."""
    eng = ASR.engines()["asr/faster-whisper"]
    seen: list[str] = []

    def fn(req, ctx):
        seen.append(ctx.backend)
        assert Path(req.audio).read_bytes() == b"RIFF-fake"
        return AsrRes([dict(w) for w in WORDS], "en")

    monkeypatch.setattr(eng, "fn", fn)
    monkeypatch.setattr(eng, "_probe", lambda b: True)
    return seen


@pytest.fixture
def worker(tmp_path):
    w = Worker(token=TOKEN, root=tmp_path / "worker", engines=["asr/faster-whisper"])
    server = make_server(w, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _wav(ctx) -> Path:
    p = ctx.w("voice16.wav")
    p.write_bytes(b"RIFF-fake")
    return p


def test_asr_is_a_core_port_with_cuda_and_cpu():
    eng = ASR.engines()["asr/faster-whisper"]
    assert eng.manifest.backends == ("cuda", "cpu") and eng.manifest.licence == "MIT"
    st = load_stages()["transcribe"]
    assert st.engine == "asr"


def test_transcription_goes_to_the_worker_first(worker, fake_whisper, ctx_factory, monkeypatch, capsys):
    monkeypatch.setenv("RUSHES_REMOTE_URL", worker)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    ctx = ctx_factory(**{"hardware.accel": "cuda", "transcribe.model": "small", "transcribe.engine": "faster-whisper"})
    ctx.stage = "transcribe"
    language = {}
    words = tr.faster_whisper(ctx, _wav(ctx), language_out=language)
    assert words == WORDS
    assert language == {"language": "en"}
    assert fake_whisper == ["cuda"]  # ran by the worker's in-process engine on its CUDA backend
    used = ctx.state["stages"]["transcribe"]["engines"]
    assert used[0]["engine"] == "asr/faster-whisper" and used[0]["backend"].startswith("remote:")
    assert "no CUDA device" not in capsys.readouterr().err
    assert placement(ctx, load_stages()["transcribe"]).lane.startswith("remote:")


def test_an_unreachable_worker_falls_back_to_this_machine(fake_whisper, ctx_factory, monkeypatch):
    monkeypatch.setenv("RUSHES_REMOTE_URL", "http://127.0.0.1:9")  # nothing listens there
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    monkeypatch.setenv("RUSHES_REMOTE_PROBE_TIMEOUT", "1")
    ctx = ctx_factory(**{"transcribe.engine": "faster-whisper"})
    ctx.stage = "transcribe"
    assert tr.faster_whisper(ctx, _wav(ctx)) == WORDS
    assert fake_whisper and not fake_whisper[-1].startswith("remote:")


def test_no_backend_for_the_accel_runs_on_the_cpu_without_the_cuda_warning(ctx_factory, monkeypatch, capsys):
    eng = ASR.engines()["asr/faster-whisper"]
    monkeypatch.setattr(eng, "fn", lambda req, ctx: AsrRes([dict(WORDS[0])]))
    monkeypatch.setattr(asr_mod, "cuda_devices", lambda: 0)
    monkeypatch.setattr(eng, "_probe", lambda b: b == "cpu")
    monkeypatch.delenv("RUSHES_REMOTE_URL", raising=False)
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object() if name == "faster_whisper" else real(name, *a))
    ctx = ctx_factory(**{"hardware.accel": "cuda"})
    ctx.stage = "transcribe"
    assert tr.faster_whisper(ctx, _wav(ctx)) == [WORDS[0]]
    assert "no CUDA device" not in capsys.readouterr().err


def test_the_key_holds_the_asr_engine_only_when_faster_whisper_runs(ctx_factory, tmp_path):
    from rushes.pipeline import engine_in_use

    st = load_stages()["transcribe"]
    ctx = ctx_factory(**{"transcribe.engine": "faster-whisper"})
    assert engine_in_use(ctx, st)
    side = ctx_factory(**{"transcribe.engine": "sidecar"})
    assert not engine_in_use(side, st)


def test_a_remote_stage_is_placed_on_the_worker_lane_and_re_admitted_where_it_falls_back(
    fake_whisper, worker, ctx_factory, monkeypatch
):
    """Review (#10): placement names the worker's lane (it claims almost nothing here); when the worker refuses at run
    time, the engine layer reports the local backend before it runs there, and the runner re-admits the stage on that
    lane with that backend's claim (rushes.pipeline.backend_placement)."""
    from rushes.pipeline import backend_placement

    monkeypatch.setenv("RUSHES_REMOTE_URL", worker)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    ctx = ctx_factory(**{"hardware.accel": "cuda", "transcribe.engine": "faster-whisper"})
    pl = placement(ctx, load_stages()["transcribe"])
    assert pl.lane.startswith("remote:") and pl.mem_gb == pytest.approx(0.25)

    monkeypatch.setenv("RUSHES_REMOTE_URL", "http://127.0.0.1:9")  # the worker is gone by run time
    monkeypatch.setenv("RUSHES_REMOTE_PROBE_TIMEOUT", "1")
    run_ctx = ctx_factory(**{"transcribe.engine": "faster-whisper"})
    run_ctx.stage = "transcribe"
    asked = []
    run_ctx.on_backend = lambda bound, b: asked.append(backend_placement(run_ctx, bound, b))
    assert tr.faster_whisper(run_ctx, _wav(run_ctx)) == WORDS
    assert asked and not asked[-1].lane.startswith("remote:")
