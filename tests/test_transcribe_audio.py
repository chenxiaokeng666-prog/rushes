"""faster-whisper gets decoded samples, never a path (a path makes it decode through PyAV, whose API moves)."""

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from rushes.stages import transcribe


class _Ctx:
    caps: dict = {}

    def p(self, key, default=None):
        return {"transcribe.model": "tiny", "transcribe.language": "en", "hardware.accel": "cpu"}.get(key, default)


def test_faster_whisper_is_given_float32_mono_samples(tmp_path, monkeypatch):
    sr = 16000
    tone = (0.25 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)).astype(np.float32)
    wav = tmp_path / "voice16.wav"
    sf.write(wav, tone, sr, subtype="PCM_16")
    seen = {}

    class WhisperModel:
        def __init__(self, *a, **k):
            pass

        def transcribe(self, audio, **kw):
            seen["audio"] = audio
            w = types.SimpleNamespace(word=" hello", start=np.float64(0.1), end=np.float64(0.4))  # array input gives numpy times
            return iter([types.SimpleNamespace(words=[w])]), None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=WhisperModel))
    # the decoding lives in the asr engine (rushes.engines.asr) that transcribe.faster_whisper runs
    from rushes.engines.asr import ASR, AsrReq
    from rushes.engines.ports import EngineCtx

    eng = ASR.engines()["asr/faster-whisper"]
    words = eng.fn(AsrReq(wav, "tiny", "en"), EngineCtx("cpu", tmp_path, {}, lambda m: None)).words
    audio = seen["audio"]
    assert isinstance(audio, np.ndarray) and audio.dtype == np.float32 and audio.ndim == 1
    assert len(audio) == sr and abs(float(np.abs(audio).max()) - 0.25) < 1e-3
    assert words == [{"w": "hello", "t0": 0.1, "t1": 0.4}]
    assert all(type(w[k]) is float for w in words for k in ("t0", "t1"))


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("RUSHES_ASR_SMOKE") != "1", reason="downloads the tiny model; the fresh-install CI job sets RUSHES_ASR_SMOKE=1"
)
def test_real_faster_whisper_transcribes_the_sample_take(tmp_path):
    pytest.importorskip("faster_whisper")
    take = Path(__file__).resolve().parents[1] / "examples" / "sample-take" / "take.mp4"
    wav = tmp_path / "voice16.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(take), "-t", "8", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)],
        check=True,
    )
    from rushes.engines.asr import ASR
    from rushes.engines.ports import BoundEngine

    ctx = _Ctx()
    ctx.state, ctx.stage, ctx.events = {}, "transcribe", types.SimpleNamespace(device=lambda *a, **k: None)
    ctx.work = tmp_path / "work"
    ctx.engines = types.SimpleNamespace(select=lambda port: BoundEngine(ASR.engines()["asr/faster-whisper"], ("cpu",)))
    words = transcribe.faster_whisper(ctx, wav)
    assert any(w["w"].lower().strip(".,") == "welcome" for w in words)
