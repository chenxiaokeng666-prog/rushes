"""The ``asr`` port: speech in, word-timed words out (ADR 0020, clean-install finding 10).

``AsrReq(audio, model, language, prompt)`` -> ``AsrRes(words, language)``: ``audio`` is the 16 kHz mono voice the
transcribe stage made, ``words`` are ``{"w", "t0", "t1"}`` in seconds of that audio, and ``language`` is the detected
language (empty when unknown). Behind the normal engine selection, so a remote worker that offers CUDA takes it first
(``remote:cuda``) and a busy or missing worker falls back to this machine under ``hardware.remote_busy``, exactly like
matting.

Engines (``asr.engine``, default ``auto``):

- ``asr/faster-whisper`` (MIT; Whisper weights MIT): CTranslate2 on CUDA (float16) or CPU (int8). The model size is
  ``transcribe.model`` and travels in the request, so a worker runs the model the profile names.

whisper.cpp and sidecar transcripts are not engines: they stay local programs of the transcribe stage.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path

from .ports import EngineCtx, EngineError, Port


@dataclass(frozen=True)
class AsrReq:
    audio: Path
    model: str = "small"
    language: str = "en"  # "auto": detect
    prompt: str | None = None


@dataclass(frozen=True)
class AsrRes:
    words: list
    language: str = ""


ASR: Port[AsrReq, AsrRes] = Port("asr", result=AsrRes)


def cuda_devices() -> int:
    try:
        import ctranslate2  # noqa: PLC0415

        return int(ctranslate2.get_cuda_device_count())
    except Exception:  # noqa: BLE001 - no CUDA runtime: none
        return 0


@ASR.engine("asr/faster-whisper", licence="MIT", backends=("cuda", "cpu"), params={}, mem_gb=2.0)
def faster_whisper(req: AsrReq, ctx: EngineCtx) -> AsrRes:
    try:
        from faster_whisper import WhisperModel  # noqa: PLC0415
    except ImportError as e:
        raise EngineError("unavailable", 'faster-whisper is not installed: pip install "rushes[asr]"') from e
    import soundfile as sf  # noqa: PLC0415

    device, ctype = ("cuda", "float16") if ctx.backend == "cuda" else ("cpu", "int8")
    ctx.log(f"faster-whisper {req.model} on {device}/{ctype}")
    from ..stages.transcribe import _quiet_hub  # noqa: PLC0415  (no HF_TOKEN nag while the model loads)

    with _quiet_hub():
        model = WhisperModel(req.model, device=device, compute_type=ctype, download_root=os.environ.get("RUSHES_MODELS"))
    # Decode here and hand over samples: given a path, faster-whisper decodes through PyAV, whose keyword API changed
    # under it (av 19 dropped metadata_errors) and broke clean installs.
    audio, _sr = sf.read(str(req.audio), dtype="float32", always_2d=True)
    segs, info = model.transcribe(
        audio.mean(axis=1),
        language=None if req.language == "auto" else req.language,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
        initial_prompt=req.prompt,
    )
    words = []
    for s in segs:
        for w in s.words or []:
            if w.word.strip():
                words.append({"w": w.word.strip(), "t0": round(float(w.start), 3), "t1": round(float(w.end), 3)})
    language = str(getattr(info, "language", "") or "").split("-")[0].lower()
    return AsrRes(words, language)


@faster_whisper.prober
def _probe(backend: str) -> bool:
    if importlib.util.find_spec("faster_whisper") is None:
        return False
    return backend == "cpu" or (backend == "cuda" and cuda_devices() > 0)
