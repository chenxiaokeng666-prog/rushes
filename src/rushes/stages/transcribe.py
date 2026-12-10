"""transcribe: word-timed transcript (whisper.cpp, faster-whisper, or a sidecar file) -> words.json + sentences.json."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import warnings
from collections.abc import Iterator
from pathlib import Path

from ..artifacts import write_artifact
from ..hardware import asr_device
from ..pipeline import Ctx, StageFailed, stage
from ..util import jload, log, run, which


def sentences_from_words(words: list[dict], gap: float = 1.6) -> list[dict]:
    """End a sentence on . ? ! or on a long pause after at least 4 words (unscripted speech runs on)."""
    sents, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        end = re.search(r"[.?!][\"')]*$", w["w"]) or nxt is None or (nxt["t0"] - w["t1"] > gap and len(cur) >= 4)
        if end:
            sents.append(
                {
                    "id": len(sents),
                    "w0": cur[0]["i"],
                    "w1": cur[-1]["i"],
                    "t0": cur[0]["t0"],
                    "t1": cur[-1]["t1"],
                    "text": " ".join(x["w"] for x in cur),
                }
            )
            cur = []
    return sents


def _sidecar(take: Path) -> Path | None:
    for n in ("transcript.json", "words.json", "transcript.srt", "transcript.vtt"):
        if (take / n).exists():
            return take / n
    return None


def _ts(s: str) -> float:
    s = s.replace(",", ".")
    parts = [float(x) for x in s.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def read_sidecar(p: Path) -> list[dict]:
    """transcript.json: [{w,t0,t1}] or {"words": [...]}; .srt/.vtt: cue text spread evenly over the cue."""
    if p.suffix == ".json":
        d = jload(p)
        ws = d.get("words", d) if isinstance(d, dict) else d
        return [{"w": str(w["w"]).strip(), "t0": float(w["t0"]), "t1": float(w["t1"])} for w in ws if str(w["w"]).strip()]
    words = []
    blocks = re.split(r"\n\s*\n", p.read_text().replace("\r", ""))
    for b in blocks:
        m = re.search(r"([\d:.,]+)\s*-->\s*([\d:.,]+)", b)
        if not m:
            continue
        t0, t1 = _ts(m.group(1)), _ts(m.group(2))
        text = " ".join(
            ln for ln in b.splitlines()[b.splitlines().index(next(x for x in b.splitlines() if "-->" in x)) + 1 :]
        ).strip()
        toks = re.sub(r"<[^>]+>", "", text).split()
        if not toks:
            continue
        step = (t1 - t0) / len(toks)
        words += [{"w": t, "t0": round(t0 + k * step, 3), "t1": round(t0 + (k + 1) * step - 0.02, 3)} for k, t in enumerate(toks)]
    return words


def whisper_cpp(ctx: Ctx, wav16: Path) -> list[dict]:
    model = os.environ.get("RUSHES_WHISPER_MODEL") or ctx.p("transcribe.whisper_cpp_model")
    binp = os.environ.get("RUSHES_WHISPER_BIN") or which("whisper-cli")
    if not binp or not model or not Path(model).expanduser().exists():
        raise StageFailed(
            "whisper.cpp needs whisper-cli on PATH (or RUSHES_WHISPER_BIN) and a ggml model (RUSHES_WHISPER_MODEL or [transcribe] whisper_cpp_model)"
        )
    lang = ctx.p("transcribe.language", "en")
    run(
        [binp, "-m", Path(model).expanduser(), "-f", wav16, "-ojf", "-ml", "1", "-sow", "-l", lang, "-of", ctx.w("whisper")],
        capture_output=True,
    )
    d = json.loads(ctx.w("whisper.json").read_text())
    words: list[dict] = []
    for sg in d["transcription"]:
        for t in sg.get("tokens", []):
            tx = t["text"]
            if tx.startswith("[") or not tx.strip():
                continue
            if not re.search(r"[A-Za-z0-9]", tx):
                if words:
                    words[-1]["w"] += tx.strip()
                continue
            t0, t1 = t["offsets"]["from"] / 1000, t["offsets"]["to"] / 1000
            if tx.startswith(" ") or not words:
                words.append({"w": tx.strip(), "t0": t0, "t1": t1})
            else:
                words[-1]["w"] += tx
                words[-1]["t1"] = t1
    return words


_HUB_NOISE = re.compile(r"HF_TOKEN|unauthenticated requests", re.IGNORECASE)


class _HubNoise(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not _HUB_NOISE.search(record.getMessage())


@contextlib.contextmanager
def _quiet_hub() -> Iterator[None]:
    """huggingface_hub's "unauthenticated requests ... set a HF_TOKEN" warning (faster-whisper fetches or checks its
    model through the hub) never reaches the user's log: dropped from the hub's loggers and from ``warnings`` while
    the model loads. Rushes never reads or asks for a token; other hub messages still show."""
    f = _HubNoise()
    names = ["huggingface_hub", *(n for n in logging.root.manager.loggerDict if n.startswith("huggingface_hub."))]
    loggers = [logging.getLogger(n) for n in names]
    for lg in loggers:
        lg.addFilter(f)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"(?is).*(HF_TOKEN|unauthenticated requests)")
            yield
    finally:
        for lg in loggers:
            lg.removeFilter(f)


def faster_whisper(ctx: Ctx, wav16: Path) -> list[dict]:
    try:
        from faster_whisper import WhisperModel  # noqa: PLC0415
    except ImportError as e:
        raise StageFailed(
            'faster-whisper is not installed: pip install "rushes[asr]"',
            kind="missing_tool",
            fix='pip install "rushes[asr]" or put a transcript.json in the take folder',
        ) from e
    device, ctype = asr_device(ctx.p("hardware.accel", "auto"), ctx.caps)
    root = os.environ.get("RUSHES_MODELS")
    log(f"transcribe: faster-whisper {ctx.p('transcribe.model')} on {device}/{ctype}")
    try:
        with _quiet_hub():
            model = WhisperModel(ctx.p("transcribe.model", "small"), device=device, compute_type=ctype, download_root=root)
    except Exception as e:  # noqa: BLE001  GPU init failure -> CPU fallback
        if device == "cpu":
            raise
        log(f"transcribe: {device} failed ({e}); falling back to CPU")
        with _quiet_hub():
            model = WhisperModel(ctx.p("transcribe.model", "small"), device="cpu", compute_type="int8", download_root=root)
    lang = ctx.p("transcribe.language", "en")
    # Decode here and hand over samples: given a path, faster-whisper decodes through PyAV, whose
    # keyword API changed under it (av 19 dropped metadata_errors) and broke clean installs.
    import soundfile as sf  # noqa: PLC0415

    audio, _sr = sf.read(str(wav16), dtype="float32", always_2d=True)
    segs, _ = model.transcribe(
        audio.mean(axis=1),
        language=None if lang == "auto" else lang,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    words = []
    for s in segs:
        for w in s.words or []:
            if w.word.strip():
                words.append({"w": w.word.strip(), "t0": round(float(w.start), 3), "t1": round(float(w.end), 3)})
    return words


def _inputs(ctx: Ctx) -> list[Path]:
    side = _sidecar(ctx.take)
    return [ctx.w("voice.wav")] + ([side] if side else [])


@stage(
    "transcribe",
    reads=["transcribe", "hardware.accel", "lint.proper"],
    inputs=_inputs,
    outputs=["work/words.json", "work/sentences.json"],
    tool="ffmpeg",
)
def transcribe(ctx: Ctx) -> None:
    """Word-timed transcript in master-audio time: whisper.cpp, faster-whisper, or a sidecar transcript from the take folder."""
    eng = ctx.p("transcribe.engine", "auto")
    side = _sidecar(ctx.take)
    if eng == "auto":
        wm = os.environ.get("RUSHES_WHISPER_MODEL") or ctx.p("transcribe.whisper_cpp_model")
        import importlib.util  # noqa: PLC0415

        eng = (
            "sidecar"
            if side
            else "whisper.cpp"
            if (which("whisper-cli") or os.environ.get("RUSHES_WHISPER_BIN")) and wm
            else "faster-whisper"
            if importlib.util.find_spec("faster_whisper")
            else "none"
        )
    log(f"transcribe: engine {eng}")
    wav16 = ctx.w("voice16.wav")
    if eng in ("whisper.cpp", "faster-whisper"):
        run(["ffmpeg", "-v", "error", "-y", "-i", ctx.w("voice.wav"), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", wav16])
    if eng == "sidecar":
        if not side:
            raise StageFailed("engine sidecar: put transcript.json / transcript.srt / transcript.vtt in the take folder")
        words = read_sidecar(side)
    elif eng == "whisper.cpp":
        words = whisper_cpp(ctx, wav16)
    elif eng == "faster-whisper":
        words = faster_whisper(ctx, wav16)
    else:
        words = []
        log("transcribe: no ASR available; word-based stages fall back to silence detection (install rushes[asr] or whisper.cpp)")
    words.sort(key=lambda w: w["t0"])
    for i, w in enumerate(words):
        w["i"] = i
    proper = ctx.p("lint.proper") or {}
    for w in words:
        b = re.sub(r"[^\w]", "", w["w"]).lower()
        if b in proper:
            w["w"] = w["w"].replace(re.sub(r"[^\w]", "", w["w"]), proper[b])
    sents = sentences_from_words(words, float(ctx.p("transcribe.sentence_gap", 1.6)))
    write_artifact(ctx.w("words.json"), "words", words)
    write_artifact(ctx.w("sentences.json"), "sentences", sents)
    ctx.w("transcript.txt").write_text("\n".join(f"[{s['id']}] {s['t0']:.1f}-{s['t1']:.1f} {s['text']}" for s in sents))
    write_artifact(ctx.w("transcribe.json"), "transcribe", {"engine": eng, "words": len(words), "sentences": len(sents)})
    log(f"transcribe: {len(words)} words, {len(sents)} sentences")
