"""transcribe: word-timed transcript (whisper.cpp, faster-whisper, or a sidecar file) -> words.json + sentences.json."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sys
import threading
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path

from ..artifacts import write_artifact
from ..contract import RushesError
from ..pipeline import Ctx, StageFailed, stage
from ..trims import UNALIGNED_TOLD
from ..util import jload, log, run, which

# Disfluent initial prompts: a recogniser primed with fillers writes them down instead of dropping them and stretching
# the neighbouring words over them (OpenAI's prompting guide; measured on whisper.cpp large-v3-turbo: 0 -> 11 fillers
# on the README demo take). Sounds only; words with meaning are never primed.
VERBATIM_PROMPTS = {
    "en": "So, uh, we, um, we use the, uh, data, and, um, it's, uh, it's basically, uh, the same.",
    "de": "Also, äh, wir, ähm, wir nehmen die, äh, Daten, und, ähm, das ist, äh, das ist eigentlich, äh, dasselbe.",
    "fr": "Alors, euh, on, euh, on prend les, euh, données, et, euh, c'est, euh, c'est en fait, euh, pareil.",
    "es": "Entonces, eh, nosotros, em, usamos los, eh, datos, y, em, es, eh, es básicamente, eh, lo mismo.",
    "it": "Allora, ehm, noi, eh, usiamo i, ehm, dati, e, eh, è, ehm, è praticamente, eh, uguale.",
    "pt": "Então, hum, a gente, é, usa os, hum, dados, e, ahn, é, hum, é basicamente, hum, o mesmo.",
    "nl": "Dus, eh, we, ehm, we gebruiken de, eh, data, en, ehm, het is, eh, het is eigenlijk, eh, hetzelfde.",
}
TRIM_KEYS = ("cut.fillers", "cut.repeats", "cut.false_starts")


def trims_wanted(ctx: Ctx) -> bool:
    return any(ctx.p(k, "keep") == "remove" for k in TRIM_KEYS)


def verbatim_prompt(ctx: Ctx, align: str = "none") -> str | None:
    """The disfluent prompt, or None. ``auto``: only when trims are on AND the words will be aligned (``align`` is
    ``ctc``): unaligned fillers can never be cut, so priming for them would only put uh/um in the captions. ``on``
    always (the user asked)."""
    mode = str(ctx.p("transcribe.verbatim", "auto"))
    if mode == "off" or (mode == "auto" and (not trims_wanted(ctx) or align != "ctc")):
        return None
    lang = str(ctx.p("transcribe.language", "en")).split("-")[0].lower()
    return VERBATIM_PROMPTS.get(lang)  # none for auto: a prompt in one language would steer the detection


def sidecar_timing(path: Path) -> str:
    """``sidecar`` for word-timed JSON (transcript.json, words.json): exact times. ``asr`` for .srt/.vtt, whose words are
    spread evenly over each cue: never exact enough to cut inside a sentence on."""
    return "sidecar" if path.suffix.lower() == ".json" else "asr"


def align_mode(ctx: Ctx, engine: str, exact: bool = False) -> tuple[str, str]:
    """(``ctc`` | ``none``, why). auto aligns recogniser output (and cue-spread .srt/.vtt sidecar words) when word-level
    trims are on and alignment can run; ``exact``: the words already have exact times (a JSON sidecar).

    When trims are wanted but alignment cannot run, it is never a silent skip: a missing aligner model goes through
    `models.degraded` (fetched now with ``models.auto_fetch_core``, else one WARNING and a ``notice`` event with the
    fix), no onnxruntime warns the same way, a language without an aligner is one info notice (`_unaligned_notice`).
    ``ctc`` fails the stage instead. What it found is noted for the post-run key (`_key_values`)."""
    from .. import align  # noqa: PLC0415
    from ..models import degraded  # noqa: PLC0415

    mode = str(ctx.p("transcribe.align", "auto"))
    if mode == "none" or engine == "none":
        return "none", "off"
    if mode == "auto" and ((engine == "sidecar" and exact) or not trims_wanted(ctx)):
        return "none", "not needed"
    lang = _lang(ctx)
    note = align.language_note(lang)
    if note:
        if mode == "ctc":
            raise StageFailed(
                f"transcribe.align = ctc: {note[0]}",
                kind="missing_tool",
                fix=f"set transcribe.align = auto (or none) for this {lang!r} take: word-level trims then stay in; "
                "or give exact word times in a transcript.json sidecar",
            )
        _unaligned_notice(ctx, "notice", f"{ALIGN_WHAT} ({note[0]})", note[1], None)
        log(f"transcribe: {note[0]}; word-level trims stay in")
        return "none", note[0]
    auto_fetch = bool(ctx.p("models.auto_fetch_core", False))
    if auto_fetch and align.model_missing():  # checked on its own: onnxruntime missing too must not stop the fetch
        if not degraded(ctx, [align.MODEL_ID], ALIGN_WHAT):
            # The failed fetch already emitted this run's warning and notice. readiness() may also find a missing
            # runtime, but that is still the same degraded alignment outcome rather than a second user action here.
            ctx.model_notices.add(UNALIGNED_TOLD)
    blocked = align.readiness()
    ctx.model_notices.add(ALIGN_RAN_BLOCKED if blocked else ALIGN_RAN_READY)
    if blocked:
        problem, fix = blocked
        if mode == "ctc":
            raise StageFailed(f"transcribe.align = ctc: {problem}", kind="missing_tool", fix=fix)
        if problem == "model not fetched":  # only the model: degraded's notice (dedup on subject and fix)
            if not auto_fetch:
                degraded(ctx, [align.MODEL_ID], ALIGN_WHAT)
            ctx.model_notices.add(UNALIGNED_TOLD)
        else:
            missing = [align.MODEL_ID] if align.model_missing() else None
            _unaligned_notice(ctx, "warning", f"{ALIGN_WHAT} ({problem})", fix, missing)
        log(f"transcribe: word-level trims want aligned word times, but {problem}; trims stay in")
        return "none", problem
    return "ctc", "ok"


ALIGN_WHAT = "transcribe: no word alignment, so filler, repeat and false-start cuts stay in"
# ctx.model_notices entries: what align_mode found in this run, so the post-run key is what ran (not a model fetched
# by hand while transcribe ran, which must re-run it next time)
ALIGN_RAN_BLOCKED = "align-ran:blocked"
ALIGN_RAN_READY = "align-ran:ready"


def _lang(ctx: Ctx) -> str:
    return str(ctx.p("transcribe.language", "en")).split("-")[0].lower()


def _unaligned_notice(ctx: Ctx, kind: str, msg: str, fix: str, missing: list[str] | None) -> None:
    """One log line and one ``notice`` event per run: word-level trims are on but cannot be cut. ``missing``: the
    model ids that are missing (the event's ``models``), None when onnxruntime, a setting or the language blocks."""
    if UNALIGNED_TOLD in ctx.model_notices:
        return
    ctx.model_notices.add(UNALIGNED_TOLD)
    log(f"{'WARNING' if kind == 'warning' else 'note'}: {msg}; {fix if kind != 'warning' else 'run: ' + fix}")
    ctx.events.notice(kind, msg, fix=fix, models=missing)


def _align_record(ctx: Ctx, why: str) -> dict:
    """``{"align": {problem, fix, rerun, level[, missing]}}`` for transcribe.json when trims wanted alignment and it
    could not run, else ``{}``. Cut names the fix from it without importing the aligner; ``rerun``: once the fix is
    in, the next run re-transcribes and aligns (false for a language without an aligner, which comes first: no
    setting or install aligns it); ``level``: warning or notice; ``missing``: the model ids not fetched, if any."""
    from .. import align  # noqa: PLC0415

    align_none = why == "off" and trims_wanted(ctx) and str(ctx.p("transcribe.align", "auto")) == "none"
    if why in ("ok", "off", "not needed") and not align_none:
        return {}
    note = align.language_note(_lang(ctx))
    if note:
        return {"align": {"problem": note[0], "fix": note[1], "rerun": False, "level": "notice"}}
    blocked = align.readiness()
    missing = {"missing": [align.MODEL_ID]} if align.model_missing() else {}
    if align_none:
        fix = 'set transcribe.align = "auto"' + (f" and {blocked[1]}" if blocked else "")
        return {"align": {"problem": "transcribe.align = none", "fix": fix, "rerun": True, "level": "warning", **missing}}
    fix = blocked[1] if blocked else f"rushes models fetch {align.MODEL_ID}"
    return {"align": {"problem": why, "fix": fix, "rerun": True, "level": "warning", **missing}}


def _key_values(ctx: Ctx, values: dict) -> dict:
    """When word-level trims want alignment and this install cannot run it (no onnxruntime, no model), the key holds
    one coarse token (``transcribe.align_blocked``): once the fix is in, transcribe runs again and aligns, and a
    partial fix does not change the key again. After a run it is what align_mode found then (an auto-fetch counts).
    A language without an aligner, no trims, or an aligned install: the profile values as before."""
    from .. import align  # noqa: PLC0415

    if str(ctx.p("transcribe.align", "auto")) != "auto" or not trims_wanted(ctx) or align.language_note(_lang(ctx)):
        return values
    side = _sidecar(ctx.take)
    if side is not None and sidecar_timing(side) == "sidecar":
        return values  # exact sidecar times: never aligned
    if ALIGN_RAN_BLOCKED in ctx.model_notices:
        blocked = True
    elif ALIGN_RAN_READY in ctx.model_notices:
        blocked = False
    else:
        blocked = align.readiness() is not None
    return {**values, "transcribe.align_blocked": True} if blocked else values


def asr_plan(ctx: Ctx, engine: str, exact: bool = False) -> tuple[str, str | None]:
    """(align mode, verbatim prompt), decided before the recogniser runs."""
    amode, _why = align_mode(ctx, engine, exact)
    return amode, verbatim_prompt(ctx, amode)


def sentences_from_words(words: list[dict], gap: float = 1.6, end_t: float | None = None) -> list[dict]:
    """End a sentence on . ? ! or on a long pause after at least 4 words (unscripted speech runs on). ``end_t`` (the
    source's duration): a last sentence that runs to it is split at its last long pause (``edges.split_open_tail``), so
    the cut can drop the cut-off part and keep the complete thought before it."""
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
    if end_t is not None:
        from ..edges import split_open_tail  # noqa: PLC0415

        sents = split_open_tail(sents, words, end_t)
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


def whisper_cpp(ctx: Ctx, wav16: Path, prompt: str | None = None, *, language_out: dict[str, str] | None = None) -> list[dict]:
    model = os.environ.get("RUSHES_WHISPER_MODEL") or ctx.p("transcribe.whisper_cpp_model")
    binp = os.environ.get("RUSHES_WHISPER_BIN") or which("whisper-cli")
    if not binp or not model or not Path(model).expanduser().exists():
        raise StageFailed(
            "whisper.cpp needs whisper-cli on PATH (or RUSHES_WHISPER_BIN) and a ggml model (RUSHES_WHISPER_MODEL or [transcribe] whisper_cpp_model)"
        )
    lang = ctx.p("transcribe.language", "en")
    run(
        [binp, "-m", Path(model).expanduser(), "-f", wav16, "-ojf", "-ml", "1", "-sow", "-l", lang, "-of", ctx.w("whisper")]
        + (["--prompt", prompt] if prompt else []),
        capture_output=True,
    )
    d = json.loads(ctx.w("whisper.json").read_text())
    detected = str((d.get("result") or {}).get("language") or d.get("language") or "").split("-")[0].lower()
    if language_out is not None and detected:
        language_out["language"] = detected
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
_hub_lock = threading.Lock()
_hub_depth = 0  # open `_quiet_hub` contexts (threads may load models at once)
_ORIG_HANDLE: Callable[[logging.Logger, logging.LogRecord], None] = logging.Logger.handle  # saved once, never cleared


def _hub_noise(record: logging.LogRecord) -> bool:
    return (record.name == "huggingface_hub" or record.name.startswith("huggingface_hub.")) and bool(
        _HUB_NOISE.search(record.getMessage())
    )


def _quiet_handle(self: logging.Logger, record: logging.LogRecord) -> None:
    if _hub_noise(record):
        return
    _ORIG_HANDLE(self, record)


@contextlib.contextmanager
def _quiet_hub() -> Iterator[None]:
    """huggingface_hub's "unauthenticated requests ... set a HF_TOKEN" warning (faster-whisper fetches or checks its
    model through the hub) never reaches the user's log: dropped from ``logging`` and from ``warnings`` while the model
    loads. Rushes never reads or asks for a token; other hub messages still show.

    The hub makes its module loggers and its own handler lazily, inside the load, so per-logger or per-handler filters
    set on entry miss some; instead every record of a ``huggingface_hub*`` logger that names the token is dropped
    where ``logging.Logger.handle`` starts, before any filter or handler sees it, for as long as a context is open."""
    global _hub_depth
    # The warnings side is one permanent filter, added when missing and never removed: stages overlap (ADR 0020), and
    # a scoped change of the process-wide filter list either leaks (catch_warnings, left out of order) or removes an
    # identical filter an embedding app installed. Only the targeted logging patch is scoped, under its lock.
    with _hub_lock:
        _ensure_hub_filter()
        if _hub_depth == 0:
            logging.Logger.handle = _quiet_handle  # type: ignore[method-assign]
        _hub_depth += 1
    try:
        yield
    finally:
        with _hub_lock:
            _hub_depth -= 1
            if _hub_depth == 0:
                logging.Logger.handle = _ORIG_HANDLE  # type: ignore[method-assign]


# huggingface_hub's token nag as a Python warning: never shown, process-wide, set once. It names only a token Rushes
# never reads or asks for; every other warning is untouched.
_HUB_WARNING = r"(?is).*(HF_TOKEN|unauthenticated requests)"


def _ensure_hub_filter() -> None:
    """Add the permanent filter unless an identical one is there (an import inside someone's catch_warnings, such as a
    test runner's collection, loses one set at import time)."""
    if not any(f[0] == "ignore" and getattr(f[1], "pattern", None) == _HUB_WARNING for f in warnings.filters):
        warnings.filterwarnings("ignore", message=_HUB_WARNING)


_ensure_hub_filter()


def faster_whisper(ctx: Ctx, wav16: Path, prompt: str | None = None, *, language_out: dict[str, str] | None = None) -> list[dict]:
    """faster-whisper through the ``asr`` engine family (ADR 0020): a remote worker with CUDA first when one is
    configured, then this machine's CUDA, then its CPU, with the busy policy and fallbacks recorded."""
    import importlib.util  # noqa: PLC0415

    from ..engines.asr import AsrReq  # noqa: PLC0415
    from ..engines.ports import EngineError  # noqa: PLC0415

    have = "faster_whisper" in sys.modules or importlib.util.find_spec("faster_whisper") is not None
    if not have and not os.environ.get("RUSHES_REMOTE_URL"):
        raise StageFailed(
            'faster-whisper is not installed: pip install "rushes[asr]"',
            kind="missing_tool",
            fix='pip install "rushes[asr]" or put a transcript.json in the take folder',
        )
    req = AsrReq(wav16, str(ctx.p("transcribe.model", "small")), str(ctx.p("transcribe.language", "en")), prompt)
    try:
        bound = ctx.engines.select("asr")
    except RushesError as e:  # e.g. hardware.accel = cuda with no local CUDA and no worker offering it
        log(f"transcribe: no asr backend for hardware.accel = {ctx.p('hardware.accel', 'auto')} ({e.message}); using the CPU")
        from ..engines.asr import ASR  # noqa: PLC0415
        from ..engines.ports import BoundEngine  # noqa: PLC0415

        bound = BoundEngine(ASR.engines()["asr/faster-whisper"], ("cpu",))
    try:
        result = bound.run(req, ctx)
    except EngineError as e:
        raise StageFailed(f"transcribe: {e.message}", kind=e.envelope_kind, fix=e.fix) from e
    if language_out is not None and result.language:
        language_out["language"] = result.language
    return list(result.words)


def align_ctc(ctx: Ctx, wav16: Path, words: list[dict]) -> list[dict]:
    """Force-align the recogniser's words on the 16 kHz voice (``rushes.align``)."""
    import soundfile as sf  # noqa: PLC0415

    from .. import align  # noqa: PLC0415
    from ..models import model_path  # noqa: PLC0415

    if not wav16.exists():
        run(["ffmpeg", "-v", "error", "-y", "-i", ctx.w("voice.wav"), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", wav16])
    x, rate = sf.read(str(wav16), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    out, n = align.align_words(x, words, align.onnx_emitter(model_path(align.MODEL_ID)), rate)
    log(f"transcribe: aligned {n} of {len(words)} words ({align.MODEL_ID})")
    return out  # in the recogniser's order: align_words keeps the times monotonic


def _voice_seconds(ctx: Ctx) -> float | None:
    """Duration of the take's voice (the source's end, for a recording that stops mid-sentence), None when unreadable."""
    try:
        import soundfile as sf  # noqa: PLC0415

        return float(sf.info(str(ctx.w("voice.wav"))).duration)
    except Exception:  # noqa: BLE001 - a hint for the sentence split only
        return None


def _inputs(ctx: Ctx) -> list[Path]:
    side = _sidecar(ctx.take)
    return [ctx.w("voice.wav")] + ([side] if side else [])


def asr_engine(ctx: Ctx) -> str:
    """``transcribe.engine`` resolved: sidecar, whisper.cpp, faster-whisper or none."""
    eng = ctx.p("transcribe.engine", "auto")
    if eng != "auto":
        return str(eng)
    wm = os.environ.get("RUSHES_WHISPER_MODEL") or ctx.p("transcribe.whisper_cpp_model")
    import importlib.util  # noqa: PLC0415

    if _sidecar(ctx.take):
        return "sidecar"
    if (which("whisper-cli") or os.environ.get("RUSHES_WHISPER_BIN")) and wm:
        return "whisper.cpp"
    if importlib.util.find_spec("faster_whisper") or os.environ.get("RUSHES_REMOTE_URL"):
        return "faster-whisper"  # a worker may run it although this machine has no faster-whisper
    return "none"


@stage(
    "transcribe",
    reads=[
        *("transcribe", "hardware.accel", "lint.proper", *TRIM_KEYS),
        *("asr", "plugins.allow", "hardware.remote", "hardware.remote_families"),
    ],
    inputs=_inputs,
    key_values=_key_values,
    outputs=["work/words.json", "work/sentences.json"],
    tool="ffmpeg",
    engine="asr",
    uses_engine=lambda ctx: asr_engine(ctx) == "faster-whisper",
    needs=["work/voice.wav"],
    writes=["work/transcribe.json", "work/transcript.txt", "work/voice16.wav", "work/whisper*"],
    share=True,
)
def transcribe(ctx: Ctx) -> None:
    """Word-timed transcript in master-audio time: whisper.cpp, faster-whisper, or a sidecar transcript from the take folder."""
    eng = asr_engine(ctx)
    side = _sidecar(ctx.take)
    log(f"transcribe: engine {eng}")
    wav16 = ctx.w("voice16.wav")
    if eng in ("whisper.cpp", "faster-whisper"):
        run(["ffmpeg", "-v", "error", "-y", "-i", ctx.w("voice.wav"), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", wav16])
    exact = eng == "sidecar" and side is not None and sidecar_timing(side) == "sidecar"
    amode, why = align_mode(ctx, eng, exact)  # before the recogniser: the prompt depends on it
    prompt = verbatim_prompt(ctx, amode)
    configured_language = str(ctx.p("transcribe.language", "en"))
    language_record: dict[str, str] = {}
    if eng == "sidecar":
        if not side:
            raise StageFailed("engine sidecar: put transcript.json / transcript.srt / transcript.vtt in the take folder")
        words = read_sidecar(side)
    elif eng == "whisper.cpp":
        words = whisper_cpp(ctx, wav16, prompt, language_out=language_record)
    elif eng == "faster-whisper":
        words = faster_whisper(ctx, wav16, prompt, language_out=language_record)
    else:
        words = []
        log("transcribe: no ASR available; word-based stages fall back to silence detection (install rushes[asr] or whisper.cpp)")
    words.sort(key=lambda w: w["t0"])  # the recogniser's order; alignment keeps it (never re-sorted after)
    timing = "sidecar" if exact else "asr" if words else "none"
    unheard: list[dict] = []
    if amode == "ctc" and words:
        words, timing = align_ctc(ctx, wav16, words), "aligned"
        # Possible recogniser insertions stay in canonical words/sentences so cuts and plans protect their original
        # audio. Captions filters the flag from words_out.json (and therefore the packaged description).
        unheard = [{"w": w["w"], "t0": w["asr_t0"], "t1": w["asr_t1"]} for w in words if w.get("unheard")]
        if unheard:
            log(
                f"transcribe: {len(unheard)} possible inserted words left out of captions and description: "
                + ", ".join(f"'{u['w']}' at {u['t0']:.2f}s" for u in unheard[:8])
            )
    for i, w in enumerate(words):
        w["i"] = i
    proper = ctx.p("lint.proper") or {}
    for w in words:
        b = re.sub(r"[^\w]", "", w["w"]).lower()
        if b in proper:
            w["w"] = w["w"].replace(re.sub(r"[^\w]", "", w["w"]), proper[b])
    sents = sentences_from_words(words, float(ctx.p("transcribe.sentence_gap", 1.6)), _voice_seconds(ctx))
    write_artifact(ctx.w("words.json"), "words", words)
    write_artifact(ctx.w("sentences.json"), "sentences", sents)
    ctx.w("transcript.txt").write_text("\n".join(f"[{s['id']}] {s['t0']:.1f}-{s['t1']:.1f} {s['text']}" for s in sents))
    write_artifact(
        ctx.w("transcribe.json"),
        "transcribe",
        {
            "engine": eng,
            "words": len(words),
            "sentences": len(sents),
            "timing": timing,
            "verbatim": bool(prompt),
            "unheard": unheard,
            **_align_record(ctx, why),
            **(
                {"language": language_record.get("language", "")}
                if configured_language.split("-")[0].lower() == "auto"
                else {"language": configured_language.split("-")[0].lower()}
            ),
        },
    )
    log(f"transcribe: {len(words)} words, {len(sents)} sentences")
