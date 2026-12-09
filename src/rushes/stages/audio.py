"""audio: cut the master audio to the EDL (with click-free fades) and finish the voice to a loudness target.

``audio.chain = "voice"`` (the default in the base profile): the measured voice finish chain in ``rushes.audio.chain``
(numpy/scipy; DESIGN 10.5), gated on loudness, true peak, voice crest, master-limiter share, pause floor and clipping.

``audio.chain = "simple"`` (the v0.1 chain, unchanged): high-pass -> denoise (DeepFilterNet when installed, else ffmpeg afftdn; only when the room tone needs it) ->
optional de-esser -> gentle 2:1 leveller -> optional ducked music bed -> two-pass loudness normalisation with a true-peak
ceiling (ffmpeg-normalize when installed, else ffmpeg loudnorm) -> measured and gated.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from ..artifacts import read_artifact, write_artifact
from ..audio import chain as voice_chain
from ..audiolab import dynamics_gates, measure
from ..pipeline import Ctx, StageFailed, stage
from ..timeline import from_dicts, words_in_pieces
from ..util import log, run, stderr_of, which


def splice_graph(pieces: list[dict], fade_ms: int) -> str:
    """The filter graph that concatenates the kept pieces with a fade at every cut, never longer than a third of a piece."""
    f = fade_ms / 1000
    parts, labels = [], []
    for i, p in enumerate(pieces):
        d = p["src1"] - p["src0"]
        fd = min(f, d / 3)
        parts.append(
            f"[0:a]atrim=start={p['src0']:.4f}:end={p['src1']:.4f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:d={fd:.4f},afade=t=out:st={max(0.0, d - fd):.4f}:d={fd:.4f}[a{i}]"
        )
        labels.append(f"[a{i}]")
    return ";".join(parts) + ";" + "".join(labels) + f"concat=n={len(pieces)}:v=0:a=1[out]"


def splice(src: Path, pieces: list[dict], fade_ms: int, dst: Path) -> None:
    """Concatenate the kept pieces of src with a short fade at every cut (no clicks)."""
    graph = splice_graph(pieces, fade_ms)
    gf = dst.with_suffix(".filter")
    gf.write_text(graph)
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            src,
            "-filter_complex_script",
            gf,
            "-map",
            "[out]",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-c:a",
            "pcm_f32le",
            dst,
        ]
    )


def loudnorm_2pass(src: Path, dst: Path, I: float, TP: float, pre: str = "") -> dict:
    """ffmpeg loudnorm, measured then applied linearly (no pumping) when the measurement allows it."""
    chain = pre + "," if pre else ""
    e = stderr_of(
        ["ffmpeg", "-hide_banner", "-i", src, "-af", f"{chain}loudnorm=I={I}:TP={TP}:LRA=11:print_format=json", "-f", "null", "-"]
    )
    m = json.loads(e[e.rfind("{") : e.rfind("}") + 1])
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            src,
            "-af",
            f"{chain}loudnorm=I={I}:TP={TP}:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
            f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true,aresample=48000",
            "-c:a",
            "pcm_f32le",
            dst,
        ]
    )
    return m


def _words_out(ctx: Ctx, pieces: list[dict], trimmed: set[int] | frozenset[int] = frozenset()) -> list[tuple[float, float]]:
    if not ctx.w("words.json").exists():
        return []
    words = [w for k, w in enumerate(read_artifact(ctx.w("words.json"), "words")) if int(w.get("i", k)) not in trimmed]
    return [(t0, t1) for t0, t1, _w in words_in_pieces(words, from_dicts(pieces))]


_MAX_LAG = 8192  # samples: the most latency a denoiser may add


def _align(ref: Path, out: Path) -> None:
    """Shift ``out`` back by its measured latency against ``ref`` and trim it to ``ref``'s length (in place)."""
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    from ..audiolab import lag_samples  # noqa: PLC0415

    x, sr = sf.read(str(ref), dtype="float32")
    y, sr2 = sf.read(str(out), dtype="float32")
    if sr2 != sr or x.ndim != y.ndim:
        return
    lag = max(0, lag_samples(x, y, sr, max_lag=_MAX_LAG, both=False))
    y = y[lag : lag + len(x)]
    sf.write(str(out), np.pad(y, [(0, len(x) - len(y))] + [(0, 0)] * (y.ndim - 1)), sr, subtype="FLOAT")


def _buses(voice: Path, ctx: Ctx) -> None:
    """The simple chain's buses (declared outputs of the stage): the cleaned voice and a silent FX bus."""
    import soundfile as sf  # noqa: PLC0415

    x, sr = sf.read(str(voice), dtype="float32")
    sf.write(ctx.w("voice_bus.wav"), x, sr, subtype="FLOAT")
    sf.write(ctx.w("fx_bus.wav"), x * 0, sr, subtype="FLOAT")


def _voice(ctx: Ctx, A: dict, edit: Path, words: list[tuple[float, float]]) -> None:
    """The measured voice finish chain and its gates (crest on the voice bus; the rest on the finished mix)."""
    if A.get("denoise") == "deepfilternet" and not which("deep-filter"):
        raise StageFailed(
            "audio denoise deepfilternet: the deep-filter binary is not on PATH (see docs/stages/audio.md)",
            kind="missing_tool",
            fix="install deep-filter or set [audio] denoise to a built-in engine",
        )
    max_floor = float(ctx.p("qa.max_pause_floor", -55.0))
    rep = voice_chain.finish(edit, words, {**A, "sfx": [], "max_pause_floor": max_floor}, ctx.work)
    fin, target = rep["out"], float(A["target_lufs"])
    tol, tpmax = float(ctx.p("qa.loudness_tolerance", 1.0)), float(ctx.p("qa.max_true_peak", -1.0))
    lim = dict(
        min_crest=float(ctx.p("qa.min_crest", 9.0)),
        max_limiter=float(ctx.p("qa.max_limiter_share", 0.05)),
        max_floor=max_floor,
    )
    dv, dm = dynamics_gates(rep["voice"], rep["limiter_share"], **lim), dynamics_gates(fin, None, **lim)
    rep["gates"] = {
        "integrated": abs(fin["I"] - target) <= tol,
        "true_peak": fin["TP"] <= tpmax,
        "crest": dv["crest"],
        "limiter": dv["limiter"],
        "pause_floor": dm["pause_floor"],
        "no_clipping": fin["clipped"] == 0,
    }
    if fin.get("floor_pause") is None:
        rep["pause_floor"] = "not measured (no words in pauses: transcribe the take, or a take without pauses)"
    rep["notes"] = {k: rep[k] for k in ("pause_floor",) if k in rep}
    warn_only = set(ctx.p("qa.warn_only") or [])
    failed = [k for k, ok in rep["gates"].items() if not ok and k not in warn_only]
    rep["pass"] = not failed
    write_artifact(ctx.w("audio.json"), "audio", rep)
    v = rep["voice"]
    log(
        f"audio (voice chain): {rep['in']['I']:.1f} -> {fin['I']:.1f} LUFS, TP {fin['TP']:.1f} dBTP, "
        f"crest {v.get('crest')}/{v.get('crest_med')} dB, limiter {rep['limiter_share'] * 100:.2f} %, "
        f"pause floor {fin.get('floor_pause')} dBFS"
    )
    if failed:
        raise StageFailed(
            f"audio gates failed: {failed} (measured I={fin['I']}, TP={fin['TP']}, crest={v.get('crest')}/"
            f"{v.get('crest_med')}, limiter={rep['limiter_share']}, pause floor={fin.get('floor_pause')})",
            kind="gate_failed",
            fix="read work/audio.json and adjust [audio] (target loudness, true peak, denoise, expander) or the qa "
            "thresholds, then re-run",
        )


@stage(
    "audio",
    reads=[
        *("audio", "cut.fade_ms", "qa.loudness_tolerance", "qa.max_true_peak"),
        *("qa.min_crest", "qa.max_limiter_share", "qa.max_pause_floor", "qa.warn_only"),
    ],
    inputs=["work/voice.wav", "work/edl.json", "work/words.json"],
    outputs=["work/mix.wav", "work/audio.json", "work/voice_bus.wav", "work/fx_bus.wav"],
    tool="ffmpeg",
)
def audio(ctx: Ctx) -> None:
    """Cut the master audio to the EDL with click-free fades, clean and level the voice, normalise to the target loudness."""
    A = ctx.profile.section("audio")
    edl = read_artifact(ctx.w("edl.json"), "edl")
    edit = ctx.w("voice_edit.wav")
    splice(ctx.w("voice.wav"), edl["pieces"], int(ctx.p("cut.fade_ms", 30)), edit)
    words = _words_out(ctx, edl["pieces"], set(edl.get("trimmed_words") or []))
    if A.get("chain", "simple") == "voice":
        return _voice(ctx, A, edit, words)
    before = measure(edit, words)
    rep: dict = {"in": before, "steps": []}
    cur = edit
    filters = []
    if A["highpass"] > 0:
        filters.append(f"highpass=f={A['highpass']}:poles=2")
    den = A["denoise"]
    floor = before.get("floor_pause") if before.get("floor_pause") is not None else before.get("floor", -90)
    rel_floor = (floor or -90) - (before["I"] if before["I"] > -70 else -23)  # room tone relative to speech loudness
    need = rel_floor > -45
    if den == "auto":
        den = ("deepfilternet" if which("deep-filter") else "afftdn") if need else "off"
    if den == "deepfilternet":
        if not which("deep-filter"):
            raise StageFailed(
                "audio denoise deepfilternet: the deep-filter binary is not on PATH (see docs/stages/audio.md)",
                kind="missing_tool",
                fix="install deep-filter or set [audio] denoise to a built-in engine",
            )
        d = ctx.w("df")
        d.mkdir(exist_ok=True)
        run(["deep-filter", "-o", d, cur], capture_output=True)
        _align(cur, d / cur.name)
        cur = d / cur.name
        rep["steps"].append("denoise: DeepFilterNet")
    elif den == "afftdn":
        filters.append("afftdn=nr=10:nf=-50:tn=1")
        rep["steps"].append("denoise: ffmpeg afftdn")
    if A["deess"]:
        filters.append("deesser=i=0.4")
    if A["compress"]:
        filters.append("acompressor=threshold=-24dB:ratio=2:attack=20:release=300:knee=2.8:detection=rms:makeup=1")
    rep["steps"] += filters
    voice = ctx.w("voice_clean.wav")
    if filters:
        af = ",".join(filters)
        lagged = den == "afftdn"
        if lagged:  # afftdn delays its output by its window: pad the end so the tail survives, then shift it back
            af = f"apad=pad_len={_MAX_LAG}," + af
        run(["ffmpeg", "-v", "error", "-y", "-i", cur, "-af", af, "-c:a", "pcm_f32le", voice])
        if lagged:
            _align(cur, voice)
    else:
        shutil.copy(cur, voice)
    _buses(voice, ctx)
    mixed = voice
    if A["music"]:
        mp = Path(A["music"]).expanduser()
        if not mp.exists():
            raise StageFailed(f"music bed not found: {mp}")
        mixed = ctx.w("voice_music.wav")
        duck = float(A["music_duck_db"])
        run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                voice,
                "-stream_loop",
                "-1",
                "-i",
                mp,
                "-filter_complex",
                f"[1:a]aformat=sample_rates=48000:channel_layouts=mono,volume=-{duck}dB[m];[m][0:a]sidechaincompress=threshold=0.02:ratio=8:attack=50:release=600[md];"
                f"[0:a][md]amix=inputs=2:duration=first:normalize=0[out]",
                "-map",
                "[out]",
                "-c:a",
                "pcm_f32le",
                mixed,
            ]
        )
        rep["steps"].append(f"music bed {mp.name}, ducked")
    target, tp = float(A["target_lufs"]), float(A["true_peak"])
    if which("ffmpeg-normalize"):
        run(
            [
                "ffmpeg-normalize",
                mixed,
                "-nt",
                "ebu",
                "-t",
                str(target),
                "-tp",
                str(tp),
                "-lrt",
                "11",
                "-ar",
                "48000",
                "-c:a",
                "pcm_f32le",
                "-o",
                ctx.w("mix.wav"),
                "-f",
            ],
            capture_output=True,
        )
        rep["steps"].append("loudness: ffmpeg-normalize (two-pass EBU R128)")
    else:
        rep["loudnorm"] = loudnorm_2pass(mixed, ctx.w("mix.wav"), target, tp)
        rep["steps"].append("loudness: ffmpeg loudnorm two-pass (linear)")
    fin = measure(ctx.w("mix.wav"), words)
    if abs(fin["I"] - target) > 0.5 and fin["I"] > -70:  # loudnorm fell back to dynamic mode or missed: one linear trim
        g = target - fin["I"]
        tmp = ctx.w("mix_trim.wav")
        run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                ctx.w("mix.wav"),
                "-af",
                f"volume={g:.2f}dB,aresample=192000,alimiter=limit={10 ** ((tp - 0.3) / 20):.4f}:level=false:latency=true,aresample=48000",
                "-c:a",
                "pcm_f32le",
                tmp,
            ]
        )
        tmp.replace(ctx.w("mix.wav"))
        fin = measure(ctx.w("mix.wav"), words)
        rep["steps"].append(f"linear trim {g:+.2f} dB")
    tol, tpmax = float(ctx.p("qa.loudness_tolerance", 1.0)), float(ctx.p("qa.max_true_peak", -1.0))
    rep["out"] = fin
    rep["gates"] = {
        "integrated": abs(fin["I"] - target) <= tol,
        "true_peak": fin["TP"] <= tpmax,
        "no_clipping": fin["clipped"] == 0,
    }
    rep["pass"] = all(rep["gates"].values())
    write_artifact(ctx.w("audio.json"), "audio", rep)
    log(
        f"audio: {before['I']:.1f} -> {fin['I']:.1f} LUFS, TP {fin['TP']:.1f} dBTP, crest {fin.get('crest')} dB, steps {rep['steps']}"
    )
    if not rep["pass"]:
        raise StageFailed(
            f"audio gates failed: {rep['gates']} (measured I={fin['I']}, TP={fin['TP']})",
            kind="gate_failed",
            fix="read work/audio.json and adjust [audio] (target loudness, true peak, denoise), then re-run",
        )
