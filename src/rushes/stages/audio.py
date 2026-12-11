"""audio: cut the master audio to the EDL (equal-power crossfades over room tone at every join) and finish the voice to a loudness target.

``audio.chain = "voice"`` (the default in the base profile): the measured voice finish chain in ``rushes.audio.chain``
(numpy/scipy; DESIGN 10.5), gated on loudness, true peak, voice crest, master-limiter share, pause floor and clipping.

``audio.chain = "simple"`` (the v0.1 chain, unchanged): high-pass -> denoise (DeepFilterNet when installed, else ffmpeg afftdn; only when the room tone needs it) ->
optional de-esser -> gentle 2:1 compressor -> optional ducked music bed -> two-pass loudness normalisation with a true-peak
ceiling (ffmpeg-normalize when installed, else ffmpeg loudnorm) -> measured and gated.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from ..artifacts import read_artifact, write_artifact
from ..audio import chain as voice_chain
from ..audio import soundrun
from ..audio.chain import room_tone
from ..audiolab import dynamics_gates, measure
from ..gatehelp import explain, failure, track_hint
from ..pipeline import Ctx, StageFailed, stage
from ..timeline import from_dicts, intro_frame_range, output_fps, words_in_pieces
from ..util import filter_script_flag, log, run, stderr_of, which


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


JOINS = ("crossfade", "roomtone", "fade")


def _bounds(pieces: list[dict], sr: int) -> list[tuple[int, int]]:
    """Each piece's source samples: ``round(src * sr)`` at both ends, so the lengths sum exactly whatever the mode."""
    return [(round(p["src0"] * sr), round(p["src1"] * sr)) for p in pieces]


def _ramp(n: int, up: bool) -> np.ndarray:
    """Linear 0 -> 1 (or 1 -> 0) over ``n`` samples, as ffmpeg's afade."""
    r = (np.arange(n) + 0.5) / max(n, 1)
    return (r if up else 1 - r).astype(np.float32)


def splice_pcm(
    x: np.ndarray,
    sr: int,
    pieces: list[dict],
    *,
    mode: str = "crossfade",
    crossfade_ms: float = 10.0,
    fade_ms: float = 30.0,
    words: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """The kept pieces of ``x`` (mono, source time) joined end to end; every piece keeps exactly its own sample count,
    so the picture's timing never moves.

    ``crossfade``: at each join between pieces that do not touch in the source, the outgoing piece runs on into its
    handle and the incoming one starts early in its own, overlapping ``crossfade_ms`` around the join with equal-power
    (quarter-sine) gains: the room tone of both sides is uncorrelated, so its power stays constant and the join never
    drops to silence. Handles clamp to the source and to a third of each piece. Pieces that touch are passed through.
    ``roomtone``: the v0.1 fades (``fade_ms``) with the take's own room tone (``chain.room_tone``) under each fade at the
    complementary power. ``fade``: the v0.1 fades to and from silence. The head and tail of the edit fade from and to
    silence in every mode (no click)."""
    x = np.asarray(x, np.float32)
    x = x.mean(1) if x.ndim > 1 else x
    bd = [(max(0, min(a, len(x))), max(0, min(b, len(x)))) for a, b in _bounds(pieces, sr)]
    lens = [b - a for a, b in bd]
    want = [round(p["src1"] * sr) - round(p["src0"] * sr) for p in pieces]
    offs = np.concatenate([[0], np.cumsum(want)]).astype(int)
    y = np.zeros(int(offs[-1]), np.float32)
    for (a, b), o in zip(bd, offs[:-1], strict=True):
        y[o : o + b - a] = x[a:b]
    if not pieces:
        return y
    if mode in ("fade", "roomtone"):
        rt = room_tone(x, sr, words, seconds=2.0) if mode == "roomtone" else None
        rp = 0
        for i, (L, o) in enumerate(zip(lens, offs[:-1], strict=True)):
            fd = min(round(fade_ms / 1000 * sr), L // 3)
            if fd <= 0:
                continue
            for up, s0 in ((True, o), (False, o + L - fd)):
                g = _ramp(fd, up)
                y[s0 : s0 + fd] *= g
                inner = (up and i > 0) or (not up and i < len(pieces) - 1)
                if rt is not None and inner and len(rt):
                    k = (rp + np.arange(fd)) % len(rt)
                    y[s0 : s0 + fd] += rt[k] * np.sqrt(np.clip(1 - g * g, 0, 1))
                    rp += fd
        return y
    if mode != "crossfade":
        raise ValueError(f"unknown join mode {mode!r} (one of {', '.join(JOINS)})")
    h = round(crossfade_ms / 2000 * sr)
    for i in range(len(pieces) - 1):
        b0, a1 = bd[i][1], bd[i + 1][0]
        if a1 == b0:
            continue  # contiguous in the source: already continuous
        hj = min(h, lens[i] // 3, lens[i + 1] // 3, a1, len(x) - b0)
        j = int(offs[i + 1])
        if hj <= 0:  # no handle on one side (the source's edge): short in-piece fades rather than a butt splice
            fo, fi = min(2 * h, lens[i] // 3), min(2 * h, lens[i + 1] // 3)
            if fo > 0:
                y[j - fo : j] *= _ramp(fo, False)
            if fi > 0:
                y[j : j + fi] *= _ramp(fi, True)
            continue
        th = (np.arange(2 * hj) + 0.5) / (2 * hj) * (np.pi / 2)
        y[j - hj : j + hj] = x[b0 - hj : b0 + hj] * np.cos(th) + x[a1 - hj : a1 + hj] * np.sin(th)
    head = min(2 * h, lens[0] // 3)
    if head > 0:
        y[:head] *= np.sin((np.arange(head) + 0.5) / head * np.pi / 2) ** 2
    tail = min(2 * h, lens[-1] // 3)
    if tail > 0:
        y[len(y) - tail :] *= np.cos((np.arange(tail) + 0.5) / tail * np.pi / 2) ** 2
    return y


def splice(
    src: Path,
    pieces: list[dict],
    fade_ms: int,
    dst: Path,
    *,
    joins: str = "crossfade",
    crossfade_ms: float = 10.0,
    words: list[tuple[float, float]] | None = None,
) -> None:
    """Concatenate the kept pieces of src (``joins``: see ``splice_pcm``); ``fade`` is the v0.1 ffmpeg splice."""
    if joins == "fade":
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
                filter_script_flag(),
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
        _insert_timeline_gaps(dst, pieces)
        return
    import soundfile as sf  # noqa: PLC0415

    x, sr = sf.read(str(src), dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 48000:
        from scipy import signal  # noqa: PLC0415

        x, sr = signal.resample_poly(x, 48000, sr).astype(np.float32), 48000
    y = splice_pcm(x, sr, pieces, mode=joins, crossfade_ms=crossfade_ms, fade_ms=fade_ms, words=words)
    gaps = [max(0, round((float(b["out0"]) - float(a["out1"])) * sr)) for a, b in zip(pieces, pieces[1:])]
    for i, n in reversed([(i, n) for i, n in enumerate(gaps) if n]):
        at = sum(round((float(p["src1"]) - float(p["src0"])) * sr) for p in pieces[: i + 1])
        y = np.concatenate((y[:at], np.zeros(n, np.float32), y[at:]))
    sf.write(str(dst), y, sr, subtype="FLOAT")


def _insert_timeline_gaps(path: Path, pieces: list[dict]) -> None:
    """Insert silence where EDL output pieces are separated."""
    import soundfile as sf  # noqa: PLC0415

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    gaps = [max(0, round((float(b["out0"]) - float(a["out1"])) * sr)) for a, b in zip(pieces, pieces[1:])]
    for i, n in reversed([(i, n) for i, n in enumerate(gaps) if n]):
        at = sum(round((float(p["src1"]) - float(p["src0"])) * sr) for p in pieces[: i + 1])
        x = np.concatenate((x[:at], np.zeros((n, x.shape[1]), np.float32), x[at:]))
    sf.write(str(path), x, sr, subtype="FLOAT")


def _insert_intro_audio(
    path: Path,
    clip: Path,
    edl: dict,
    fps: float,
    transition_s: float = 0.3,
    presenter: Path | None = None,
) -> None:
    """Fill the exact after-hook slot and let the presenter's natural post-word tail finish under the sting."""
    span = intro_frame_range(edl)
    if span is None:
        return
    intro = edl.get("intro") or {}
    from ..media import audio_streams, probe  # noqa: PLC0415
    from ..render.compose import join_audio  # noqa: PLC0415

    a, b = span
    n, total = b - a, round(float(edl["runtime"]) * fps)
    channels = int((audio_streams(probe(path)) or [{}])[0].get("channels") or 1)
    tmp = path.with_name(path.stem + "_intro.wav")
    join_audio([(path, a, 0), (clip, n, 0), (path, total - b, b)], fps, tmp, channels)
    if presenter is not None and presenter.exists() and transition_s > 0 and intro.get("at_take") is not None:
        import soundfile as sf  # noqa: PLC0415

        y, sr = sf.read(str(tmp), dtype="float32", always_2d=True)
        voice, vsr = sf.read(str(presenter), dtype="float32", always_2d=True)
        if vsr != sr:
            from scipy import signal  # noqa: PLC0415

            voice = signal.resample_poly(voice, sr, vsr, axis=0).astype(np.float32)
        start = round(float(intro["at_take"]) * sr)
        slot = round(a * sr / fps)
        count = min(round(float(transition_s) * sr), round(n * sr / fps) // 2, max(0, len(voice) - start), len(y) - slot)
        if count > 0:
            tail = voice[start : start + count]
            if tail.shape[1] != y.shape[1]:
                tail = np.repeat(tail.mean(1, keepdims=True), y.shape[1], axis=1)
            theta = (np.arange(count, dtype=np.float32) + 0.5) / count * np.pi / 2
            y[slot : slot + count] = y[slot : slot + count] * np.sin(theta[:, None]) + tail * np.cos(theta[:, None])
            sf.write(str(tmp), np.clip(y, -1.0, 1.0), sr, subtype="FLOAT")
    tmp.replace(path)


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


def _centre(path: Path) -> None:
    """A mono file -> stereo with the signal centred at -3 dB per channel (ffmpeg's mono -> stereo pan law: integrated
    loudness unchanged), in place. Stereo files are left alone."""
    import soundfile as sf  # noqa: PLC0415

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        sf.write(str(path), np.repeat(x * np.float32(voice_chain.CENTRE), 2, 1), sr, subtype="FLOAT")


def _buses(voice: Path, ctx: Ctx) -> None:
    """The simple chain's buses (declared outputs of the stage): the cleaned voice and a silent FX bus."""
    import soundfile as sf  # noqa: PLC0415

    x, sr = sf.read(str(voice), dtype="float32")
    sf.write(ctx.w("voice_bus.wav"), x, sr, subtype="FLOAT")
    sf.write(ctx.w("fx_bus.wav"), x * 0, sr, subtype="FLOAT")


BUSES = ("voice_bus", "fx_bus", "mix")


def _hint(ctx: Ctx) -> str:
    f = ctx.w("ingest.json")
    return track_hint(read_artifact(f, "ingest") if f.exists() else None)


def check_buses(ctx: Ctx) -> None:
    """Fail at once, plainly, when a bus the stage wrote holds a sample that is not a finite number (before any gate
    reads it as a loudness of NaN)."""
    import soundfile as sf  # noqa: PLC0415

    for b in BUSES:
        f = ctx.w(f"{b}.wav")
        if not f.exists():
            continue
        x, _sr = sf.read(str(f), dtype="float32")
        bad = int((~np.isfinite(x)).sum())
        if bad:
            cause, fix = explain("finite", {"bus": f"{b.replace('_', ' ')} (work/{b}.wav)", "track_hint": _hint(ctx)})
            raise StageFailed(f"audio: {cause} ({bad} of {x.size} samples are not a number)", kind="gate_failed", fix=fix)


def _gate_failure(ctx: Ctx, failed: list[str], facts: dict, details: str) -> StageFailed:
    msg, fix = failure("audio", failed, {**facts, "track_hint": _hint(ctx)}, details)
    for g in failed:
        ctx.events.gate(g, False)
    return StageFailed(msg, kind="gate_failed", fix=fix + " Details: work/audio.json.")


def _voice(ctx: Ctx, A: dict, edit: Path, words: list[tuple[float, float]], edl: dict) -> None:
    """The measured voice finish chain and its gates (crest on the voice bus; the rest on the finished mix), with the
    soundscape's music and ambience beds (``[sound]``) on the master bus."""
    if A.get("denoise") == "deepfilternet" and not which("deep-filter"):
        raise StageFailed(
            "audio denoise deepfilternet: the deep-filter binary is not on PATH (see docs/stages/audio.md)",
            kind="missing_tool",
            fix="install deep-filter or set [audio] denoise to a built-in engine",
        )
    max_floor = float(ctx.p("qa.max_pause_floor", -55.0))
    max_boom = float(ctx.p("qa.max_boom", -6.0))
    beds_fn, sound = soundrun.plan_beds(ctx, A, words, edl)
    try:
        rep = voice_chain.finish(
            edit,
            words,
            {**A, "sfx": [], "max_pause_floor": max_floor, "max_boom": max_boom},
            ctx.work,
            beds_fn=beds_fn,
        )
    except voice_chain.NonFiniteAudio as e:
        cause, fix = explain("finite", {"bus": f"voice after the {e.step} step", "track_hint": _hint(ctx)})
        raise StageFailed(f"audio: {cause} ({e})", kind="gate_failed", fix=fix) from e
    check_buses(ctx)
    rep["sound"] = soundrun.finish_report(ctx, sound, rep["stages"].pop("sound", None))
    fin, target = rep["out"], float(A["target_lufs"])
    tol, tpmax = float(ctx.p("qa.loudness_tolerance", 1.0)), float(ctx.p("qa.max_true_peak", -1.0))
    lim = dict(
        min_crest=float(ctx.p("qa.min_crest", 9.0)),
        max_limiter=float(ctx.p("qa.max_limiter_share", 0.05)),
        max_floor=max_floor,
    )
    floor_src = fin if rep.get("voice_floor_in_master") is None else {**fin, "floor_pause": rep["voice_floor_in_master"]}
    dv, dm = dynamics_gates(rep["voice"], rep["limiter_share"], **lim), dynamics_gates(floor_src, None, **lim)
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
        facts = {**fin, "target": target, "crest": v.get("crest"), "min_crest": lim["min_crest"]}
        facts["limiter"] = f"{rep['limiter_share'] * 100:.1f} %"
        details = (
            f"measured I={fin['I']}, TP={fin['TP']}, crest={v.get('crest')}/{v.get('crest_med')}, "
            f"limiter={rep['limiter_share']}, pause floor={fin.get('floor_pause')}"
        )
        raise _gate_failure(ctx, failed, facts, details)


def _inputs(ctx: Ctx) -> list[Path]:
    """The cut's files, and the sound library's files the beds may use (hashed: a changed track re-runs audio)."""
    files = [ctx.w(f) for f in ("voice.wav", "edl.json", "words.json")] + soundrun.library_files(ctx)
    if ctx.p("intro.place", "after_hook") == "after_hook" and ctx.p("render.intro"):
        files.append(Path(str(ctx.p("render.intro"))).expanduser())
    return files


@stage(
    "audio",
    reads=[
        *("audio", "cut.fade_ms", "qa.loudness_tolerance", "qa.max_true_peak"),
        *("qa.min_crest", "qa.max_limiter_share", "qa.max_pause_floor", "qa.max_boom", "qa.warn_only"),
        *("sound.library", "sound.music", "sound.music_mood", "sound.music_sections", "sound.music_under_db"),
        *(
            "sound.music_where",
            "sound.bookend_max_s",
            "sound.music_gap_db",
            "sound.beat_align",
            "sound.ambience",
            "sound.ambience_db",
            "plugins.allow",
        ),
        *("intro.place", "render.intro", "render.bumper_transition_s"),
    ],
    inputs=_inputs,
    outputs=["work/mix.wav", "work/audio.json", "work/voice_bus.wav", "work/fx_bus.wav"],
    tool="ffmpeg",
    needs=["work/voice.wav", "work/edl.json", "work/words.json"],
    writes=[
        "work/df/**",
        "work/denoise/**",
        "work/mix_trim.wav",
        "work/voice_clean.wav",
        "work/voice_edit.wav",
        "work/voice_music.wav",
    ],
)
def audio(ctx: Ctx) -> None:
    """Cut the master audio to the EDL (crossfaded joins, ``audio.joins``), clean and level the voice, normalise to the target loudness."""
    A = ctx.profile.section("audio")
    edl = read_artifact(ctx.w("edl.json"), "edl")
    edit = ctx.w("voice_edit.wav")
    joins = str(A.get("joins", "crossfade"))
    src_words = None
    if joins == "roomtone" and ctx.w("words.json").exists():  # the room tone comes from the take's own pauses
        src_words = [(float(w["t0"]), float(w["t1"])) for w in read_artifact(ctx.w("words.json"), "words")]
    splice(
        ctx.w("voice.wav"),
        edl["pieces"],
        int(ctx.p("cut.fade_ms", 30)),
        edit,
        joins=joins,
        crossfade_ms=float(A.get("crossfade_ms", 10.0)),
        words=src_words,
    )
    intro_file = str(ctx.p("render.intro") or "")
    if (edl.get("intro") or {}).get("place") == "after_hook" and intro_file:
        _insert_intro_audio(
            edit,
            Path(intro_file).expanduser(),
            edl,
            output_fps(edl),
            float(ctx.p("render.bumper_transition_s", 0.3)),
            ctx.w("voice.wav"),
        )
    words = _words_out(ctx, edl["pieces"], set(edl.get("trimmed_words") or []))
    if A.get("chain", "simple") == "voice":
        return _voice(ctx, A, edit, words, edl)
    before = measure(edit, words)
    rep: dict = {"in": before, "steps": []}
    S = soundrun.section(ctx)
    if S.get("music", "none") != "none" or S.get("ambience", "none") != "none":
        rep["sound"] = {"decisions": [], "assets": [], "skipped": ["the soundscape's beds need audio.chain = voice"]}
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
    check_buses(ctx)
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
    _centre(ctx.w("mix.wav"))  # stereo like the voice chain and the delivery, so every level here is per channel, as qa's
    fin = measure(ctx.w("mix.wav"), words)
    rep["steps"].append("stereo, centred (-3 dB per channel, loudness kept)")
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
        failed = [k for k, ok in rep["gates"].items() if not ok]
        raise _gate_failure(ctx, failed, {**fin, "target": target}, f"measured I={fin['I']}, TP={fin['TP']}")
