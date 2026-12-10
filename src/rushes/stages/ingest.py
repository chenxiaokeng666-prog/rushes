"""ingest: find the media in the take folder, probe it, extract the master audio and sync any extra files."""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from ..artifacts import write_artifact
from ..contract import RushesError
from ..media import AUDIO_EXT, VIDEO_EXT, audio_streams, detect_vfr, fps_of, probe, video_stream
from ..pipeline import Ctx, StageFailed, stage
from ..util import log, run

# auto track choice: words in a stream's title (or handler name) that mark the voice to edit, strongest first, and words
# that mark a track that is not the voice (a finished mix, the desktop, a game, music)
# (powers of two: a stronger word outranks every weaker one together; one avoided word outweighs them all)
TRACK_PREFER: tuple[tuple[str, int], ...] = (("edit", 8), ("raw", 4), ("mic", 2), ("voice", 1))
TRACK_AVOID: tuple[str, ...] = ("mix", "desktop", "game", "music")
AVOID_SCORE = -16
_GENERIC_HANDLERS = {"soundhandler", "sound handler", "core media audio"}


def _has(word: str, label: str) -> bool:
    return re.search(r"(?<![a-z])" + word, label) is not None


def track_label(stream: dict) -> str:
    """A stream's title, else its handler name (MP4/MOV), else ''; generic handler names (``SoundHandler``) count as ''."""
    tags = {k.lower(): str(v) for k, v in (stream.get("tags") or {}).items()}
    title = tags.get("title", "").strip()
    if title:
        return title
    h = tags.get("handler_name", "").strip()
    return "" if h.lower() in _GENERIC_HANDLERS else h


def track_score(label: str) -> tuple[int, list[str]]:
    """The auto score of a track label and the words that made it."""
    low = label.lower()
    got = [(w, v) for w, v in TRACK_PREFER if _has(w, low)] + [(w, AVOID_SCORE) for w in TRACK_AVOID if _has(w, low)]
    return sum(v for _w, v in got), [f"{w} {v:+d}" for w, v in got]


@dataclass
class TrackChoice:
    """Which audio stream of a file is the voice, and why (``ingest.audio_track``)."""

    index: int  # audio stream number (0 = the file's first audio stream; ffmpeg ``0:a:<index>``)
    title: str
    mode: str  # auto | index | title
    reason: str
    candidates: list[dict] = field(default_factory=list)  # [{index, title, score, words}]

    def record(self, file: Path) -> dict:
        from ..decision_id import decision_key  # noqa: PLC0415

        return {
            "file": file.name,
            "index": self.index,
            "title": self.title,
            "mode": self.mode,
            "reason": self.reason,
            "candidates": self.candidates,
            "decision_id": decision_key("track", ["audio", file.name]),
            "override_key": "ingest.audio_track",
        }


def choose_audio_track(streams: list[dict], setting: object) -> TrackChoice:
    """The voice stream among ``streams`` (ffprobe audio streams, in order) for ``ingest.audio_track``:

    ``"auto"`` scores each stream's title (else handler name): edit +8, raw +4, mic +2, voice +1, and -16 for each of
    mix, desktop, game, music; the best positive score wins (ties: the earlier stream), else stream 0. A number (or a number
    written as text) is the stream index; other text picks the first stream whose title contains it (case-insensitive).
    An index past the last stream, or text no title contains, is a usage error that lists the streams."""
    from ..pipeline import StageFailed  # noqa: PLC0415

    labels = [track_label(s) for s in streams]
    cands = []
    for i, lab in enumerate(labels):
        sc, words = track_score(lab)
        cands.append({"index": i, "title": lab, "score": sc, "words": words})
    listing = ", ".join(f"{c['index']}: {c['title'] or '(untitled)'}" for c in cands)
    raw = str(setting).strip() if setting is not None else "auto"
    if isinstance(setting, bool):
        raw = "auto"
    if raw.lower() in ("", "auto"):
        best = max(cands, key=lambda c: (c["score"], -c["index"])) if cands else None
        if best is None or best["score"] <= 0:
            return TrackChoice(
                0, labels[0] if labels else "", "auto", "no stream title marks a voice track: the first stream", cands
            )
        why = f"its title '{best['title']}' marks the voice to edit ({', '.join(best['words'])}; best of {len(cands)})"
        return TrackChoice(best["index"], best["title"], "auto", why, cands)
    if isinstance(setting, int) or re.fullmatch(r"\d+", raw):
        i = int(raw)
        if i >= len(streams):
            raise StageFailed(
                f"ingest.audio_track = {i}, but the file has {len(streams)} audio stream(s) ({listing})",
                kind="usage",
                fix=f"set ingest.audio_track to auto, a number from 0 to {len(streams) - 1}, or part of a stream title",
            )
        return TrackChoice(i, labels[i], "index", f"ingest.audio_track = {i}", cands)
    for c in cands:
        if raw.lower() in c["title"].lower():
            return TrackChoice(c["index"], c["title"], "title", f"its title contains '{raw}' (ingest.audio_track)", cands)
    raise StageFailed(
        f"ingest.audio_track = '{raw}': no audio stream title contains it ({listing})",
        kind="usage",
        fix="set ingest.audio_track to auto, a stream number, or part of one of the titles listed",
    )


def media_files(take: Path) -> list[Path]:
    return sorted(p for p in take.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT | AUDIO_EXT)


def pick(files: list[Path], pattern: str, exclude: set[Path]) -> Path | None:
    c = [f for f in files if f not in exclude and fnmatch.fnmatch(f.name.lower(), pattern.lower())]
    return max(c, key=lambda f: f.stat().st_size) if c else None


def _outside(files: list[Path], take: Path) -> list[Path]:
    """Agent sessions (RUSHES_AGENT_GUARD=1): media whose resolved path leaves the take folder (a symlink out)."""
    if os.environ.get("RUSHES_AGENT_GUARD") != "1":
        return []
    root = take.resolve()
    return [f for f in files if not f.resolve().is_relative_to(root)]


def _inputs(ctx: Ctx) -> list[Path]:
    files = media_files(ctx.take)
    bad = set(_outside(files, ctx.take))
    inputs = [f for f in files if f not in bad]  # never hash a file the stage will refuse
    # A model fetched after an earlier no-model ingest must change the stage key and trigger measurement.
    try:
        from ..models import model_path  # noqa: PLC0415
        from ..sync_probe import LANDMARKER_MODEL  # noqa: PLC0415

        inputs.append(model_path(LANDMARKER_MODEL))
    except (OSError, ValueError, RushesError):
        pass
    return inputs


def xcorr_offset(a: np.ndarray, b: np.ndarray, sr: int, max_lag_s: float = 10.0) -> tuple[float, float]:
    """Offset (s) such that b(t) ~ a(t - offset), plus a peak/background confidence. Clap-free sync."""
    a = (a - a.mean()) / (a.std() + 1e-9)
    b = (b - b.mean()) / (b.std() + 1e-9)
    c = fftconvolve(b, a[::-1], mode="full")
    lags = np.arange(-len(a) + 1, len(b))
    win = np.abs(lags) <= max_lag_s * sr
    k = int(np.argmax(np.where(win, c, -np.inf)))
    bg = np.sort(np.abs(c[win]))
    conf = float(c[k] / (bg[max(0, len(bg) - 200)] + 1e-9))
    return float(lags[k] / sr), conf


def _load8k(p: Path, seconds: int = 180) -> np.ndarray:
    x, sr = sf.read(p, dtype="float32", frames=48000 * seconds, always_2d=True)
    x = x.mean(1)
    step = sr // 8000 if sr % 8000 == 0 else 1
    return x[::step]


def broll_files(ctx: Ctx, videos: list[Path]) -> dict[str, Path | None]:
    """Insert name -> its B-roll file (the largest video matching the insert's ``file`` glob), when broll is on."""
    if not ctx.p("broll.enabled", True):
        return {}
    out: dict[str, Path | None] = {}
    for name, ins in sorted((ctx.p("broll.inserts") or {}).items()):
        pat = str((ins or {}).get("file") or "")
        out[name] = pick(videos, pat, set()) if pat else None
    return out


def _key_values(ctx: Ctx, values: dict) -> dict:
    """broll keys enter ingest's key only when broll places something: off, or no inserts, keeps the old key."""
    if not values.get("broll.enabled", True) or not values.get("broll.inserts"):
        return {k: v for k, v in values.items() if not k.startswith("broll.")}
    return values


def broll_info(f: Path) -> dict:
    """A B-roll file as the broll stage needs it: duration, rate, frames, size, audio (always muted)."""
    pr = probe(f)
    vs = video_stream(pr) or {}
    fps = fps_of(vs) if vs else 0.0
    dur = float(pr.get("format", {}).get("duration") or 0.0)
    has_audio = bool(audio_streams(pr))
    return {
        "file": str(f),
        "duration": dur,
        "fps": fps,
        "frames": int(vs.get("nb_frames") or 0) or round(dur * fps),
        "width": vs.get("width"),
        "height": vs.get("height"),
        "has_audio": has_audio,
        "muted": has_audio,  # the A-roll's audio is the master throughout; a B-roll's own sound is never mixed
    }


def _no_delay(reason: str, measurement: dict | None = None) -> dict:
    rec = {"video_delay_ms": 0, "source": "none", "reason": reason}
    if measurement is not None:
        rec["measurement"] = measurement
    return rec


def delay_record(setting: object, rush: Path, fps: float, landmarker: Path | None, model_reason: str | None = None) -> dict:
    """Resolve one ``rushes.<role>.video_delay_ms`` setting into its ingest record.

    A numeric override wins without probing. ``auto`` is deliberately conservative: MediaPipe jawOpen, six bounded
    12-second windows, at least four strong windows, no more than two frames of lag spread, then a whole-rush-frame
    correction relative to ``NATURAL_LEAD_MS``. The mouth-motion fallback is diagnostic only and is never auto-applied.
    """
    if isinstance(setting, Real) and not isinstance(setting, bool):
        return {"video_delay_ms": float(setting), "source": "override", "reason": "profile override"}
    if str(setting or "auto").lower() != "auto":
        raise StageFailed(
            f"video delay for {rush.name} must be a number or 'auto', got {setting!r}",
            kind="usage",
            fix="set rushes.main.video_delay_ms or rushes.cam.video_delay_ms to auto or a number",
        )
    if landmarker is None:
        return _no_delay(model_reason or "face-landmarker model is missing; automatic lip-sync measurement skipped")

    from ..sync_probe import measure, measurement_summary, video_delay_ms  # noqa: PLC0415

    try:
        result = measure(rush, start=1.0, windows=6, window=12.0, landmarker=landmarker, allow_fallback=False)
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
        return _no_delay(f"face-landmarker probe unavailable: {e}")
    summary = measurement_summary(result)
    delay = video_delay_ms(result, fps)
    if delay is None:
        face = max((float(row.get("face") or 0.0) for row in result.get("windows") or []), default=0.0)
        if not result.get("windows"):
            reason = "no 12-second face window fits in the rush"
        elif face < 0.5:
            reason = "no face in enough probe frames"
        elif int(result.get("used") or 0) < 4:
            reason = f"only {int(result.get('used') or 0)} strong windows (need 4)"
        else:
            reason = f"lag spread {result.get('spread_frames')} frames is over the 2-frame limit"
        return _no_delay(reason, summary)
    if delay == 0:
        return _no_delay("measured correction is less than one rush frame", summary)
    return {"video_delay_ms": delay, "source": "measured", "measurement": summary}


def video_delays(ctx: Ctx, main: Path, cam: Path | None, main_fps: float) -> dict[str, dict]:
    """Per-presenter-rush delay records. A separate cam is the presenter; otherwise main is probed for a talking head."""
    from ..sync_probe import LANDMARKER_MODEL  # noqa: PLC0415

    roles = {"main": main} | ({"cam": cam} if cam is not None else {})
    settings = {role: ctx.p(f"rushes.{role}.video_delay_ms", "auto") for role in roles}
    auto_roles = [
        role
        for role, setting in settings.items()
        if str(setting or "auto").lower() == "auto" and not (role == "main" and cam is not None)
    ]
    landmarker = None
    model_reason = None
    if auto_roles:
        try:
            from ..models import model_path  # noqa: PLC0415

            landmarker = model_path(LANDMARKER_MODEL)
        except RushesError as e:
            model_reason = f"{e.message}; {e.fix}"

    records: dict[str, dict] = {}
    for role, rush in roles.items():
        setting = settings[role]
        if role == "main" and cam is not None and str(setting or "auto").lower() == "auto":
            rec = _no_delay("separate camera is the presenter rush; main was not probed")
        else:
            if role == "main":
                fps = main_fps
            else:
                stream = video_stream(probe(rush)) or {}
                fps = fps_of(stream) if stream else main_fps
            rec = delay_record(setting, rush, fps, landmarker, model_reason)
        records[role] = rec
        detail = f" ({rec['reason']})" if rec.get("reason") else ""
        log(f"ingest: {role} picture delay {float(rec['video_delay_ms']):+g} ms [{rec['source']}]{detail}")
    return records


@stage(
    "ingest",
    reads=["ingest", "rushes", "broll.enabled", "broll.inserts"],
    inputs=_inputs,
    outputs=["work/ingest.json", "work/voice.wav"],
    tool="ffmpeg",
    key_values=_key_values,
    needs=[],
    writes=["work/cam_audio.wav", "work/main_audio.wav"],
    share=True,
)
def ingest(ctx: Ctx) -> None:
    """Find the take's files, probe them, extract the master audio (48 kHz mono) and sync extra files by cross-correlation."""
    files = media_files(ctx.take)
    bad = _outside(files, ctx.take)
    if bad:
        raise StageFailed(
            f"agent session: {', '.join(f.name for f in bad)} in {ctx.take} resolves to a file outside the take folder",
            kind="usage",
            fix="copy the media into the take folder instead of linking to it, or run the take yourself without the agent",
        )
    videos = [f for f in files if f.suffix.lower() in VIDEO_EXT]
    if not videos:
        raise StageFailed(
            f"no video files in {ctx.take} (looked for {', '.join(sorted(VIDEO_EXT))})",
            fix="put the take's video file in the take folder",
        )
    brolls = broll_files(ctx, videos)
    inserts = {f for f in brolls.values() if f is not None}
    videos = [v for v in videos if v not in inserts]  # a B-roll is never the main or the camera rush
    if not videos:
        raise StageFailed(
            f"every video in {ctx.take} is a B-roll insert ({', '.join(sorted(f.name for f in inserts))})",
            fix="add the A-roll (the take with the voice) or narrow the broll.inserts file globs",
        )
    cam_pat, aud_pat, main_pat = ctx.p("ingest.cam"), ctx.p("ingest.audio"), ctx.p("ingest.main")
    cam = pick(videos, cam_pat, set()) if cam_pat else None
    main = pick(videos, main_pat, {cam} if cam else set()) if main_pat else None
    if main is None:
        rest = [v for v in videos if v != cam]
        if not rest:
            if ctx.p("ingest.cam_as_main_when_alone", False):
                # Opt-in for formats where the camera may be either a presenter rush or the whole A-roll.
                main, cam = cam, None
            else:
                raise StageFailed("only a camera file matched; set [ingest] main")
        else:
            # An OBS-style program*.* file is the finished composite (camera already in it): it is the base only when
            # nothing else is left, so a cam + screen + program take puts the screen under the camera, not the camera twice.
            raw = [v for v in rest if not v.name.lower().startswith("program")]
            main = max(raw or rest, key=lambda f: f.stat().st_size)
    if cam == main:
        cam = None
    ext_audio = pick([f for f in files if f not in inserts], aud_pat, {main, cam}) if aud_pat else None
    pr = probe(main)
    vs = video_stream(pr)
    if vs is None:
        raise StageFailed(f"{main.name} has no video stream")
    aud = audio_streams(pr)
    info = {
        "main": str(main),
        "cam": str(cam) if cam else None,
        "audio_file": str(ext_audio) if ext_audio else None,
        "duration": float(pr["format"]["duration"]),
        "width": vs.get("width"),
        "height": vs.get("height"),
        "fps": fps_of(vs),
        "codec": vs.get("codec_name"),
        "rotation": int((vs.get("tags") or {}).get("rotate", 0) or 0),
        "audio_streams": len(aud),
        "offsets": {},
        "warnings": [],
    }
    if brolls:
        info["broll"] = {}
        for name, f in brolls.items():
            if f is None:
                msg = f"broll insert {name!r}: no video matches its file glob; it is left out"
                info["warnings"].append(msg)
                log("ingest: WARNING: " + msg)
                continue
            info["broll"][name] = broll_info(f)
            b = info["broll"][name]
            log(
                f"ingest: broll {name}={f.name} {b['width']}x{b['height']}@{b['fps']:.2f} {b['duration']:.1f}s"
                + (" (its audio is muted)" if b["has_audio"] else " (no audio)")
            )
    # Variable frame rate (phone footage): recorded here; the conform to CFR at the average rate (info["fps"]) happens
    # at the first decode that needs frames (media.cfr_filter), and every piece's frame maths uses that rate.
    vfr, ev = detect_vfr(main, vs)
    info["vfr"] = vfr
    info["frame_rate_probe"] = ev
    if vfr:
        msg = (
            f"{main.name} has a variable frame rate (container {ev['r_frame_rate']} fps, average {ev['avg_frame_rate']} fps,"
            f" frame duration spread {ev['duration_spread']:.0%}); conformed to constant {info['fps']:.3f} fps"
        )
        info["warnings"].append(msg)
        log("ingest: WARNING: " + msg)
    src_audio = ext_audio or main
    if not ext_audio and not aud:
        raise StageFailed(f"{main.name} has no audio stream and no [ingest] audio file was found")
    src_streams = audio_streams(probe(ext_audio)) if ext_audio else aud
    if not src_streams:
        raise StageFailed(f"{src_audio.name} has no audio stream")
    choice = choose_audio_track(src_streams, ctx.p("ingest.audio_track", "auto"))
    track = choice.index
    info["audio_track"] = choice.record(Path(src_audio))
    log(f"ingest: audio track {track} of {src_audio.name} ('{choice.title or 'untitled'}'): {choice.reason}")
    if len(src_streams) > 1:  # agent mind: the GUI shows the choice; ingest.audio_track overrides it
        ev = ctx.events
        crit = [
            "title words: "
            + ", ".join(f"{w} {v:+d}" for w, v in TRACK_PREFER)
            + ", "
            + ", ".join(f"{w} {AVOID_SCORE}" for w in TRACK_AVOID)
        ]
        cands = [{"index": c["index"], "title": c["title"]} for c in choice.candidates]
        scores = [c["score"] for c in choice.candidates]
        ev.considering(f"track: which audio stream of {src_audio.name} is the voice", cands, crit, scores)
        ev.decided(
            f"track: audio stream {track} ('{choice.title or 'untitled'}') is the voice",
            choice.reason,
            chosen={"index": track, "title": choice.title},
            decision_id=info["audio_track"]["decision_id"],
            candidates=cands,
            criteria=crit,
            scores=scores,
            rejected=[c for c in cands if c["index"] != track],
            confidence=1.0 if choice.mode != "auto" else (0.9 if max(scores) > 0 else 0.4),
        )
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            src_audio,
            "-map",
            f"0:a:{track}",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-c:a",
            "pcm_f32le",
            ctx.w("voice.wav"),
        ]
    )
    log(
        f"ingest: main={main.name} {info['width']}x{info['height']}@{info['fps']:.2f} {info['duration']:.1f}s"
        + (f" cam={cam.name}" if cam else "")
        + (f" audio={ext_audio.name}" if ext_audio else "")
    )
    # sync: every extra file is placed on the master audio's clock (file_t = master_t + offset)
    extras = {"cam": cam} | ({"main": main} if ext_audio else {})
    if ctx.p("ingest.sync") == "xcorr":
        ref = _load8k(ctx.w("voice.wav"))
        for role, f in extras.items():
            if f is None:
                continue
            if not audio_streams(probe(f)):
                info["offsets"][role] = 0.0
                log(f"ingest: {role} has no audio; offset 0 assumed")
                continue
            tmp = ctx.w(f"{role}_audio.wav")
            run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    f,
                    "-map",
                    "0:a:0",
                    "-ac",
                    "1",
                    "-ar",
                    "8000",
                    "-t",
                    "180",
                    "-c:a",
                    "pcm_f32le",
                    tmp,
                ]
            )
            off, conf = xcorr_offset(ref, _load8k(tmp), 8000)
            info["offsets"][role] = round(off, 4)
            info["offsets"][role + "_confidence"] = round(conf, 2)
            log(f"ingest: {role} offset {off:+.3f}s (confidence {conf:.1f})" + ("  WARNING: weak peak" if conf < 1.5 else ""))
    else:
        info["offsets"] = {k: 0.0 for k, f in extras.items() if f}
    info["video_delays"] = video_delays(ctx, main, cam, float(info["fps"]))
    write_artifact(ctx.w("ingest.json"), "ingest", info)
