"""qa: deterministic gates on the master. A failed gate fails the run, and `rushes publish` refuses it (ADR 0007; the
derivatives are prepared beside the master and released only by this gate, ADR 0020).

The gates come in families, one function each, run in order from ``GATE_FAMILIES`` (a stage that adds gates adds a
family function there, or, for a picture-layer stage with its own ``<stage>_gates(doc, ...)``, an entry to
``PICTURE_LAYER_GATES``). Every family reads what it needs through a shared ``QARun`` and adds to its ``gates`` and
``info``:

- ``master_gates``: resolution, frame count (master frames == sum of piece frames + intro/outro frames), A/V duration.
- ``sound_gates``: integrated loudness and true peak (measured on the delivered AAC), no clipping, ``audio_offset`` (the
  delivered audio against the spliced source voice, within half a frame; measured after the intro when one is joined),
  and with ``audio.chain = "voice"`` the voice dynamics gates (``crest``, ``pause_floor`` on the delivered AAC,
  ``limiter`` from work/audio.json).
- ``sound_licence_gates``: ``sound_licence``, every music / ambience / SFX asset of the master licensed for publishing
  (work/audio.json, work/sfx.json), with a fix text; the asset records in ``info.sound_assets``. With music or
  ambience beds, ``pause_floor`` gates the voice's own floor (the beds fill pauses by design).
- ``picture_detector_gates``: no black runs, optional frozen-picture check.
- ``edit_gates``: no long pauses, platform duration limits, EDL valid, scan clean (blurred on-screen hits listed under
  ``info.redactions``, masked), caption lint, caption reading timing (``caption_timing``: cue duration, gaps, reading
  speed), content lint on the captions.
- ``picture_layer_gates``: each picture stage's own gate function on its artifact when that stage ran (matte, skin,
  bokeh, moves: ``moves_smooth``, ``moves_softness``, ``moves_jump_cuts``); never re-implemented here.
- ``notice_family``: notices a stage reports (camoverlay; layout: the face share, stretch and close beat; skin and bokeh when on but nothing was processed), listed
  under ``notices``, never a failure.
- ``overlay_gates``: no overlay over a burned caption, no two overlays over each other at the same time, every overlay
  inside the frame's safe zone (``qa.overlay_margin``, plus the UI bands of vertical platforms).
- ``vmaf_family``: VMAF of the master against the mezzanine, only when ffmpeg has libvmaf and both have the same
  shape; informational (``info.vmaf``), never a gate: the mezzanine is the picture before grade, overlays and captions.

qa.json also lists every engine and external program each stage used (backend, version, licence) and every plugin
with its licence terms (``engines``, ``plugins``). Writes out/qa.json and a contact sheet.
"""

from __future__ import annotations

import functools
import importlib
import io
import json
import math
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .. import edges as edgelib
from .. import trims as trimlib
from ..artifacts import artifact_names, read_artifact, write_artifact
from ..audiolab import BOOM_SOURCE_RISE, dynamics_gates, lag_samples, measure, speech_dynamics, tone_ratios
from ..contract import RushesError
from ..gatehelp import failure, track_hint
from ..lint import MIN_FLASH_S, caption_timing, lint_text
from ..media import count_frames, detect_runs, probe, video_stream
from ..pipeline import MEZZ_DIR, STAGE_NAMES, Ctx, StageFailed, load_stages, load_state, stage, tool_fingerprint
from ..screen import frame_gates, ocr_boxes
from ..timeline import from_dicts, master_offset_s, output_fps, video_delay_ms
from ..util import log, out, run, stderr_of

Gates = dict[str, bool]


# ------------------------------------------------------------------------------------------------ shared run state


@dataclass
class QARun:
    """What every gate family reads (the master, its probe, the qa section) and writes (``gates``, ``info``)."""

    ctx: Ctx
    Q: dict
    master: Path
    probe: dict
    gates: Gates = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    notices: list[str] = field(default_factory=list)  # reported in qa.json ``notices``, never a failure
    _arts: dict = field(default_factory=dict)

    def art(self, rel: str, name: str, default: Any = None) -> Any:
        """The artifact ``rel`` (``work/edl.json``) read once, or ``default`` when it does not exist."""
        if rel not in self._arts:
            p = self.ctx.outdir / rel
            self._arts[rel] = read_artifact(p, name) if p.exists() else default
        return self._arts[rel]

    @property
    def edl(self) -> dict:
        return self.art("work/edl.json", "edl")

    @property
    def master_json(self) -> dict:
        return self.art("out/master.json", "master", {})

    @property
    def words_out(self) -> list:
        return self.art("work/words_out.json", "words_out", [])

    @property
    def fps(self) -> float:
        return output_fps(self.edl)

    @property
    def size(self) -> tuple[int, int]:
        return int(self.ctx.p("render.width")), int(self.ctx.p("render.height"))

    @property
    def duration(self) -> float:
        return float(self.probe["format"]["duration"])


# ------------------------------------------------------------------------------------------------ master


def master_gates(r: QARun) -> None:
    v = next(s for s in r.probe["streams"] if s["codec_type"] == "video")
    a = next((s for s in r.probe["streams"] if s["codec_type"] == "audio"), None)
    W, H = r.size
    r.gates["resolution"] = (v["width"], v["height"]) == (W, H)
    r.info["resolution"] = [v["width"], v["height"]]
    dv = float(v.get("duration") or r.duration)
    da = float(a.get("duration") or r.duration) if a else 0.0
    r.info["durations"] = [round(dv, 3), round(da, 3)]
    r.gates["av_sync"] = a is not None and abs(dv - da) * 1000 <= float(r.Q["av_sync_ms"])
    # every master: the edit's frames plus any intro/outro frames (master.json bumper_frames)
    fps = r.fps
    want = sum(p.frames for p in from_dicts(r.edl["pieces"], fps)) + int(r.master_json.get("bumper_frames") or 0)
    got = count_frames(r.master)
    r.info["frame_count"] = {"value": got, "expected": want, "runtime_frames": round(float(r.edl["runtime"]) * fps)}
    r.gates["frame_count"] = got == want


# ------------------------------------------------------------------------------------------------ sound


def audio_offset_ms(ref: Path, delivered: Path, skip_s: float = 0.0) -> float | None:
    """How late (ms; negative = early) ``delivered`` runs against ``ref``, by cross-correlation over the first 30 s.
    ``skip_s`` seconds at the head of ``delivered`` (an intro) are left out first."""
    import soundfile as sf  # noqa: PLC0415

    x, sr = sf.read(str(ref), dtype="float32", always_2d=True)
    y, sr2 = sf.read(str(delivered), dtype="float32", always_2d=True)
    y = y[int(round(skip_s * sr2)) :]
    if sr != sr2 or not len(x) or not len(y):
        return None
    return round(lag_samples(x.mean(1), y.mean(1), sr) * 1000 / sr, 2)


def audio_offset_skip(master_json: dict, fps: float) -> float | str:
    """Seconds of intro at the head of the master (0 without bumpers), or why the offset cannot be measured."""
    if master_json.get("intro_place") == "after_hook":
        # the sting sits inside the edit's timeline (measured from the opening hook); what is in front of the edit is the
        # held lead-in picture alone, silent, and it is always skipped
        return int(master_json.get("intro_frames") or 0) / float(fps)
    if not master_json.get("bumper_frames"):
        return 0.0
    if "intro_frames" not in master_json:
        return "not checked (intro/outro joined by a render that did not record intro_frames; re-render)"
    return int(master_json["intro_frames"]) / float(fps)


def audio_offset_check(r: QARun, wav: Path) -> None:
    """The ``audio_offset`` gate on the delivered audio ``wav`` against the spliced source voice. With an intro/outro
    joined it is measured after the intro, and ``info`` says the bumpers' own audio is not checked; when it cannot be
    measured with bumpers (a render that did not record ``intro_frames``) qa lists a notice instead of skipping
    silently."""
    voice = r.ctx.w("voice_edit.wav")
    skip = audio_offset_skip(r.master_json, r.fps)
    if not voice.exists():
        r.info["audio_offset_ms"] = "not checked (no spliced voice)"
    elif isinstance(skip, str):
        r.info["audio_offset_ms"] = skip
        r.notices.append(f"audio_offset: {skip}")
    else:
        # the spliced source audio is in sync with the picture by construction: the delivered audio must line up with it
        off = audio_offset_ms(voice, wav, skip_s=skip)
        tol = min(float(r.Q["av_sync_ms"]), 500.0 / r.fps)
        r.info["audio_offset_ms"] = {"value": off, "tolerance": round(tol, 1), "after_intro_s": round(skip, 3)}
        if r.master_json.get("bumper_frames"):
            r.info["audio_offset_ms"]["bumpers"] = (
                "measured from the opening hook; the inserted intro and outro audio themselves are not checked"
                if r.master_json.get("intro_place") == "after_hook"
                else "measured on the edit after the intro; the intro and outro audio themselves are not checked"
            )
        r.gates["audio_offset"] = off is not None and abs(off) <= tol


DULL_BELOW = -2.5  # dB: a voice this much darker above 5 kHz than its source gets a notice (never a failure)


def voice_dynamics_info(r: QARun) -> None:
    """Report speech-only voice LRA and the spread of p90 speech level across 30 s windows; never add a gate."""
    import soundfile as sf  # noqa: PLC0415

    voice = r.ctx.w("voice_bus.wav")
    if not voice.exists():
        r.info["voice_dynamics"] = "not measured (no voice bus)"
        return
    x, sr = sf.read(str(voice), dtype="float32", always_2d=True)
    words = [(float(w[0]), float(w[1])) for w in r.words_out]
    if not words:
        note = "not measured (no word timings; speech not confirmed)"
        r.info["voice_dynamics"] = note
        r.notices.append(f"voice dynamics: {note}")
        return
    r.info["voice_dynamics"] = speech_dynamics(x, sr, words) | {
        "note": "informational; timed speech phrases only, between-phrase pauses excluded"
    }


def harshness_check(r: QARun, wav: Path) -> None:
    """The tone gates: the finished voice (work/voice_bus.wav, the voice chain's output before any music bed or SFX)
    against its source (work/voice_edit.wav), on speech frames (``audiolab.tone_ratios``):

    - ``harshness``: at most ``qa.max_harshness`` dB brighter (energy above 5 kHz relative to the whole band); more than
      2.5 dB darker is a notice ("may sound dull"), never a failure;
    - ``lowmid``: the 150-400 Hz share within ``qa.max_lowmid`` dB of the source's, either way (warmth not mud, not thin);
    - ``boom``: the share under 150 Hz at or under ``qa.max_boom`` dB, or not over the source's + 1 dB (a boomy source
      the chain did not make boomier passes).

    The voice bus, not the delivered mix: a music bed under the voice adds its own highs and lows, which say nothing
    about how the voice was treated. The delivered audio's ratios (after any intro) are recorded as information
    (``info.tone.mix``). Every number and delta goes to ``info.tone`` (``info.harshness`` keeps the harshness numbers);
    with no spliced voice, no voice bus or too little speech they are recorded as not checked."""
    import soundfile as sf  # noqa: PLC0415

    voice, bus = r.ctx.w("voice_edit.wav"), r.ctx.w("voice_bus.wav")
    if not voice.exists() or not bus.exists():
        r.info["harshness"] = r.info["tone"] = f"not checked (no {'spliced voice' if not voice.exists() else 'voice bus'})"
        return
    x, sr = sf.read(str(voice), dtype="float32", always_2d=True)
    b, srb = sf.read(str(bus), dtype="float32", always_2d=True)
    src, out = tone_ratios(x, sr), tone_ratios(b, srb)
    if src["hf_ratio"] is None or out["hf_ratio"] is None:
        r.info["harshness"] = r.info["tone"] = "not checked (too little speech)"
        return
    delta = {k: round(out[k] - src[k], 2) for k in src if out[k] is not None and src[k] is not None}
    lim = {k: float(r.Q.get(k, d)) for k, d in (("max_harshness", 1.0), ("max_lowmid", 3.0), ("max_boom", -6.0))}
    r.info["tone"] = {"source": src, "voice": out, "delta": delta, "limits": lim}
    skip = audio_offset_skip(r.master_json, r.fps) if r.ctx.w("edl.json").exists() else 0.0
    if not isinstance(skip, str):
        y, sr2 = sf.read(str(wav), dtype="float32", always_2d=True)
        mix = tone_ratios(y[int(round(skip * sr2)) :], sr2)
        r.info["tone"]["mix"] = mix | {"note": "delivered audio, music and SFX included: information only"}
    r.info["harshness"] = {
        "source_hf_ratio": src["hf_ratio"],
        "voice_hf_ratio": out["hf_ratio"],
        "delta_db": delta["hf_ratio"],
        "max_db": lim["max_harshness"],
    }
    r.gates["harshness"] = delta["hf_ratio"] <= lim["max_harshness"]
    if delta["hf_ratio"] < DULL_BELOW:
        r.notices.append(
            f"harshness: the voice may sound dull ({delta['hf_ratio']:+.1f} dB above 5 kHz against its source); if it "
            "does, set audio.deesser = false or add a gentle bell around 6 kHz with audio.eq"
        )
    if "lowmid_ratio" in delta:
        r.gates["lowmid"] = abs(delta["lowmid_ratio"]) <= lim["max_lowmid"]
    if out["sub150_ratio"] is not None:
        r.gates["boom"] = out["sub150_ratio"] <= lim["max_boom"] or delta.get("sub150_ratio", 99.0) <= BOOM_SOURCE_RISE


def sound_gates(r: QARun) -> None:
    ctx, Q = r.ctx, r.Q
    wav = ctx.w("qa_audio.wav")
    run(["ffmpeg", "-v", "error", "-y", "-i", r.master, "-map", "0:a:0", "-c:a", "pcm_f32le", wav])
    ow = r.words_out
    m = measure(wav, [(w[0], w[1]) for w in ow] or None)
    audio_offset_check(r, wav)
    harshness_check(r, wav)
    voice_dynamics_info(r)
    wav.unlink()
    target = float(ctx.p("audio.target_lufs"))
    r.info["loudness"] = {k: m.get(k) for k in ("I", "TP", "LRA", "crest", "crest_med", "floor_pause", "clipped")} | {
        "target": target
    }
    r.gates["loudness"] = abs(m["I"] - target) <= float(Q["loudness_tolerance"])
    r.gates["true_peak"] = m["TP"] <= float(Q["max_true_peak"])
    r.gates["no_clipping"] = m["clipped"] == 0
    if ctx.p("audio.chain") == "voice":  # the voice dynamics gates, on the delivered AAC
        aj = r.art("work/audio.json", "audio", {})
        share = aj.get("limiter_share")
        vf = aj.get("voice_floor_in_master")
        if vf is not None:  # music or ambience beds fill the pauses by design: the voice's own floor is gated
            r.info["loudness"]["floor_pause_master"] = m.get("floor_pause")
            m = {**m, "floor_pause": vf}
            r.info["loudness"]["floor_pause"] = vf
        r.gates |= dynamics_gates(m, share, float(Q["min_crest"]), float(Q["max_limiter_share"]), float(Q["max_pause_floor"]))
        r.info["loudness"] |= {
            "crest999": m.get("crest999"),
            "limiter_share": "not measured (work/audio.json has no limiter_share)" if share is None else share,
        }
        if m.get("floor_pause") is None:
            r.info["loudness"]["floor_pause"] = "not measured (no words in pauses)"
        if aj.get("pause_floor"):
            r.info["loudness"]["pause_floor_note"] = aj["pause_floor"]


# ------------------------------------------------------------------------------------------------ picture detectors


def flat_frame_indices(frames: np.ndarray, max_std: float = 1.5, max_range: float = 5.0) -> list[int]:
    """Indices of blank/near-uniform RGB or gray frames at a small QA proxy size."""
    if frames.size == 0:
        return []
    flat = frames.reshape(len(frames), -1).astype(np.float32)
    spread = np.percentile(flat, 99, axis=1) - np.percentile(flat, 1, axis=1)
    return np.flatnonzero((flat.std(axis=1) <= max_std) & (spread <= max_range)).astype(int).tolist()


def soft_edge_metric(frames: np.ndarray, boundary: int, radius: int) -> dict:
    """Difference spike at one insert boundary; a dissolve spreads change across its neighbourhood."""
    lo, hi = max(0, boundary - radius), min(len(frames), boundary + radius)
    sample = frames[lo:hi].astype(np.float32)
    diffs = np.mean(np.abs(np.diff(sample, axis=0)), axis=tuple(range(1, sample.ndim))) if len(sample) > 1 else np.array([])
    k = boundary - lo - 1
    at = float(diffs[k]) if 0 <= k < len(diffs) else math.inf
    nearby = np.delete(diffs, k) if 0 <= k < len(diffs) else diffs
    baseline = float(np.median(nearby)) if nearby.size else 0.0
    spread = int(np.count_nonzero(diffs >= max(6.0, at * 0.45))) if math.isfinite(at) else 0
    hard = not math.isfinite(at) or (at > max(12.0, baseline * 2.5 + 2.0) and spread < 2)
    return {"frame": boundary, "difference": round(at, 3), "nearby_median": round(baseline, 3), "hard": hard}


def _qa_gray_frames(path: Path, width: int = 96) -> np.ndarray:
    """Decode one small gray frame per master frame for blank and insert-edge gates."""
    v = video_stream(probe(path)) or {}
    sw, sh = int(v.get("width") or 0), int(v.get("height") or 0)
    if not sw or not sh:
        return np.empty((0, 0, 0), np.uint8)
    height = max(2, round(sh * width / sw / 2) * 2)
    raw = run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"scale={width}:{height}:flags=area,format=gray",
            "-f",
            "rawvideo",
            "-",
        ],
        capture_output=True,
    ).stdout
    n = len(raw) // (width * height)
    return np.frombuffer(raw[: n * width * height], np.uint8).reshape(n, height, width)


def insert_picture_gates(r: QARun, frames: np.ndarray) -> None:
    edges = list(r.master_json.get("insert_edges") or [])
    # the edit's own fade-up from / fade-down to black (edl fade_in_s / fade_out_s) is asked for: not a blank frame
    off = round(master_offset_s(r.edl, r.master_json) * r.fps)
    runtime_frames = round(float(r.edl.get("runtime") or 0.0) * r.fps)
    fade_in = math.ceil(float(r.edl.get("fade_in_s") or 0.0) * r.fps)
    fade_out = math.ceil(float(r.edl.get("fade_out_s") or 0.0) * r.fps)
    faded = set(range(off, off + fade_in)) | set(range(off + runtime_frames - fade_out, off + runtime_frames))
    blank = [i for i in flat_frame_indices(frames) if i not in faded]
    boundaries = [int(e["frame"]) for e in edges]
    near = [i for i in blank if any(abs(i - b) <= round(0.5 * r.fps) for b in boundaries)]
    r.gates["no_blank_frames"] = not blank
    r.info["blank_frames"] = {
        "count": len(blank),
        "first": [{"frame": i, "time": round(i / r.fps, 3)} for i in blank[:20]],
        "near_insert": near[:20],
    }
    if not edges:
        return
    requested_hard = float(r.master_json.get("bumper_transition_s") or 0.0) <= 0
    measured = [soft_edge_metric(frames, int(e["frame"]), max(3, int(e.get("transition_frames") or 2))) for e in edges]
    r.gates["soft_insert_edges"] = requested_hard or all(not m["hard"] and not e.get("hard") for m, e in zip(measured, edges))
    r.info["insert_edges"] = {"requested_hard": requested_hard, "measured": measured}


def picture_detector_gates(r: QARun) -> None:
    Q = r.Q
    vf = f"scale=320:-2,blackdetect=d={max(0.1, float(Q['max_black'])):.2f}:pix_th=0.06"
    if float(Q["max_freeze"]) > 0:
        vf += f",freezedetect=n=0.002:d={float(Q['max_freeze']):.2f}"
    e = detect_runs(r.master, vf)
    blacks = [(float(x), float(y)) for x, y in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", e)]
    r.info["black_runs"] = blacks
    r.gates["no_black"] = all(b0 > r.duration - 3 for b0, _ in blacks)
    if float(Q["max_freeze"]) > 0:
        fr = [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", e)]
        r.info["freeze_starts"] = fr
        r.gates["no_freeze"] = not fr
    insert_picture_gates(r, _qa_gray_frames(r.master))


# ------------------------------------------------------------------------------------------------ lip sync on full-frame presenter shots

LIP_SYNC_TOLERANCE_MS = 67  # two frames at 30 fps
LIP_SYNC_MIN_WINDOW_S = 6.0
LIP_SYNC_MAX_WINDOW_S = 12.0
LIP_SYNC_MAX_WINDOWS = 6


def edl_presenter_appearances(edl: dict, analysis: dict, fps: float) -> list[dict]:
    """Full-frame presenter bodies for a single-picture edit, derived from kept main-rush pieces and its face track."""
    track = ((analysis or {}).get("rushes") or {}).get("main") or {}
    faces = track.get("faces") or []
    if not track.get("face_engine") or not faces:
        return []
    bodies: list[list[int]] = []
    for piece in from_dicts(edl.get("pieces") or [], fps):
        if piece.rush != "main" or piece.frames <= 0:
            continue
        inside = [sample for sample in faces if piece.src0 <= float(sample.get("t", -1e30)) < piece.src1]
        if not inside:
            inside = [min(faces, key=lambda sample: abs(float(sample.get("t", -1e30)) - (piece.src0 + piece.src1) / 2))]
        if not any(sample.get("box") is not None for sample in inside):
            continue
        if bodies and bodies[-1][1] == piece.f0:
            bodies[-1][1] = piece.f1
        else:
            bodies.append([piece.f0, piece.f1])
    return [{"body": body} for body in bodies]


def lip_sync_ranges(layout: dict, fps: float, master_head_s: float) -> list[tuple[float, float]]:
    """Up to six >=6 s full-frame layout bodies, in master time, each capped at 12 s around its centre."""
    out = []
    for appearance in layout.get("appearances") or []:
        f0, f1 = (appearance.get("body") or (appearance.get("f0"), appearance.get("f1")))[:2]
        if f0 is None or f1 is None:
            continue
        duration = (int(f1) - int(f0)) / fps
        if duration + 1e-9 < LIP_SYNC_MIN_WINDOW_S:
            continue
        window = min(LIP_SYNC_MAX_WINDOW_S, duration)
        start = int(f0) / fps + (duration - window) / 2 + master_head_s
        out.append((start, window))
        if len(out) >= LIP_SYNC_MAX_WINDOWS:
            break
    return out


def lip_sync_gate(r: QARun) -> None:
    """Probe the master's full-frame camera appearances; skip when no suitable face shot or landmarker exists."""
    layout = r.art("work/layout.json", "layout", {}) or {}
    picture = r.art("work/picture.json", "picture", {}) or {}
    if not layout.get("appearances") and picture.get("layout") == "single":
        analysis = r.art("work/analysis.json", "analysis", {}) or {}
        layout = {**layout, "appearances": edl_presenter_appearances(r.edl, analysis, r.fps)}
    ranges = lip_sync_ranges(layout, r.fps, master_offset_s(r.edl, r.master_json))
    if not ranges:
        r.info["lip_sync"] = "not checked (no full-frame presenter shot at least 6 s long)"
        return
    from ..models import model_path  # noqa: PLC0415
    from ..sync_probe import LANDMARKER_MODEL, NATURAL_LEAD_MS, measure, measurement_summary  # noqa: PLC0415

    try:
        landmarker = model_path(LANDMARKER_MODEL)
    except RushesError as e:
        r.info["lip_sync"] = f"not checked ({e.message}; {e.fix})"
        return
    try:
        result = measure(r.master, landmarker=landmarker, ranges=ranges, allow_fallback=False)
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
        r.info["lip_sync"] = f"not checked (face-landmarker probe unavailable: {e})"
        return
    summary = measurement_summary(result)
    need = min(2, len(ranges))
    confident = (
        result.get("lag_ms") is not None
        and int(result.get("used") or 0) >= need
        and result.get("spread_frames") is not None
        and float(result["spread_frames"]) <= 2
    )
    if not confident:
        r.info["lip_sync"] = summary | {"status": "not checked", "reason": "no confident face/voice lag"}
        return
    lag = float(result["lag_ms"])
    delta = lag - NATURAL_LEAD_MS
    ok = abs(delta) <= LIP_SYNC_TOLERANCE_MS
    info = summary | {
        "value_ms": lag,
        "target_ms": NATURAL_LEAD_MS,
        "difference_ms": round(delta),
        "tolerance_ms": LIP_SYNC_TOLERANCE_MS,
    }
    r.gates["lip_sync"] = ok
    if not ok:
        ing = r.art("work/ingest.json", "ingest", {}) or {}
        role = "cam" if ing.get("cam") else "main"
        current = video_delay_ms(ing, role)
        residual_frames = round(delta * r.fps / 1000.0)
        suggested = round(current + residual_frames * 1000.0 / r.fps)
        setting = f"rushes.{role}.video_delay_ms = {suggested}"
        info["suggested_override"] = setting
        log(
            f"qa: lip_sync failed: master jaw/voice lag {lag:+g} ms, expected {NATURAL_LEAD_MS:+d} +/- "
            f"{LIP_SYNC_TOLERANCE_MS} ms; try {setting} and re-render"
        )
    r.info["lip_sync"] = info


def _screen_sample(path: Path, t: float, width: int = 960):  # noqa: ANN202
    """A small RGB master frame for screen-only QA, or None when this sample cannot be decoded."""
    from PIL import Image  # noqa: PLC0415

    try:
        v = video_stream(probe(path)) or {}
        sw, sh = int(v.get("width") or 0), int(v.get("height") or 0)
        if not sw or not sh:
            return None
        w, h = min(width, sw), max(2, round(sh * min(width, sw) / sw / 2) * 2)
        raw = run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{max(0.0, t):.6f}",
                "-i",
                path,
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                f"scale={w}:{h}:flags=area",
                "-frames:v",
                "1",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "-",
            ],
            capture_output=True,
        ).stdout
        return Image.frombytes("RGB", (w, h), raw) if len(raw) == w * h * 3 else None
    except Exception:  # noqa: BLE001 - record unmeasured evidence rather than crashing on one sample
        return None


def _normal_ocr_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).casefold())


def caption_ocr_matches(intended: str, got: str) -> bool | None:
    """Does OCR of a card agree with its intended text? True when the intended characters appear in reading order
    (stray marks from the plate's edge allowed) or nearly so (one misread glyph in ten); None when OCR read nothing
    (an unreadable stylised face: contrast alone decides); False for different text (the garbled "24 -7" class)."""
    a, b = _normal_ocr_text(intended), _normal_ocr_text(got)
    if not b:
        return None
    if not a:
        return False
    if a in b:
        return True
    import difflib  # noqa: PLC0415

    best = max(
        (difflib.SequenceMatcher(None, a, b[i : i + len(a)]).ratio() for i in range(max(1, len(b) - len(a) + 1))),
        default=0.0,
    )
    return best >= 0.9 and len(b) <= 2 * len(a) + 6


def caption_contrast_ratio(rgb: np.ndarray) -> float:
    """Robust WCAG-like light/dark ratio inside a tight caption box (glyphs against its opaque plate)."""
    if rgb.size == 0:
        return 0.0
    x = rgb.astype(np.float32) / 255.0
    x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    lum = x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722
    dark, light = np.percentile(lum, (10, 99))
    return float((light + 0.05) / (dark + 0.05))


def caption_plate_crop(image):  # noqa: ANN001, ANN202
    """Tight crop of the opaque dark plate, excluding busy-screen text inside the conservative placement box."""
    from scipy import ndimage as ndi  # noqa: PLC0415

    rgb = np.asarray(image.convert("RGB"))
    if rgb.size == 0:
        return image
    mask = rgb.astype(np.float32).mean(axis=2) < 70
    labels, count = ndi.label(mask)
    if count <= 0:
        return image
    ids, sizes = np.unique(labels[labels > 0], return_counts=True)
    chosen = int(ids[int(np.argmax(sizes))])
    yy, xx = np.where(labels == chosen)
    if len(xx) < max(4, round(rgb.shape[0] * rgb.shape[1] * 0.05)):
        return image
    return image.crop((int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1))


@functools.lru_cache(maxsize=1)
def _rapidocr_engine():  # noqa: ANN202
    try:
        from rapidocr import RapidOCR  # noqa: PLC0415

        return RapidOCR()
    except (ImportError, RuntimeError):
        return None


def caption_ocr_text(image) -> tuple[str, str | None]:  # noqa: ANN001
    """OCR text and engine, or ``("", None)`` when neither optional OCR backend is available."""
    engine = _rapidocr_engine()
    if engine is not None:
        try:
            result = engine(np.asarray(image.convert("RGB")))
            if hasattr(result, "txts"):
                texts = result.txts or []
                if texts:
                    return " ".join(str(x) for x in texts), "rapidocr"
            else:
                rows = result[0] if isinstance(result, tuple) else result
                texts = [str(row[1]) for row in rows or [] if len(row) > 1]
                if texts:
                    return " ".join(texts), "rapidocr"
        except Exception:  # noqa: BLE001 - fall through to the other optional backend
            pass
    boxes, backend = ocr_boxes(image)
    if backend == "tesseract":
        return " ".join(str(b.get("text") or "") for b in boxes), backend
    return "", None


def captions_render_gate(r: QARun, captions: dict) -> None:
    """Sample every emphasis card's opaque hold: measured contrast always; intended OCR when an extra is available."""
    if captions.get("mode") != "emphasis" or not captions.get("cues"):
        return
    cues = captions.get("cues") or []
    placed = (captions.get("placement") or {}).get("cues") or []
    offset = master_offset_s(r.edl, r.master_json)
    minimum = float(r.Q.get("caption_min_contrast", 4.5))
    checks = []
    for k, cue in enumerate(cues):
        if k >= len(placed) or not placed[k].get("box"):
            checks.append({"text": cue.get("text"), "pass": False, "problem": "no rendered card region"})
            continue
        t0, t1 = float(cue["t0"]), float(cue["t1"])
        frame = _screen_sample(r.master, offset + (t0 + t1) / 2)
        if frame is None:
            checks.append({"text": cue.get("text"), "pass": False, "problem": "hold frame did not decode"})
            continue
        x, y, w, h = (float(v) for v in placed[k]["box"])
        crop = frame.crop(
            (
                max(0, round(x * frame.width)),
                max(0, round(y * frame.height)),
                min(frame.width, round((x + w) * frame.width)),
                min(frame.height, round((y + h) * frame.height)),
            )
        )
        ocr_crop = caption_plate_crop(crop)
        ratio = caption_contrast_ratio(np.asarray(ocr_crop.convert("RGB")))
        if 0 < ocr_crop.height < 96:
            from PIL import Image  # noqa: PLC0415

            ocr_crop = ocr_crop.resize((max(1, round(ocr_crop.width * 96 / ocr_crop.height)), 96), Image.Resampling.LANCZOS)
        got, engine = caption_ocr_text(ocr_crop)
        agree = caption_ocr_matches(str(cue.get("text") or ""), got) if engine is not None else None
        matched = agree is not False
        checks.append(
            {
                "text": cue.get("text"),
                "time": round(offset + (t0 + t1) / 2, 3),
                "contrast": round(ratio, 2),
                "minimum": minimum,
                "ocr": {"engine": engine or "skipped (OCR extra not installed)", "text": got, "match": agree},
                "pass": ratio >= minimum and matched,
            }
        )
    r.gates["captions_render"] = bool(checks) and all(c["pass"] for c in checks)
    r.info["captions_render"] = checks


def screen_master_gates(r: QARun) -> None:
    """Gate rendered screen readability and remaining browser/OS chrome on sampled screen segments."""
    doc = r.art("work/screen.json", "screen", None)
    if not doc or not doc.get("enabled") or not doc.get("segments"):
        return
    spans = doc.get("segments") or []
    picks = np.linspace(0, len(spans) - 1, min(7, len(spans))).round().astype(int)
    times = [((int(spans[i]["f0"]) + int(spans[i]["f1"]) - 1) / 2) / r.fps for i in sorted(set(picks))]
    frames = [f for t in times if (f := _screen_sample(r.master, t)) is not None]
    box_sets = []
    for frame in frames:
        boxes, _engine = ocr_boxes(frame)
        box_sets.append(boxes)
    gates, info = frame_gates(frames, box_sets)
    r.gates.update(gates)
    r.info["screen"] = info | {
        "content_rect": doc.get("content_rect"),
        "crop_chrome": bool(doc.get("crop_chrome")),
    }


# ------------------------------------------------------------------------------------------------ edit, scan, text


def caption_timing_gate(ctx: Ctx, fps: float, runtime: float | None = None) -> tuple[bool, dict]:
    """``caption_timing``: every cue in ``work/captions.json`` within ``captions.min_duration``..``max_duration``
    (shorter only when flagged ``short``), at least ``captions.min_gap_frames`` frames after the previous one, at most
    ``captions.max_cps`` unless flagged ``fast``, at most ``captions.max_late`` after its first word, and inside the
    edit's ``runtime``. Lists ``info.caption_fast``, ``caption_late``, ``caption_short`` and ``caption_fast_share``
    (flagged fast cues over all cues; informational)."""
    p = lambda k, d: ctx.p(f"captions.{k}", d)  # noqa: E731
    path = ctx.w("captions.json")
    cues = ((read_artifact(path, "captions") or {}).get("cues") or []) if path.exists() else []
    fps = float(fps or 30.0)
    max_cps = float(p("max_cps", 17.0))
    gap_s = int(p("min_gap_frames", 2)) / fps
    errs = caption_timing(
        cues,
        float(p("min_duration", 0.83)),
        float(p("max_duration", 7.0)),
        max_cps,
        gap_s,
        max_late=float(p("max_late", 0.25)),
        runtime=runtime,
        frame_s=1 / fps,
        min_flash_s=MIN_FLASH_S,
    )
    flagged = lambda f: [c for c in cues if f in (c.get("flags") or [])]  # noqa: E731
    cps = lambda c: round(len(str(c["text"]).replace("\n", " ")) / max(c["t1"] - c["t0"], 1e-3), 1)  # noqa: E731
    info = {
        "caption_timing": errs[:20],
        "caption_fast": [{"t0": c["t0"], "cps": cps(c)} for c in flagged("fast")][:20],
        "caption_late": [{"t0": c["t0"], "late_s": round(c["t0"] - c.get("word_t0", c["t0"]), 3)} for c in flagged("late")][:20],
        "caption_short": [{"t0": c["t0"], "dur": round(c["t1"] - c["t0"], 3)} for c in flagged("short")][:20],
        "caption_fast_share": round(len(flagged("fast")) / len(cues), 3) if cues else 0.0,
        "caption_fast_count": len(flagged("fast")),
        "caption_rows": [  # cues wrapped past lines + 1 rows: phrases too close to show apart (captions stage)
            {"t0": c["t0"], "rows": str(c["text"]).count("\n") + 1}
            for c in cues
            if str(c["text"]).count("\n") + 1 > int(p("lines", 1)) + 1
        ][:20],
    }
    return not errs, info


def caption_fast_notice(info: dict, max_cps: float) -> str | None:
    """The plain-language warning for cues flagged ``fast`` (``caption_timing_gate`` info), or None."""
    n = int(info.get("caption_fast_count") or 0)
    if not n:
        return None
    first = info["caption_fast"][0]["t0"]
    return (
        f"captions: {n} caption{'s' if n > 1 else ''} (first at {first:.1f}s) {'are' if n > 1 else 'is'} on screen for "
        f"less time than it takes to read at {max_cps:g} characters a second, because the speech there is faster than "
        "that. They stay in sync with the voice instead of falling behind; tighten the wording or slow that part down "
        "if it matters."
    )


def caption_rows_notice(info: dict, lines: int) -> str | None:
    """The plain-language note for cues that wrap past ``lines + 1`` rows (``caption_timing_gate`` info), or None."""
    rows = info.get("caption_rows") or []
    if not rows:
        return None
    where = ", ".join(f"{c['t0']:.1f}s ({c['rows']} rows)" for c in rows[:5])
    return (
        f"caption_rows: {len(rows)} caption{'s' if len(rows) > 1 else ''} wrap past {lines + 1} rows at {where}: the "
        "words there come too close together to show as separate captions. Check they still fit the frame."
    )


def edit_gates(r: QARun) -> None:
    ctx, Q, ow = r.ctx, r.Q, r.words_out
    W, H = r.size
    intro = r.edl.get("intro") or {}
    sting = (float(intro["at"]), float(intro["at"]) + float(intro["duration"])) if intro.get("place") == "after_hook" else None
    pauses = []
    for a_, b in zip(ow, ow[1:]):
        gap = float(b[0]) - float(a_[1])
        if sting:
            gap -= max(0.0, min(float(b[0]), sting[1]) - max(float(a_[1]), sting[0]))
        if gap > float(Q["max_pause"]):
            pauses.append(round(gap, 2))
    r.info["long_pauses"] = pauses[:20]
    r.gates["pauses"] = not pauses
    for name, plat in ctx.profile.platforms.items():
        if (plat.get("aspect") == "9:16") == (H > W) and plat.get("max_duration_s"):
            r.gates[f"platform_{name}"] = r.duration <= float(plat["max_duration_s"])
    r.gates["edl_valid"] = not r.edl.get("reject")
    scan = r.art("work/scan.json", "scan", {"review": []})
    r.gates["scan_clean"] = not scan.get("review")
    if scan.get("redacted"):  # on-screen hits the render blurred: listed with what they were, masked, never the text
        r.info["redactions"] = scan["redacted"][:50]
    cj = r.art("work/captions.json", "captions", {"lint": []})
    r.info["caption_lint"] = cj.get("lint", [])[:20]
    r.info["caption_placement_warnings"] = (cj.get("placement") or {}).get("warnings", [])[:20]
    r.gates["captions"] = len(cj.get("lint", [])) <= max(2, cj.get("chunks", 0) // 20)
    captions_render_gate(r, cj)
    ok, tinfo = caption_timing_gate(ctx, r.fps, float(r.edl.get("runtime") or 0.0) or None)
    r.info.update(tinfo)
    r.gates["caption_timing"] = ok
    if note := caption_fast_notice(tinfo, float(ctx.p("captions.max_cps", 17.0))):
        r.notices.append(note)  # a warning, never a failure: the speech itself outruns the reading speed
    if note := caption_rows_notice(tinfo, int(ctx.p("captions.lines", 1))):
        r.notices.append(note)
    text = " ".join(w[2] for w in ow)
    hard, soft = lint_text(text, ctx.p("lint.banned") or [], ctx.p("lint.soft") or [])
    r.info["lint_hard"], r.info["lint_soft"] = hard, soft
    r.gates["lint"] = not hard


def edges_gates(r: QARun) -> None:
    """``edges_clean`` (PACE, findings 52 and 53): the video neither starts inside the first word nor ends on the last
    (``rushes.edges.edges_gate``). Only for a words-engine edit that recorded its edges (``work/edl.json`` ``edges``)."""
    ctx, edl = r.ctx, r.edl
    voice = ctx.w("voice.wav")
    if not edl.get("edges") or not voice.exists():
        return
    bus_p = ctx.w("voice_bus.wav")
    bus = trimlib.envelope_file(bus_p, edgelib.HOP) if bus_p.exists() else None
    pad = float(edl.get("lead_pad_s") or 0.0)  # the render's own held first picture is not a bumper
    head = float(edl.get("master_offset_s") or pad)  # a joined intro also gives the first word real lead room
    tpad = float(edl.get("tail_pad_s") or 0.0)  # the held last picture is not a bumper either
    sting = int(r.master_json.get("timeline_intro_frames") or 0)  # an after-hook sting is inside the edit, not a bumper
    bumpers = int(r.master_json.get("bumper_frames") or 0) - round(pad * r.fps) - round(tpad * r.fps) - sting
    black_ok = None
    if bumpers <= 0:  # an intro joined in front is not the edit's own start
        e = stderr_of(
            [
                "ffmpeg",
                "-hide_banner",
                "-t",
                "0.4",
                "-i",
                r.master,
                "-vf",
                "scale=320:-2,blackdetect=d=0.1:pix_th=0.06",
                "-an",
                "-f",
                "null",
                "-",
            ]
        )
        black_ok = not [x for x in re.findall(r"black_start:([\d.]+)", e) if float(x) < 0.2]
        if edl.get("edges", {}).get("needs_fade_in") and float(edl.get("fade_in_s") or 0.0) > 0:
            black_ok = True  # the planned few-frame fallback is an intentional soft opening, not an accidental black edge
    hold_ok = None
    if pad > 0:  # what the render really joined in front, not what the cut planned
        hold_ok = int(r.master_json.get("intro_frames") or 0) == round(pad * r.fps)
    tail_hold_ok = None
    if tpad > 0:
        tail_hold_ok = int(r.master_json.get("tail_pad_frames") or 0) == round(tpad * r.fps)
    ow = r.words_out
    runtime = float(edl.get("runtime") or r.duration)
    ok, info = edgelib.edges_gate(
        edl,
        trimlib.envelope_file(voice, edgelib.HOP),
        min_tail_s=float(r.Q.get("min_tail_s", 0.3)),
        master_s=runtime + tpad,
        last_word_out_s=float(ow[-1][1]) if ow else runtime,
        bus_env=None if bumpers > 0 else bus,
        black_ok=black_ok,
        lead_pad_s=head,
        hold_ok=hold_ok,
        tail_pad_s=tpad,
        tail_hold_ok=tail_hold_ok,
        min_lead_s=float(r.Q.get("min_lead_s", edgelib.MIN_START_LEAD)),
    )
    r.info["edges"] = info
    if info["start"].get("unconfirmed_open"):
        r.notices.append(
            "edges_clean: the voice is already sounding at the first frame of the recording, so the first word may be cut "
            "(not a failure: a whole word looks the same). If it is whole, say so with edits.json keep: [0]; if the take "
            "should start earlier, record a beat of quiet before the first word"
        )
    r.gates["edges_clean"] = ok


# ------------------------------------------------------------------------------------------------ picture layer


@dataclass(frozen=True)
class StageGates:
    """A picture stage's own gates: ``<module>.<fn>(doc, *args(Q))`` on ``work/<artifact>.json`` when the stage wrote it."""

    artifact: str
    module: str
    fn: str
    args: Callable[[dict], tuple] = lambda Q: ()


PICTURE_LAYER_GATES: list[StageGates] = [
    StageGates(
        "matte", "rushes.stages.matte", "matte_gates", lambda Q: (float(Q["matte_stability"]), float(Q["matte_min_area"]))
    ),
    StageGates("skin", "rushes.stages.skin", "skin_gates"),
    StageGates("bokeh", "rushes.stages.bokeh", "bokeh_gates"),
    StageGates("camoverlay", "rushes.stages.camoverlay", "camoverlay_gates"),
    StageGates("moves", "rushes.stages.moves", "moves_gates"),  # jitter, softness, jump-cut framing (PF1)
]


def picture_layer_gates(ctx: Ctx, Q: dict) -> tuple[Gates, dict]:
    """Each picture stage's gate function on its artifact (no artifact: the stage did not run, no gates). An artifact
    whose stage module is not installed is recorded as not checked under ``info.picture_gates``."""
    g: Gates = {}
    info: dict = {}
    for e in PICTURE_LAYER_GATES:
        f = ctx.w(f"{e.artifact}.json")
        if not f.exists():
            continue
        try:
            fn = getattr(importlib.import_module(e.module), e.fn)
        except (ImportError, AttributeError) as err:
            info.setdefault("picture_gates", {})[e.artifact] = f"not checked ({e.module}.{e.fn} unavailable: {err})"
            continue
        doc = read_artifact(f, e.artifact) if e.artifact in artifact_names() else json.loads(f.read_text())
        if e.artifact == "moves":  # a cut inside a presenter card is covered only by camoverlay's card dissolve
            cam = ctx.w("camoverlay.json")
            doc = {**doc, "_camoverlay": json.loads(cam.read_text()) if cam.exists() else {}}
        sg, sinfo = fn(doc, *e.args(Q))
        g.update(sg)
        info.update(sinfo)
    return g, info


def picture_layer_family(r: QARun) -> None:
    g, info = picture_layer_gates(r.ctx, r.Q)
    r.gates.update(g)
    r.info.update(info)


# ------------------------------------------------------------------------------------------------ notices

# Stages that report notices (never failures) from their artifact: ``<module>.<fn>(doc) -> list[str]``.
# skin and bokeh: on but nothing processed (their gates then have nothing to check, so say it here).
NOTICE_SOURCES: list[StageGates] = [
    StageGates("camoverlay", "rushes.stages.camoverlay", "notices"),
    StageGates("skin", "rushes.stages.skin", "notices"),
    StageGates("bokeh", "rushes.stages.bokeh", "notices"),
    StageGates("moves", "rushes.stages.moves", "notices"),
    StageGates("layout", "rushes.stages.layout", "notices"),
]


def notice_family(r: QARun) -> None:
    for e in NOTICE_SOURCES:
        f = r.ctx.w(f"{e.artifact}.json")
        if not f.exists():
            continue
        fn = getattr(importlib.import_module(e.module), e.fn)
        r.notices += fn(read_artifact(f, e.artifact), *e.args(r.Q))
    for n in r.notices:
        log(f"qa: notice: {n}")


def master_records(ctx: Ctx, state: dict) -> dict:
    """The stage records qa reports on: qa's own and those of the stages it depends on (ADR 0020), in stage order.
    In a DAG run a derivative (thumbnails, package) may finish before qa; it never enters out/qa.json, so the file is
    the same whichever stages happened to finish first, and the same as in a serial run."""
    from ..pipeline import stage_graph  # noqa: PLC0415
    from ..sched import ancestors  # noqa: PLC0415

    g = stage_graph(ctx.profile, load_stages())
    drop = set(g) - ancestors(g, "qa") - {"qa"}  # a record of a stage outside the graph (a plugin's) stays
    recs = state.get("stages") or {}
    order = [*STAGE_NAMES, *(n for n in recs if n not in STAGE_NAMES)]
    return {n: recs[n] for n in order if n in recs and n not in drop}


def engine_notice_family(r: QARun) -> None:
    """Notices engines recorded in the stage records (``state.json`` ``stages.<name>.notices``, e.g. ``remote_busy``:
    a busy remote worker made a stage run on this machine): each message under ``notices`` (``<stage>: ...``) and the
    full records under ``info.engine_notices``. Never a failure."""
    found = []
    for name, rec in master_records(r.ctx, load_state(r.ctx)).items():
        for n in rec.get("notices") or []:
            if isinstance(n, dict) and n.get("message"):
                found.append({"stage": name, **n})
                r.notices.append(f"{name}: {n['message']}")
                log(f"qa: notice: {name}: {n['message']}")
    if found:
        r.info["engine_notices"] = found


# ------------------------------------------------------------------------------------------------ overlays

Box = tuple[float, float, float, float]
EPS_AREA = 1e-6  # boxes touching at an edge do not overlap
EPS_EDGE = 1e-6


def _box(b: dict | list | tuple) -> Box:
    if isinstance(b, dict):
        return float(b["x"]), float(b["y"]), float(b["w"]), float(b["h"])
    x, y, w, h = (float(v) for v in b)
    return x, y, w, h


def _inter(a: Box, b: Box) -> float:
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def _full_frame(b: Box) -> bool:
    return b[2] >= 1 - 1e-3 and b[3] >= 1 - 1e-3


def safe_zone(W: int, H: int, margin: float, platforms: list[dict]) -> Box:
    """``(x0, y0, x1, y1)`` an overlay must stay inside: ``margin`` of the frame on every side and, on a vertical master,
    clear of each vertical platform's UI bands (``safe_bottom_px`` / ``safe_right_px``, stated at 1080x1920)."""
    x0, y0, x1, y1 = margin, margin, 1 - margin, 1 - margin
    if H > W:
        for p in platforms:
            if p.get("aspect") != "9:16":
                continue
            if p.get("safe_bottom_px"):
                y1 = min(y1, 1 - float(p["safe_bottom_px"]) / 1920)
            if p.get("safe_right_px"):
                x1 = min(x1, 1 - float(p["safe_right_px"]) / 1080)
    return x0, y0, x1, y1


def overlay_gates(
    overlays: list[dict], cues: list[dict], W: int, H: int, margin: float, platforms: list[dict]
) -> tuple[Gates, dict]:
    """``overlay_captions`` (no caption cue box over an overlay box while both show), ``overlay_overlap`` (no two
    overlays over each other at the same time) and ``overlay_safe`` (every overlay's visible ``content``, or its whole
    box when it registered none, inside ``safe_zone``; a camera card's shadow room may reach the frame edge). A
    ``cutout`` camera (``style`` in the manifest) stands the person on the bottom edge by design, so its bottom keeps no
    margin; it still keeps clear of a vertical platform's bottom UI band, and its other edges keep the margin. Times
    are output seconds, boxes normalised ``(x, y, w, h)``. A full-frame overlay (a picture replacing the base) is
    exempt. No overlays, no gates."""
    ovs = [o for o in overlays if o.get("box") and not _full_frame(_box(o["box"]))]
    if not ovs:
        return {}, {}
    sx0, sy0, sx1, sy1 = safe_zone(W, H, margin, platforms)
    floor = safe_zone(W, H, 0.0, platforms)[3]  # the bottom a cut-out may stand on: the frame edge or the UI band
    unsafe = []
    for o in ovs:
        x, y, w, h = _box(o.get("content") or o["box"])
        bottom = floor if o.get("kind") == "camera" and o.get("style") == "cutout" else sy1
        if x < sx0 - EPS_EDGE or y < sy0 - EPS_EDGE or x + w > sx1 + EPS_EDGE or y + h > bottom + EPS_EDGE:
            unsafe.append(o["id"])
    overlaps = []
    for i, a in enumerate(ovs):
        for b in ovs[i + 1 :]:
            t0, t1 = max(a["out0"], b["out0"]), min(a["out1"], b["out1"])
            if t1 > t0 and _inter(_box(a["box"]), _box(b["box"])) > EPS_AREA:
                overlaps.append({"a": a["id"], "b": b["id"], "t0": round(t0, 3), "t1": round(t1, 3)})
    hits = []
    for c in cues:
        if not c.get("box"):
            continue
        for o in ovs:
            t0, t1 = max(float(c["t0"]), o["out0"]), min(float(c["t1"]), o["out1"])
            if t1 > t0 and _inter(_box(c["box"]), _box(o["box"])) > EPS_AREA:
                hits.append({"overlay": o["id"], "t0": round(t0, 3), "t1": round(t1, 3)})
    g = {"overlay_captions": not hits, "overlay_overlap": not overlaps, "overlay_safe": not unsafe}
    info = {
        "overlays": {
            "count": len(ovs),
            "safe_zone": [round(v, 4) for v in (sx0, sy0, sx1, sy1)],
            "unsafe": unsafe[:50],
            "overlaps": overlaps[:50],
            "caption_hits": hits[:50],
        }
    }
    return g, info


def overlay_detail(frame: np.ndarray, box: dict | list | tuple) -> dict[str, float]:
    """Variance and strong-edge density inside an overlay box, excluding its border.

    Excluding the border is important: a perfectly empty dark card has a strong rectangular outline but no content.
    """
    h, w = frame.shape[:2]
    x, y, bw, bh = _box(box)
    inset_x, inset_y = max(1, round(bw * w * 0.06)), max(1, round(bh * h * 0.08))
    x0, x1 = max(0, round(x * w) + inset_x), min(w, round((x + bw) * w) - inset_x)
    y0, y1 = max(0, round(y * h) + inset_y), min(h, round((y + bh) * h) - inset_y)
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return {"variance": 0.0, "edge_density": 0.0}
    rgb = crop[..., :3].astype(np.float32)
    gray = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    dx = np.abs(np.diff(gray, axis=1)) if gray.shape[1] > 1 else np.zeros((0,), dtype=np.float32)
    dy = np.abs(np.diff(gray, axis=0)) if gray.shape[0] > 1 else np.zeros((0,), dtype=np.float32)
    edges = int(np.count_nonzero(dx >= 18.0)) + int(np.count_nonzero(dy >= 18.0))
    possible = dx.size + dy.size
    return {
        "variance": round(float(np.var(gray)), 3),
        "edge_density": round(edges / max(1, possible), 6),
    }


def overlays_not_blank_gate(
    samples: list[dict], min_variance: float = 20.0, min_edge_density: float = 0.004
) -> tuple[bool, dict, dict]:
    """Measure sampled graphics boxes and return the gate, facts, and one-pass trim instructions."""
    measured, bad, heal = [], [], {}
    for sample in samples:
        detail = overlay_detail(sample["frame"], sample["box"])
        blank = sample.get("visible", True) and detail["variance"] < min_variance and detail["edge_density"] < min_edge_density
        rec = {k: sample[k] for k in ("id", "point", "frame_index") if k in sample} | detail | {"blank": blank}
        measured.append(rec)
        if not blank:
            continue
        bad.append(rec)
        fix = heal.setdefault(sample["id"], {})
        if sample["point"] == "intro":
            fix["head_frames"] = max(int(fix.get("head_frames", 0)), int(sample.get("trim_frames", 3)))
        elif sample["point"] == "outro":
            fix["tail_frames"] = max(int(fix.get("tail_frames", 0)), int(sample.get("trim_frames", 3)))
        else:
            fix["drop"] = True
    return not bad, {"samples": measured, "blank": bad}, heal


def _master_frame(master: Path, at: float) -> np.ndarray:
    p = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{max(0.0, at):.6f}",
            "-i",
            str(master),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    return np.asarray(Image.open(io.BytesIO(p.stdout)).convert("RGB"))


def _overlay_frame(clip: Path, frame_i: int, fps: float) -> np.ndarray:
    """One local RGBA graphics frame; unlike the master, this separates card detail from the picture underneath."""
    p = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{max(0, frame_i) / fps:.6f}",
            "-i",
            str(clip),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    return np.asarray(Image.open(io.BytesIO(p.stdout)).convert("RGBA"))


def _content_present(frame: np.ndarray, min_variance: float, min_edge_density: float) -> bool:
    visible = frame.shape[2] < 4 or float(np.mean(frame[..., 3])) >= 8.0
    detail = overlay_detail(frame, (0.0, 0.0, 1.0, 1.0))
    return visible and (detail["variance"] >= min_variance or detail["edge_density"] >= min_edge_density)


def overlays_not_blank(r: QARun, ovs: list[dict]) -> tuple[bool, dict, dict]:
    """Sample graphics at the third intro frame, midpoint, and third frame before their outro."""
    graphics = [o for o in ovs if o.get("owner") == "graphics" and o.get("box")]
    if not graphics:
        return True, {"samples": [], "blank": []}, {}
    off, fps = master_offset_s(r.edl), r.fps
    min_variance = float(r.Q.get("overlay_min_variance", 20.0))
    min_edge_density = float(r.Q.get("overlay_min_edge_density", 0.004))
    samples = []
    cache: dict[int, np.ndarray] = {}
    for o in graphics:
        f0, f1 = round(float(o["out0"]) * fps), round(float(o["out1"]) * fps)
        points = {
            "intro": min(f1 - 1, f0 + 2),
            "mid": (f0 + f1 - 1) // 2,
            "outro": max(f0, f1 - 3),
        }
        for point, frame_i in points.items():
            if frame_i < f0 or frame_i >= f1:
                continue
            master_i = round(off * fps) + frame_i
            if master_i not in cache:
                cache[master_i] = _master_frame(r.master, master_i / fps)
            clip_frame = _overlay_frame(Path(o["clip"]), frame_i - f0, fps) if o.get("clip") else cache[master_i]
            samples.append(
                {
                    "id": o["id"],
                    "point": point,
                    "frame_index": frame_i,
                    "trim_frames": 3,
                    "box": (0.0, 0.0, 1.0, 1.0) if o.get("clip") else o["box"],
                    "frame": clip_frame,
                    "visible": clip_frame.shape[2] < 4 or float(np.mean(clip_frame[..., 3])) >= 8.0,
                }
            )
    ok, info, heal = overlays_not_blank_gate(samples, min_variance, min_edge_density)
    by_id = {o["id"]: o for o in graphics}
    for cue_id, fix in list(heal.items()):
        o = by_id[cue_id]
        f0, f1 = round(float(o["out0"]) * fps), round(float(o["out1"]) * fps)
        clip = Path(o["clip"])
        scan = min(max(3, round(fps)), max(1, (f1 - f0) // 2))
        if fix.get("head_frames"):
            first = next(
                (
                    k
                    for k in range(min(3, scan), scan)
                    if _content_present(_overlay_frame(clip, k, fps), min_variance, min_edge_density)
                ),
                None,
            )
            if first is None:
                fix["drop"] = True
            else:
                fix["head_frames"] = first
        if fix.get("tail_frames") and not fix.get("drop"):
            last = next(
                (
                    k
                    for k in range(min(3, scan), scan)
                    if _content_present(_overlay_frame(clip, f1 - f0 - 1 - k, fps), min_variance, min_edge_density)
                ),
                None,
            )
            if last is None:
                fix["drop"] = True
            else:
                fix["tail_frames"] = last
        if fix.get("drop"):
            heal[cue_id] = {"drop": True}
    return ok, info, heal


def overlay_family(r: QARun) -> None:
    from .. import overlays as overlays_mod  # noqa: PLC0415

    ovs = overlays_mod.floating(overlays_mod.load(r.ctx))  # B-roll (base layer): picture, not a floating box
    if not ovs:
        return
    cues: list[dict] = []
    if r.master_json.get("captions_burned", False):
        pl = (r.art("work/captions.json", "captions", {}) or {}).get("placement") or {}
        cues = list(pl.get("cues") or [])
        if not cues and pl.get("mode") != "auto":
            r.info["overlay_captions_note"] = "caption boxes not recorded (captions.place = off): overlay_captions checks none"
    W, H = r.size
    g, info = overlay_gates(ovs, cues, W, H, float(r.Q.get("overlay_margin", 0.02)), list(r.ctx.profile.platforms.values()))
    r.gates.update(g)
    r.info.update(info)
    ok, blank_info, heal = overlays_not_blank(r, ovs)
    r.gates["overlays_not_blank"] = ok
    r.info.setdefault("overlays", {})["not_blank"] = blank_info
    if heal:
        r.info["overlay_heal"] = heal


# ------------------------------------------------------------------------------------------------ VMAF


@functools.lru_cache(maxsize=1)
def vmaf_available() -> bool:
    """True when this ffmpeg has the libvmaf filter (Debian's build does not)."""
    try:
        listing = out(["ffmpeg", "-hide_banner", "-filters"])
    except (OSError, subprocess.CalledProcessError):
        return False
    return re.search(r"^\s*\S+\s+libvmaf\s", listing, re.M) is not None


def parse_vmaf(text: str) -> float | None:
    m = re.findall(r"VMAF score[:=]\s*([\d.]+)", text)
    return float(m[-1]) if m else None


VMAF_NOTE = (
    "informational, not a gate: the reference is the mezzanine piece, the picture before the grade, overlays and "
    "captions the master carries, so a low score can mean those layers rather than encoding loss"
)


def vmaf_skip_reason(fit: str, master: tuple[int, int], piece: tuple[int, int] | None) -> str | None:
    """Why VMAF is not measured, or None: the mezzanine and the master must have the same shape (within 1 %); with a
    different shape the fit (pad, crop, blurred fill) puts different pixels where the reference has its own."""
    if piece is None or not (piece[0] > 0 and piece[1] > 0):
        return "no mezzanine piece to compare against"
    if abs(master[0] / master[1] - piece[0] / piece[1]) > 0.01 * (master[0] / master[1]):
        return f"the master is fitted with {fit} to another shape than the mezzanine ({piece[0]}x{piece[1]})"
    return None


def vmaf_result(scores: list[float] | None, ref: str | None, threshold: float, skip: str | None = None) -> tuple[Gates, dict]:
    """``info.vmaf`` from per-piece scores against ``ref``: informational only (`VMAF_NOTE`), never a gate; the lowest
    score is compared with ``threshold`` (``below_threshold``). Without libvmaf it is "not available"; with ``skip``
    or without mezzanine pieces "not checked"."""
    if not vmaf_available():
        return {}, {"vmaf": "not available (this ffmpeg has no libvmaf filter); not a failure"}
    if skip:
        return {}, {"vmaf": f"not checked ({skip})"}
    if not scores:
        return {}, {"vmaf": "not checked (no mezzanine pieces to compare against)"}
    lo = min(scores)
    info = {"min": round(lo, 3), "mean": round(sum(scores) / len(scores), 3), "pieces": len(scores), "threshold": threshold}
    return {}, {"vmaf": info | {"below_threshold": lo < threshold, "reference": ref, "informational": VMAF_NOTE}}


def _first_piece_size(r: QARun) -> tuple[int, int] | None:
    from ..mezzanine import load_manifest  # noqa: PLC0415

    for e in ((load_manifest(r.ctx) or {}).get("pieces") or {}).values():
        f = r.ctx.w(MEZZ_DIR) / str(e.get("file") or "")
        if not e.get("skipped") and e.get("file") and f.exists():
            vs = video_stream(probe(f)) or {}
            return int(vs.get("width") or 0), int(vs.get("height") or 0)
    return None


def vmaf_scores(r: QARun) -> list[float]:
    """VMAF of each written mezzanine piece against the same frames of the master, both at the master's size."""
    from ..mezzanine import load_manifest, piece_name  # noqa: PLC0415

    man = load_manifest(r.ctx)
    if not man:
        return []
    W, H = r.size
    entries = man.get("pieces") or {}
    head = int(r.master_json.get("intro_frames") or 0)
    scores: list[float] = []
    for k, p in enumerate(from_dicts(r.edl["pieces"], r.fps)):
        if p.frames <= 0:
            continue
        a = head + p.f0
        e = entries.get(piece_name(k)) or {}
        ref = r.ctx.w(MEZZ_DIR) / str(e.get("file") or "")
        if e.get("skipped") or not e.get("file") or not ref.exists():
            continue
        scale = f"scale={W}:{H}:flags=bicubic,format=yuv420p"
        graph = (
            f"[0:v]trim=start_frame={a}:end_frame={a + p.frames},setpts=PTS-STARTPTS,{scale}[d];"
            f"[1:v]setpts=PTS-STARTPTS,{scale}[r];[d][r]libvmaf"
        )
        err = stderr_of(["ffmpeg", "-hide_banner", "-i", r.master, "-i", ref, "-filter_complex", graph, "-f", "null", "-"])
        s = parse_vmaf(err or "")
        if s is not None:
            scores.append(s)
    return scores


def vmaf_family(r: QARun) -> None:
    skip = scores = None
    if vmaf_available():
        fit = str(r.art("work/picture.json", "picture", {}).get("fit") or "the picture plan")
        skip = vmaf_skip_reason(fit, r.size, _first_piece_size(r))
        scores = None if skip else vmaf_scores(r)
    g, info = vmaf_result(scores, f"work/{MEZZ_DIR}", float(r.Q.get("min_vmaf", 90.0)), skip)
    r.gates.update(g)
    r.info.update(info)


# ------------------------------------------------------------------------------------------------ the registry

LICENCE_FIX = (
    "put a <name>.licence.json next to the file (licence: CC0-1.0, public domain, or the licence with its terms; source; "
    "author; title; kind) - see docs/stages/soundscape.md - or choose another track (sound.music = auto or a licensed "
    "id) or none (sound.music = none, sound.sfx = off)"
)


def sound_licence_gates(r: QARun) -> None:
    """``sound_licence``: every music, ambience and SFX asset in the master has a licence that allows publishing
    (recorded in work/audio.json and work/sfx.json, the provenance); the records go to ``info.sound_assets``."""
    aj = r.art("work/audio.json", "audio", {}) or {}
    assets = list(((aj.get("sound") or {}).get("assets")) or [])
    sj = r.art("work/sfx.json", "sfx", None)
    if sj and sj.get("mix") == "work/mix_sfx.wav" and "sfx" not in (r.ctx.p("stages.skip") or []):
        assets += list(sj.get("assets") or [])
    if not assets:
        return
    r.info["sound_assets"] = assets
    bad = [a for a in assets if not a.get("licensed")]
    r.gates["sound_licence"] = not bad
    if bad:
        r.info["sound_licence"] = {
            "refused": [f"{a.get('id')} ({a.get('file') or a.get('origin')}): {a.get('problem', 'no licence')}" for a in bad],
            "fix": LICENCE_FIX,
        }


GATE_FAMILIES: list[Callable[[QARun], None]] = [
    master_gates,
    sound_gates,
    sound_licence_gates,
    picture_detector_gates,
    lip_sync_gate,
    screen_master_gates,
    edit_gates,
    edges_gates,
    picture_layer_family,
    notice_family,
    engine_notice_family,
    overlay_family,
    vmaf_family,
]


# ------------------------------------------------------------------------------------------------ engines, licences

REGISTRY_IDS = {"whisper.cpp": "whisper-cpp", "matanyone2": "matanyone-2"}  # engine names that differ from registry ids
BUILTIN = {  # engines that are part of Rushes or not third-party code at all
    "sidecar": "n/a (the take's own transcript file)",
    "words": "Apache-2.0 (built into Rushes)",
    "silence": "Apache-2.0 (built into Rushes, on ffmpeg silencedetect)",
    "none": "n/a (nothing run)",
}


@functools.lru_cache(maxsize=1)
def _registry() -> dict[str, dict]:
    try:
        from ..deps import load  # noqa: PLC0415

        return {c["id"]: c for c in load()}
    except Exception:  # noqa: BLE001 - a missing registry leaves licences unknown, never fails qa
        return {}


def registry_licence(name: str) -> tuple[str, list[str]]:
    """``(licence, licence_flags)`` of a component from the registry, ``("unknown", [])`` when it is not listed."""
    if name in BUILTIN:
        return BUILTIN[name], []
    c = _registry().get(REGISTRY_IDS.get(name, name))
    return (str(c.get("licence") or "unknown"), list(c.get("licence_flags") or [])) if c else ("unknown", [])


def plugin_terms(licence: str, flags: list[str], own: str = "") -> str:
    """The qa.json terms line of a plugin: its licence, registry flags and the terms its manifest states (``own``)."""
    extra = f" (flags: {', '.join(flags)})" if flags else ""
    return (
        f"{licence}{extra}: an out-of-process plugin the profile opted in to with plugins.allow; not part of Rushes "
        "and not distributed with it. Its own licence governs its use and its output: read it before publishing or "
        "commercial use." + (f" The plugin states: {own}" if own else "")
    )


def engines_block(
    state: dict,
    tools: dict[str, str | None],
    extra: dict[str, list[dict]],
    fingerprint: Callable[[str], str | None],
    idle: set[str] = frozenset(),  # type: ignore[assignment]
) -> dict:
    """``{"engines": [...], "plugins": [...]}`` for qa.json: per stage that ran (``state.json`` status done), each port
    engine it used (backend, version, licence, as ``ctx.engines`` recorded them), its external program (``tools``:
    version from ``fingerprint``, licence from the component registry) and stage-specific engines (``extra``). Engines
    that ran out of process are also listed under ``plugins`` with their licence terms. Stages in ``idle`` finished
    without doing anything (disabled): no program row for them."""
    stages = state.get("stages") or {}
    order = [s for s in STAGE_NAMES if s in stages] + [s for s in stages if s not in STAGE_NAMES]
    engines: list[dict] = []
    plugins: list[dict] = []
    for s in order:
        rec = stages[s]
        if rec.get("status") != "done":
            continue
        for e in rec.get("engines") or []:
            row = {
                "stage": s,
                "engine": e.get("engine"),
                "family": e.get("family"),
                "backend": e.get("backend"),
                "version": e.get("version") or "unrecorded",
                "licence": e.get("licence") or "unknown",
                "isolation": e.get("isolation", "inproc"),
            }
            engines.append(row)
            if row["isolation"] == "subprocess":
                _, flags = registry_licence(str(row["engine"]).split("/")[-1])
                plugins.append(
                    {k: row[k] for k in ("stage", "engine", "version", "licence")}
                    | {"terms": plugin_terms(row["licence"], flags, str(e.get("terms") or ""))}
                )
        for e in extra.get(s) or []:
            lic, _ = registry_licence(e["engine"])
            engines.append({"stage": s, "backend": None, "version": "unrecorded", "licence": lic, "isolation": "inproc"} | e)
        tool = tools.get(s)
        if tool and s not in idle:
            lic, _ = registry_licence(tool)
            engines.append(
                {"stage": s, "engine": tool, "backend": "external program", "version": fingerprint(tool) or "unknown",
                 "licence": lic, "isolation": "program"}
            )  # fmt: skip
    return {"engines": engines, "plugins": plugins}


def _stage_extras(r: QARun) -> dict[str, list[dict]]:
    """Engines a stage records in its own artifact rather than through a port (ASR, the cut engine, the encoder)."""
    found: dict[str, list[dict]] = {}
    tj = r.art("work/transcribe.json", "transcribe", {}) or {}
    if tj.get("engine"):
        found["transcribe"] = [{"engine": str(tj["engine"])}]
    if r.edl.get("engine"):
        found["cut"] = [{"engine": str(r.edl["engine"])}]
    enc = (r.master_json.get("encoder") or {}).get("encoder") if isinstance(r.master_json.get("encoder"), dict) else None
    if enc:
        found["render"] = [{"engine": "ffmpeg", "backend": f"encoder {enc}", "role": "delivery encode"}]
    return found


def _idle_stages(r: QARun) -> set[str]:
    """Stages that ran but did nothing: their artifact gives a reason and lists no piece or cue (disabled)."""
    names = list(dict.fromkeys(e.artifact for e in (*PICTURE_LAYER_GATES, *NOTICE_SOURCES))) + ["graphics"]
    idle = set()
    for n in names:
        p = r.ctx.w(f"{n}.json")
        if not p.exists():
            continue
        doc = json.loads(p.read_text())
        if doc.get("reason") and not (doc.get("pieces") or doc.get("cues")):
            idle.add(n)
    return idle


def _engines(r: QARun) -> dict:
    state = load_state(r.ctx)
    state.setdefault("stages", {})["qa"] = {"status": "done", **(r.ctx.state.get("stages", {}).get("qa") or {})}
    state["stages"] = master_records(r.ctx, state)
    tools = {n: s.tool for n, s in load_stages().items()}
    extras = _stage_extras(r)
    # render's encoder row replaces its plain ffmpeg row
    if "render" in extras:
        tools = {**tools, "render": None}
        extras["render"] = [
            e | {"version": tool_fingerprint("ffmpeg") or "unknown", "isolation": "program"} for e in extras["render"]
        ]
    return engines_block(state, tools, extras, tool_fingerprint, _idle_stages(r))


# ------------------------------------------------------------------------------------------------ the stage


def contact_sheet(src: str, dst: str, runtime: float) -> None:
    step = max(2.0, runtime / 48)
    n = max(1, int(runtime / step))
    rows = math.ceil(n / 6)
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            src,
            "-vf",
            f"fps=1/{step:.3f},scale=320:-2,tile=6x{rows}:padding=4:margin=4",
            "-frames:v",
            "1",
            "-q:v",
            "4",
            dst,
        ]
    )


def _needs(profile: object) -> list[str]:
    """What qa reads in the run folder (ADR 0020): the master, the stage records its gates and notices read, the
    mezzanine it compares against, the overlays."""
    fixed = [
        "out/master.mp4",
        "out/master.json",
        "work/edl.json",
        "work/ingest.json",
        "work/scan.json",
        "work/captions.json",
        "work/screen.json",
    ]
    fixed += ["work/audio.json", "work/transcribe.json", "work/mezz.json", "work/picture.json", "work/analysis.json"]
    fixed += list(dict.fromkeys(f"work/{e.artifact}.json" for e in (*PICTURE_LAYER_GATES, *NOTICE_SOURCES)))
    fixed += ["work/sfx.json", "work/mix_sfx.wav", "work/voice_bus.wav", "work/voice.wav"]
    return [*fixed, "work/graphics.json", "work/words_out.json", "work/voice_edit.wav", "work/overlays/*.json", "work/mezz/**"]


def _tone_facts(t: object) -> dict:
    if not isinstance(t, dict):
        return {}
    return {
        "lowmid_delta": t["delta"].get("lowmid_ratio"),
        "sub150": t["voice"].get("sub150_ratio"),
        "max_boom": t["limits"].get("max_boom"),
    }


EDGE_WORDS = {
    "lead_ok": "it starts less than qa.min_lead_s before the first word",
    "scene_ok": "it starts before the scene start (a title or black card)",
    "bus_ok": "the voice is already sounding at the very first or last instant",
    "black_ok": "the first frames are black",
    "hold_ok": "the held lead-in or closing picture is not what the cut planned",
    "complete_ok": "voice follows the edit that the transcript does not account for (it may end mid-sentence)",
    "tail_ok": "it ends less than qa.min_tail_s after the last word",
    "source_end_ok": "the last word runs into the end of the recording",
    "sentence_ok": "it ends before a sentence is finished",
    "quiet_ok": "the voice is still sounding where the video ends",
}


def edges_problem(info: object) -> str:
    """The failed ``edges_clean`` checks (``info.edges``), in words."""
    got = [
        EDGE_WORDS[k]
        for side in ("start", "end")
        for k, v in ((info or {}).get(side) or {}).items()
        if v is False and k in EDGE_WORDS
    ]
    return "; ".join(dict.fromkeys(got)) or "unmeasured"


def _facts(r: QARun) -> dict:
    """The measured numbers the plain-language failure texts (``rushes.gatehelp``) fill in."""
    lo = r.info.get("loudness") or {}
    h = r.info.get("harshness") if isinstance(r.info.get("harshness"), dict) else {}
    off = r.info.get("audio_offset_ms")
    lip = r.info.get("lip_sync") if isinstance(r.info.get("lip_sync"), dict) else {}
    ing = r.ctx.w("ingest.json")
    return {
        **{k: v for k, v in lo.items() if not isinstance(v, (dict, list))},
        "min_crest": r.Q.get("min_crest"),
        "edges_problem": edges_problem(r.info.get("edges")),
        "delta_db": h.get("delta_db"),
        **_tone_facts(r.info.get("tone")),
        "audio_offset_ms": off.get("value") if isinstance(off, dict) else None,
        "lip_sync_ms": lip.get("value_ms"),
        "lip_sync_target_ms": lip.get("target_ms"),
        "lip_sync_fix": lip.get("suggested_override"),
        "track_hint": track_hint(read_artifact(ing, "ingest") if ing.exists() else None),
    }


def _inputs(ctx: Ctx) -> list[Path]:
    from .. import overlays as overlays_mod  # noqa: PLC0415

    fixed = ["out/master.mp4", "out/master.json", "work/edl.json", "work/scan.json", "work/captions.json", "work/screen.json"]
    fixed += [
        "work/audio.json",
        "work/transcribe.json",
        "work/mezz.json",
        "work/picture.json",
        "work/analysis.json",
        "work/sfx.json",
        "work/voice.wav",
        "work/ingest.json",
    ]
    fixed += list(dict.fromkeys(f"work/{e.artifact}.json" for e in (*PICTURE_LAYER_GATES, *NOTICE_SOURCES)))
    present = [p for f in ("work/words_out.json", "work/voice_edit.wav", "work/voice_bus.wav") if (p := ctx.outdir / f).exists()]
    inputs = [ctx.outdir / f for f in fixed] + present + overlays_mod.files(ctx)
    try:
        from ..models import model_path  # noqa: PLC0415
        from ..sync_probe import LANDMARKER_MODEL  # noqa: PLC0415

        inputs.append(model_path(LANDMARKER_MODEL))
    except (OSError, ValueError, RushesError):
        pass
    return inputs


def shorts_need_mezzanine(ctx: Ctx) -> bool:
    """A reframed Short (``shorts.fit = "reframe"``) is built from the mezzanine: keep it for the shorts stage."""
    return (
        ctx.p("shorts.enabled", True) is not False
        and int(ctx.p("shorts.count", 0) or 0) > 0
        and ctx.p("shorts.fit", "reframe") == "reframe"
        and "shorts" not in (ctx.p("stages.skip") or [])
    )


def cleanup_after_pass(ctx: Ctx) -> None:
    """ADR 0006: the render's parts go once the master passed, and so does the mezzanine, unless
    ``render.keep_mezzanine`` is set or a reframed Short still needs it (the shorts stage removes it at its end)."""
    shutil.rmtree(ctx.w("render"), ignore_errors=True)
    if not ctx.p("render.keep_mezzanine", False) and not shorts_need_mezzanine(ctx):
        shutil.rmtree(ctx.w(MEZZ_DIR), ignore_errors=True)


@stage(
    "qa",
    reads=[
        *("qa", "audio.target_lufs", "render.width", "render.height", "captions.max_chars", "lint", "platforms"),
        *("captions.min_duration", "captions.max_duration", "captions.max_cps", "captions.min_gap_frames"),
        "captions.max_late",
        "render.keep_mezzanine",
        *("shorts.enabled", "shorts.count", "shorts.fit", "stages.skip"),
        "audio.chain",
        "picture.layout",
    ],
    inputs=_inputs,
    outputs=["out/qa.json"],
    tool="ffmpeg",
    needs=_needs,
    # on a pass it also removes work/mezz/ and work/render/: a removal, not a write (nothing after qa reads them)
    writes=["out/contact.jpg", "work/qa_audio.wav"],
)
def qa(ctx: Ctx) -> None:
    """Deterministic gates on the master (picture, sound, sync, pauses, platform limits, scan, captions, lint, picture
    layers, overlays, VMAF when available) and the engines and licences used."""
    Q = ctx.profile.section("qa")
    F = ctx.o("master.mp4")
    r = QARun(ctx=ctx, Q=Q, master=F, probe=probe(F))
    for family in GATE_FAMILIES:
        family(r)
    g, info = r.gates, r.info
    warn_only = set(Q.get("warn_only") or [])
    failed = [k for k, ok in g.items() if not ok and k not in warn_only]
    warned = [k for k, ok in g.items() if not ok and k in warn_only]
    for k, ok in g.items():
        ctx.events.gate(k, ok, warn_only=k in warn_only)
    if Q["contact_sheet"]:
        contact_sheet(str(F), str(ctx.o("contact.jpg")), r.duration)
        ctx.events.preview(ctx.o("contact.jpg"))
    res = {"pass": not failed, "gates": g, "failed": failed, "warned": warned, "info": info, "file": str(F), **_engines(r)}
    if r.notices:
        res["notices"] = r.notices
    write_artifact(ctx.o("qa.json"), "qa", res)
    if not failed:
        cleanup_after_pass(ctx)
    log(f"qa: {'PASS' if not failed else 'FAIL'} " + " ".join(f"{k}={'ok' if ok else 'X'}" for k, ok in g.items()))
    if failed:
        if not ctx.p("review.signoff", False):
            heal: dict = {}
            if "edges_clean" in failed:
                frame = 1.0 / max(r.fps, 1.0)
                heal["edges"] = {
                    "min_lead_s": round(float(Q.get("min_lead_s", edgelib.MIN_START_LEAD)) + frame, 4),
                    "min_tail_s": round(float(Q.get("min_tail_s", 0.3)) + frame, 4),
                }
            if "overlays_not_blank" in failed and r.info.get("overlay_heal"):
                heal["overlays"] = r.info["overlay_heal"]
            if heal:
                ctx._shared["qa_heal"] = heal
        msg, fix = failure("QA", failed, _facts(r), "details: out/qa.json; nothing made from a failing master can be published")
        raise StageFailed(msg, kind="gate_failed", fix=fix + " Then re-run.")
