"""Plain-language gate failures: for every gate (the audio stage's and qa's), what it means when it fails and a concrete
fix, so a failed run tells the user what is wrong and which key to change, not only ``gates failed: ['crest']``.

``GATE_HELP`` maps a gate name to a ``GateHelp`` (``platform_*`` covers every platform's duration gate). The texts take
``str.format`` fields from the measured facts the caller passes (``{crest}``, ``{track_hint}``, ...); a field that was not
measured reads as "unmeasured". ``failure(prefix, failed, facts)`` builds the ``StageFailed`` message and fix, so the
explanation reaches the JSON envelope, state.json and the ``error`` event. ``tests/test_gatehelp.py`` collects every gate
name from the code and checks each one has an entry here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GateHelp:
    cause: str
    fix: str
    nan_cause: str | None = None  # when the gate's own value (``value_key``) is not a number
    nan_fix: str | None = None
    value_key: str | None = None


_CORRUPT = "The voice track is clipped or corrupted ({what} not a number)."
_CORRUPT_FIX = "Try {track_hint}, or turn the de-esser off with audio.deesser = false, then re-run."

GATE_HELP: dict[str, GateHelp] = {
    # ---- sound (audio stage and qa)
    "integrated": GateHelp(
        "The finished loudness ({I} LUFS) missed the target ({target} LUFS) by more than the tolerance.",
        "Check audio.target_lufs, or widen qa.loudness_tolerance; a voice with long silences or one loud burst may need "
        "audio.compress = true.",
        _CORRUPT.format(what="loudness"),
        _CORRUPT_FIX,
        "I",
    ),
    "loudness": GateHelp(
        "The delivered loudness ({I} LUFS) missed the target ({target} LUFS) by more than the tolerance.",
        "Check audio.target_lufs and qa.loudness_tolerance; re-run the audio stage if the voice changed.",
        _CORRUPT.format(what="loudness"),
        _CORRUPT_FIX,
        "I",
    ),
    "true_peak": GateHelp(
        "Peaks ({TP} dBTP) go over the allowed true peak; they can distort on playback.",
        "Lower audio.true_peak (it should sit at least 0.5 dB under qa.max_true_peak), or raise qa.max_true_peak.",
        _CORRUPT.format(what="true peak"),
        _CORRUPT_FIX,
        "TP",
    ),
    "no_clipping": GateHelp(
        "Samples hit full scale ({clipped} clipped): the sound is distorted.",
        "Use an unclipped source ({track_hint}), or lower audio.true_peak.",
    ),
    "crest": GateHelp(
        "The voice sounds squashed: its peaks stand only {crest} dB over its average (at least {min_crest} dB is "
        "natural). The source is probably already limited or clipped, like a finished mix.",
        "Use the raw microphone ({track_hint}), set audio.compress = false, or lower qa.min_crest.",
        _CORRUPT.format(what="crest factor"),
        _CORRUPT_FIX,
        "crest",
    ),
    "limiter": GateHelp(
        "The master limiter works too often ({limiter} of the time over 0.5 dB): the loudness target needs more level "
        "than the peaks allow.",
        "Lower audio.target_lufs, lower audio.true_peak less, or raise qa.max_limiter_share.",
    ),
    "pause_floor": GateHelp(
        "The room tone in the pauses ({floor_pause} dBFS) is louder than allowed: hiss or hum is audible between words.",
        'Install deep-filter (or set audio.denoise = "deepfilternet"), keep audio.expander = true, record closer to the '
        "mic, or raise qa.max_pause_floor.",
    ),
    "harshness": GateHelp(
        "The finished voice is {delta_db} dB brighter (more energy above 5 kHz) than its source: it sounds harsh.",
        "Keep audio.deesser = true and audio.tone_match = true, remove any treble boost from audio.eq, or raise "
        "qa.max_harshness.",
    ),
    "lowmid": GateHelp(
        "The voice's low-mids (150-400 Hz) moved {lowmid_delta} dB from the source: boxy or muddy when up, thin when down.",
        "Lower audio.warmth_shelf_db, keep audio.warmth_mud_cut = true, or turn warmth off with audio.warmth = false; "
        "check audio.eq for a bell there; or widen qa.max_lowmid.",
    ),
    "boom": GateHelp(
        "The voice booms: {sub150} dB of its energy sits under 150 Hz (the cap is {max_boom} dB).",
        "Raise audio.highpass (80-100 Hz), lower audio.warmth_shelf_db or set audio.warmth = false, or raise qa.max_boom.",
    ),
    "audio_offset": GateHelp(
        "The delivered sound runs {audio_offset_ms} ms off the picture.",
        "Re-run the render (rushes run --from render); if it persists, check render.fps and ingest.sync.",
    ),
    "lip_sync": GateHelp(
        "The presenter's mouth reads {lip_sync_ms} ms against the voice; an in-sync face reads about "
        "{lip_sync_target_ms} ms because the mouth naturally leads its sound.",
        "Set {lip_sync_fix} in the profile, then re-run from ingest; inspect out/qa.json info.lip_sync first.",
    ),
    "av_sync": GateHelp(
        "The sound and the picture of the master have different lengths (more than qa.av_sync_ms).",
        "Re-run from the cut (rushes run --from cut); if it persists, check render.fps.",
    ),
    "finite": GateHelp(
        "The {bus} has samples that are not a number (NaN/Inf): a processing step broke.",
        "Try {track_hint}, or turn the de-esser off with audio.deesser = false, then re-run; report it with work/audio.json.",
    ),
    # ---- picture and master
    "resolution": GateHelp(
        "The master is not the size the profile asks for.",
        "Check render.width and render.height, then re-run the render.",
    ),
    "frame_count": GateHelp(
        "The master has a different number of frames than the edit: a piece was dropped or doubled.",
        "Re-run from the render (rushes run --from render); check render.fps.",
    ),
    "no_black": GateHelp(
        "The master has a black stretch longer than qa.max_black before its last 3 seconds.",
        "Look at the contact sheet; cut the black part out in edits.json, or raise qa.max_black.",
    ),
    "no_freeze": GateHelp(
        "The picture freezes for longer than qa.max_freeze.",
        "Check the source footage at that time; cut it, or set qa.max_freeze = 0 to stop checking.",
    ),
    # ---- the edit
    "pauses": GateHelp(
        "A pause between words is longer than qa.max_pause.",
        "Lower cut.max_pause so the cut removes it, or raise qa.max_pause.",
    ),
    "edges_clean": GateHelp(
        "The video starts or ends too abruptly: {edges_problem}.",
        "Raise cut.lead_in / cut.tail (or cut.pre_roll / cut.post_roll) so there is a beat before the first and after the "
        "last word; if the recording itself stops in the middle of a sentence, drop that sentence (it is dropped "
        "automatically unless edits.json keeps it) or set qa.min_tail_s lower.",
    ),
    "platform_*": GateHelp(
        "The video is longer than a target platform allows.",
        "Cut it shorter (cut.max_pause, retakes.enabled, or remove sections in edits.json), or take that platform out of "
        "the profile's platforms list.",
    ),
    "edl_valid": GateHelp(
        "The edit list is invalid (pieces overlap, run backwards or leave the source).",
        "Check edits.json for hand edits that cross; re-run from cut (cut.engine) after fixing them.",
    ),
    "scan_clean": GateHelp(
        "Something on screen needs a review (a possible secret or private detail was found).",
        "Read work/scan.json, then blur it or mark it safe in edits.json (scan.enabled stays on).",
    ),
    "captions": GateHelp(
        "Too many captions break the caption rules (too long, too fast or badly split).",
        "Read work/captions.json lint; raise captions.max_chars or captions.max_cps, or edit the transcript.",
    ),
    "lint": GateHelp(
        "The captions contain words the content lint blocks.",
        "Read out/qa.json info.lint; fix the transcript, or adjust the lint word lists (lint.*).",
    ),
    # ---- picture layers
    "matte_stability": GateHelp(
        "The cut-out of the person flickers in some pieces.",
        "Try another matte engine (matte.engine), or raise qa.matte_stability.",
    ),
    "matte_empty": GateHelp(
        "The cut-out lost the person in some pieces (almost nothing matted).",
        "Check the face track; try another matte engine (matte.engine), or lower qa.matte_min_area.",
    ),
    "matte_refine_area": GateHelp(
        "Matte refinement removed too much of the person.",
        "Turn refinement off with matte.refine = false.",
    ),
    "matte_refine_blocks": GateHelp(
        "Matte refinement left blocky edges.",
        "Turn refinement off with matte.refine = false.",
    ),
    "skin_change_mean": GateHelp(
        "The skin retouch changed the face more than allowed.",
        "Lower skin.strength, or turn it off with skin.enabled = false.",
    ),
    "skin_texture": GateHelp(
        "The skin retouch smoothed away too much texture (plastic look).",
        "Lower skin.strength, or turn it off with skin.enabled = false.",
    ),
    "skin_shimmer": GateHelp(
        "The skin retouch shimmers from frame to frame.",
        "Lower skin.strength, or turn it off with skin.enabled = false.",
    ),
    "skin_outside": GateHelp(
        "The skin retouch changed pixels outside the face.",
        "Turn it off with skin.enabled = false and report it with work/skin.json.",
    ),
    "bokeh_halo": GateHelp(
        "The background blur leaves a halo around the person.",
        "Lower bokeh.strength, or turn it off with bokeh.enabled = false.",
    ),
    "bokeh_halo_p90": GateHelp(
        "The background blur leaves a halo around the person in many frames.",
        "Lower bokeh.strength, or turn it off with bokeh.enabled = false.",
    ),
    "bokeh_plate_flicker": GateHelp(
        "The blurred background flickers.",
        "Lower bokeh.strength, or turn it off with bokeh.enabled = false.",
    ),
    "bokeh_subject": GateHelp(
        "The background blur changed the person, not only the background.",
        "Raise bokeh.keep_sharp, or turn it off with bokeh.enabled = false.",
    ),
    "bokeh_band_range": GateHelp(
        "The blur's edge band around the person is too wide or too narrow in places.",
        "Lower bokeh.strength, or turn it off with bokeh.enabled = false.",
    ),
    "caption_timing": GateHelp(
        "Some captions flash by too fast or land too late against the words (details in out/qa.json).",
        "Re-run from the captions stage; if it persists, check captions.max_cps and the caption timing keys in "
        "docs/profile-reference.md, or re-run transcribe so the word times are right.",
    ),
    "sound_licence": GateHelp(
        "A music, ambience or SFX asset in the master has no licence that allows publishing.",
        "Replace it with a licensed asset (see info.sound_licence in out/qa.json for which and why), or drop it from "
        "audio.music / the sfx plan.",
    ),
    # ---- camera moves
    "moves_smooth": GateHelp(
        "A camera move steps or reverses instead of gliding.",
        'Re-run from the moves stage; if it persists, set moves.style = "subtle" or turn moves off with '
        'moves.style = "off", and report it with work/moves.json.',
    ),
    "moves_softness": GateHelp(
        "A camera move zooms past what the source resolution allows: the picture turns soft.",
        'Keep moves.over_headroom = "cap", lower moves.max_upscale, use a sharper (higher-resolution) source, or set '
        'moves.style = "subtle".',
    ),
    "moves_jump_cuts": GateHelp(
        "A jump cut keeps the same framing on both sides, so the cut shows as a jump.",
        "Keep moves.style on (subtle or energetic) so punch-ins alternate; check moves.max_upscale leaves room to zoom.",
    ),
    "screen_readable": GateHelp(
        "Text in screen-layout segments renders below about 1.2% of the frame height, so normal UI copy is hard to read.",
        'Keep screen.reframe = "auto", raise screen.max_zoom, or use a higher-resolution screen capture; this gate is '
        "a warning by default.",
    ),
    "no_os_chrome": GateHelp(
        "A browser tab/address band, window title bar or OS taskbar is still visible in sampled screen-layout frames.",
        'Keep screen.crop_chrome = true and screen.reframe = "auto", then re-run from moves; inspect work/screen.json '
        "if the detected content rectangle is wrong.",
    ),
    # ---- overlays
    "captions_render": GateHelp(
        "An emphasis card's text is too faint against its plate, or OCR of the rendered card reads different words.",
        "Re-run from captions; raise contrast (qa.caption_min_contrast is the floor) or shorten the phrase; check the "
        "card's text in work/captions.json.",
    ),
    "no_blank_frames": GateHelp(
        "The master has a flat, empty frame (a blank or black picture) outside the edit's own fade-up and fade-down.",
        "Check render.intro / render.outro and the sting slot (render.bumper_transition_s); re-run from render.",
    ),
    "soft_insert_edges": GateHelp(
        "An intro, sting or outro joins with a hard picture jump where a dissolve was asked for.",
        "Keep render.bumper_transition_s above 0 (0.3 s by default) and re-run from render.",
    ),
    "overlay_geometry_stable": GateHelp(
        "The camera card changes size or corner too often, or moves without an eased transition.",
        "Check work/camoverlay.json for the card's moves; keep camoverlay.corner fixed or raise camoverlay.morph_s, "
        "then re-run from camoverlay.",
    ),
    "overlay_alpha_stable": GateHelp(
        "The cut-out flickers or opens holes in the presenter's foreground (a microphone or arms drop out of the matte).",
        "Check work/matte.json for the foreground hold; re-run from matte, or use the box card "
        "(camoverlay.style = rounded) for this take.",
    ),
    "overlays_not_blank": GateHelp(
        "A graphic shows an empty box (flat, edgeless) at its intro, middle or outro: the card appears before its content.",
        "Hands-off trims the blank head or tail once and re-renders; if it stays blank, check the graphic's source in "
        "work/overlays and raise qa.overlay_min_variance only if the design is intentionally flat.",
    ),
    "overlay_captions": GateHelp(
        "An overlay covers a burned caption.",
        "Move the captions (captions.position) or the overlay (picture.pip_corner, camoverlay.style).",
    ),
    "overlay_overlap": GateHelp(
        "Two overlays cover each other at the same time.",
        "Space them out (graphics.min_gap) or move one (picture.pip_corner).",
    ),
    "overlay_safe": GateHelp(
        "An overlay sits outside the safe zone, where a player or platform UI can hide it.",
        "Raise its margin (picture.pip_margin, camoverlay.margin) or lower qa.overlay_margin.",
    ),
}


def lookup(gate: str) -> GateHelp | None:
    """The entry for ``gate``: exact, else the longest ``prefix_*`` entry it starts with."""
    if gate in GATE_HELP:
        return GATE_HELP[gate]
    pre = [k for k in GATE_HELP if k.endswith("*") and gate.startswith(k[:-1])]
    return GATE_HELP[max(pre, key=len)] if pre else None


class _Facts(dict):
    def __missing__(self, key: str) -> str:
        return "the raw microphone track (ingest.audio_track)" if key == "track_hint" else "unmeasured"


def _nan(v: Any) -> bool:
    try:
        return v is not None and math.isnan(float(v))
    except (TypeError, ValueError):
        return False


def explain(gate: str, facts: dict | None = None) -> tuple[str, str]:
    """``(cause, fix)`` for a failed ``gate``, with the measured ``facts`` filled in."""
    f = _Facts({k: v for k, v in (facts or {}).items() if v is not None})
    h = lookup(gate)
    if h is None:
        return (
            f"The {gate} gate failed.",
            "Read work/audio.json or out/qa.json for its numbers; qa.warn_only can make it a warning.",
        )
    if h.value_key and _nan(f.get(h.value_key)):
        return (h.nan_cause or h.cause).format_map(f), (h.nan_fix or h.fix).format_map(f)
    return h.cause.format_map(f), h.fix.format_map(f)


def failure(prefix: str, failed: list[str], facts: dict | None = None, details: str = "") -> tuple[str, str]:
    """``(message, fix)`` for a ``StageFailed``: every failed gate's cause, then the gate names and ``details``; the fixes
    joined, each once."""
    pairs = [explain(g, facts) for g in failed]
    causes = " ".join(dict.fromkeys(c for c, _ in pairs))
    fixes = " ".join(dict.fromkeys(x for _, x in pairs))
    tail = f"gates failed: {', '.join(failed)}" + (f"; {details}" if details else "")
    return f"{prefix}: {causes} ({tail})", fixes


def track_hint(ingest: dict | None) -> str:
    """Which other audio stream to try, from ingest.json's track choice: the best other stream whose title marks a voice
    (positive score; never a mix, desktop or game track). With none, ``ingest.audio_track`` set by hand, with the streams
    listed."""
    t = (ingest or {}).get("audio_track") or {}
    cands = t.get("candidates") or []
    others = [c for c in cands if c.get("index") != t.get("index") and c.get("score", 0) > 0]
    if others:
        best = max(others, key=lambda c: (c.get("score", 0), -c["index"]))
        title = f" ('{best['title']}')" if best.get("title") else ""
        return f"ingest.audio_track = {best['index']}{title}"
    if len(cands) > 1:
        listing = ", ".join(f"{c['index']}: {c.get('title') or '(untitled)'}" for c in cands)
        return f"setting ingest.audio_track by hand to the stream that holds only the microphone ({listing})"
    return "a raw microphone recording of the voice (ingest.audio_track, or ingest.audio for a separate file)"
