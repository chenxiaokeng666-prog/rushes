"""The one reviewed allowlist of profile keys that untrusted or remote callers may override.

Agents (``rushes mcp`` tools), per-take values in ``edits.json`` and ``rushes serve`` clients may set only these keys.
They are creative and quality choices whose values are numbers, booleans, enums or plain text that stays in the video.
Never network, credential, plugin, path, URL, glob, environment, stage-skipping or gate keys. Adding a key needs the
same review; ``tests/test_setkeys.py`` checks each one exists in the schema and is not path, URL, glob or environment
typed. The command line itself is the user's own and is not limited by this list.
"""

from __future__ import annotations

SAFE_SET_KEYS: frozenset[str] = frozenset(
    {
        # transcript sentence building and retakes
        "transcribe.sentence_gap",
        "retakes.enabled",
        "retakes.min_shared_words",
        "retakes.filler_words",
        "retakes.cut_fragments",
        # which audio stream is the voice (a stream selector: auto, an index or a title substring; never a path)
        "ingest.audio_track",
        # chapters
        "plan.chapters",
        "plan.chapter_every",
        "plan.chapter_min_gap",
        "plan.min_chapters",
        "chapters.strip",
        "chapters.strip_corner",
        "chapters.strip_style",
        # cut
        "cut.engine",
        "cut.max_pause",
        "cut.pre_roll",
        "cut.post_roll",
        "cut.lead_in",
        "cut.lead_pad",
        "cut.tail",
        "cut.key_pause",
        "cut.key_post",
        "cut.end_complete_within_s",
        "cut.edge_fade",
        "cut.min_piece",
        "cut.fade_ms",
        "cut.silence_db",
        "cut.max_cuts_per_min",
        # picture
        "picture.layout",
        "picture.pip_corner",
        "picture.pip_size",
        "picture.pip_margin",
        "picture.fit",
        "picture.denoise",
        # audio levels and the voice chain
        "audio.target_lufs",
        "audio.true_peak",
        "audio.highpass",
        "audio.denoise",
        "audio.compress",
        "audio.deess",
        "audio.music_duck_db",
        "audio.chain",
        "audio.eq",
        "audio.deplosive",
        "audio.expander",
        "audio.deesser",
        "audio.tone_match",
        "audio.warmth",
        "audio.warmth_shelf_db",
        "audio.warmth_mud_cut",
        "audio.warmth_saturation",
        "audio.warmth_parallel",
        "audio.duck_db",
        "audio.duck_attack",
        "audio.duck_release",
        "audio.duck_hold",
        "audio.joins",
        "audio.crossfade_ms",
        # the soundscape (sound.library is a path and stays out): bed, ambience and SFX choices
        "sound.music",
        "sound.music_mood",
        "sound.music_sections",
        "sound.music_where",
        "sound.bookend_max_s",
        "sound.music_under_db",
        "sound.music_gap_db",
        "sound.beat_align",
        "sound.ambience",
        "sound.ambience_db",
        "sound.sfx",
        "sound.sfx_on",
        "sound.sfx_max_per_min",
        "sound.sfx_mute",
        # matte, skin, bokeh
        "matte.enabled",
        "skin.enabled",
        "skin.strength",
        "skin.redness",
        "skin.protect_beard",
        "bokeh.enabled",
        "bokeh.strength",
        "bokeh.keep_sharp",
        "bokeh.grain",
        "bokeh.face_sharpen",
        # camera moves on the base picture
        "moves.style",
        "moves.max_per_min",
        "moves.min_gap_s",
        "moves.min_salience",
        "moves.max_upscale",
        "moves.over_headroom",
        # graphics options
        "graphics.enabled",
        "graphics.link_cards",
        "graphics.chapter_cards",
        "graphics.subscribe",
        "graphics.min_gap",
        "graphics.hold",
        # camera overlay
        "camoverlay.enabled",
        "camoverlay.style",
        "camoverlay.corner",
        "camoverlay.size",
        "camoverlay.margin",
        "camoverlay.face_share",
        "camoverlay.busy",
        "camoverlay.calm_ratio",
        "camoverlay.min_dwell",
        "camoverlay.hide_busy",
        "camoverlay.morph_s",
        "camoverlay.shadow",
        # captions
        "captions.burn",
        "captions.style",
        "captions.max_chars",
        "captions.lines",
        "captions.size",
        "captions.position",
        "captions.outline",
        "captions.srt",
        "captions.vtt",
        "captions.max_cps",
        "captions.place",
        "captions.candidates",
        "captions.busy",
        "captions.halo_above",
        # render size and the working files
        "render.width",
        "render.height",
        "render.fps",
        "render.export_timeline",
        "render.mezzanine",
        "render.keep_mezzanine",
        # package text, thumbnails, shorts
        "package.title",
        "package.tags",
        "package.hashtags",
        "thumbnails.count",
        "thumbnails.text",
        "thumbnails.max_words",
        "shorts.count",
        "shorts.min_s",
        "shorts.max_s",
        "shorts.fit",
    }
)


def is_safe_set_key(key: str) -> bool:
    """True when ``key`` (``section.name``) may be set by an agent, a take's edits.json or a serve client."""
    return key in SAFE_SET_KEYS
