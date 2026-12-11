"""The profile schema: every key a profile may set, its type and what it does.

This file is the single source of truth. `rushes profile schema` writes the JSON Schema
(src/rushes/data/schema/profile.schema.json) and docs/profile-reference.md is generated from it.
Defaults live in the built-in `base` profile (data/profiles/base.toml); a test keeps the two in sync.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .hardware import ACCELS, ENCODES

if TYPE_CHECKING:
    from .engines import Port

S, I, F, B, L, D = "string", "integer", "number", "boolean", "array", "object"

# section -> key -> (type, description, extra JSON-schema keywords)
SPEC: dict[str, dict[str, tuple]] = {
    "stages": {
        "skip": (
            L,
            'Stage names to skip for this video type (e.g. ["shorts"]). Skipped stages pass through.',
            {"items": {"type": S}},
        ),
    },
    "hardware": {
        "accel": (S, "Compute backend: auto picks the fastest working one per stage and falls back to CPU.", {"enum": ACCELS}),
        "encode": (
            S,
            "Delivery encoder, apart from hardware.accel (which places models): auto = the best working encoder on this "
            "machine (an encoder-only accel such as vaapi first), whatever hardware.accel says; cpu = libx264/libx265/"
            "SVT-AV1; a named one falls back to the CPU when its probe fails.",
            {"enum": ENCODES},
        ),
        "codec": (S, "Delivery video codec for the master.", {"enum": ["h264", "hevc", "av1"]}),
        "quality": (
            I,
            "Encoder quality (CRF/CQ/QP scale, lower = better). 18-22 is visually lossless for most footage.",
            {"minimum": 0, "maximum": 51},
        ),
        "max_memory_gb": (
            F,
            "Peak memory budget per stage in GB; heavy engines get floor(this / their mem_gb) workers. 0 = auto: 60 % of the RAM this process may use (host RAM, or its cgroup v2 memory.max / memory.high when lower).",
            {"minimum": 0},
        ),
        "schedule": (
            S,
            "How a run orders its stages (ADR 0020): dag = each stage starts as soon as its inputs exist, independent "
            "stages run at once; serial = one at a time in the listed order (debugging). rushes run --serial and "
            "RUSHES_SERIAL=1 also force serial.",
            {"enum": ["dag", "serial"]},
        ),
        "parallel": (
            I,
            "Stages that may run at once on this machine's CPU (a local GPU and each remote worker run one at a time; "
            "hardware.max_memory_gb bounds the sum). 0 = auto: a quarter of the cores, 1 to 4.",
            {"minimum": 0},
        ),
        "threads": (
            I,
            "CPU threads available to each compute-heavy stage. 0 = affinity/cgroup cpu.max quota minus hardware.reserve_cores; an explicit value is still capped by affinity and quota.",
            {"minimum": 0},
        ),
        "reserve_cores": (
            I,
            "Logical CPU cores left free for the OS and pipeline coordination when hardware.threads is automatic.",
            {"minimum": 0},
        ),
        "utilization": (
            B,
            "Sample host CPU busy cores and local/remote GPU busy percent once per second and write work/utilization.json.",
            {},
        ),
        "remote": (
            S,
            "Remote GPU worker (docs/remote-workers.md): auto uses the worker named by RUSHES_REMOTE_URL when one is set; "
            "off keeps every engine on this machine, whatever the environment says. The URL and token stay in "
            "environment variables, never in a profile.",
            {"enum": ["auto", "off"]},
        ),
        "remote_families": (
            L,
            'Engine families the remote worker may run, e.g. ["matte"]. Empty = every family with a GPU backend; '
            "RUSHES_REMOTE_FAMILIES, when set, restricts further (a family must be in both).",
            {"items": {"type": S}},
        ),
        "remote_busy": (
            S,
            "What a run does when the remote worker is busy (its owner is using the GPU): wait = retry until it is free, "
            "for at most hardware.remote_wait_max seconds per run, then run on this machine with a warning; fallback = "
            "run on this machine at once, with a warning, a notice in state.json and qa.json and a time estimate; "
            "fail = stop the stage (engine_unavailable). Never part of a stage key.",
            {"enum": ["wait", "fallback", "fail"]},
        ),
        "remote_wait_max": (
            F,
            "Seconds a run may wait in total for a busy remote worker (hardware.remote_busy = wait) before it falls "
            "back to this machine.",
            {"minimum": 0},
        ),
        "remote_cold_start_s": (
            F,
            "Seconds run preflight retries a configured remote worker while it cold-starts before planning heavy "
            "model stages on local fallback lanes. The retry uses bounded backoff; 0 makes one health attempt.",
            {"minimum": 0},
        ),
    },
    "plugins": {
        "allow": (
            L,
            'Plugin engine ids allowed to run (out of process), e.g. ["matte/matanyone2"]. Plugins carry their own licence, '
            "often non-commercial; each one used is recorded in the run. Empty = core engines only.",
            {"items": {"type": S}},
        ),
    },
    "cache": {
        "range_max_gb": (
            F,
            "Size cap, in GB, of the per-piece range cache that heavy engines (matte, depth, ...) share in the user cache "
            "folder; least-recently-used entries are pruned past it. `rushes cache gc` prunes on demand.",
            {"minimum": 0},
        ),
    },
    "models": {
        "auto_fetch_core": (
            B,
            "Fetch a missing permissive model a stage needs (the core set: `rushes models fetch --core`; the thumbnail "
            "cut-out's BiRefNet) on first need, with progress events, instead of degrading with a warning. Off by "
            "default: runs never touch the network unless this is on.",
            {},
        ),
    },
    "ingest": {
        "main": (
            S,
            "Glob (relative to the take folder) for the main video; empty = the largest video file (B-roll files of "
            "broll.inserts never count).",
            {},
        ),
        "cam": (S, "Glob for a separate camera file (picture-in-picture layouts); empty = none.", {}),
        "cam_as_main_when_alone": (
            B,
            "Use a file matched by ingest.cam as the main video when it is the take's only non-B-roll video. "
            "Off by default so profiles that require gameplay or screen footage still fail when only a camera file exists.",
            {},
        ),
        "audio": (S, "Glob for a separate audio recorder file to use as the master audio; empty = the main file's audio.", {}),
        "audio_track": (
            [I, S],
            "Which audio stream of the main file (or of the ingest.audio file) is the voice: auto reads the stream "
            "titles and takes the one marked edit, raw, mic or voice (in that order), never one marked mix, desktop, "
            "game or music, else the first; a number is the stream index (0 = first); other text picks the first "
            "stream whose title contains it. ingest.json records the choice and why.",
            {"minimum": 0, "minLength": 1},
        ),
        "sync": (
            S,
            "How extra files are synced to the main file: xcorr (audio cross-correlation) or none.",
            {"enum": ["xcorr", "none"]},
        ),
    },
    "rushes": {
        role: (
            D,
            f"Per-{role}-rush picture timing. Audio sync stays in ingest.offsets and is never changed here.",
            {
                "additionalProperties": False,
                "properties": {
                    "video_delay_ms": {
                        "type": [F, S],
                        "pattern": "^auto$",
                        "description": "Picture-only delay in milliseconds. auto measures jawOpen against the rush's own voice at ingest; a number overrides measurement. Positive reads a later picture frame. Audio, transcript and cut times never move.",
                    }
                },
            },
        )
        for role in ("main", "cam")
    },
    "analyze": {
        "workers": (
            I,
            "Concurrent analyze jobs. 0 = the affinity/cgroup-aware CPU budget, further limited by the stage memory budget.",
            {"minimum": 0},
        ),
        "fps": (
            F,
            "Samples per second for the face track and screen activity (a low-rate proxy of each rush with picture).",
            {"exclusiveMinimum": 0, "maximum": 60},
        ),
        "width": (
            I,
            "Proxy width in px (never upscaled); screen activity uses half of it. face/yunet's model has a fixed 640x640 "
            "input, so its frames are letterboxed to 640 whatever this is; face/mediapipe sees the proxy as is.",
            {"minimum": 64},
        ),
    },
    "transcribe": {
        "engine": (
            S,
            "ASR engine. auto = sidecar transcript if present, else whisper.cpp, else faster-whisper, else none.",
            {"enum": ["auto", "whisper.cpp", "faster-whisper", "sidecar", "none"]},
        ),
        "model": (S, "Model name for faster-whisper (tiny, base, small, medium, large-v3, large-v3-turbo, distil-*) .", {}),
        "whisper_cpp_model": (S, "Path to a ggml model for whisper.cpp (env RUSHES_WHISPER_MODEL overrides).", {}),
        "language": (S, "Spoken language code, or auto.", {}),
        "sentence_gap": (F, "A pause longer than this (s) also ends a sentence once it has 4+ words.", {"minimum": 0}),
        "verbatim": (
            S,
            "Ask the recogniser to keep fillers (uh, um) with a disfluent initial prompt. auto = on when cut.fillers, "
            "cut.repeats or cut.false_starts is remove.",
            {"enum": ["auto", "on", "off"]},
        ),
        "align": (
            S,
            "Word times: ctc = force-align the words on the audio (wav2vec2-base-960h on onnxruntime, English; "
            "rushes models fetch wav2vec2-base-960h-onnx); none = the recogniser's times; auto = ctc when word-level "
            "trims are on and the model is fetched.",
            {"enum": ["auto", "ctc", "none"]},
        ),
    },
    "retakes": {
        "enabled": (B, "Detect retakes, false starts, pure filler and editor talk, and cut them.", {}),
        "min_shared_words": (
            I,
            "A sentence restarted by one of the next two with at least this many identical opening words is a dropped take.",
            {"minimum": 2},
        ),
        "filler_words": (L, "Words that make a sentence pure filler when it has nothing else.", {"items": {"type": S}}),
        "editor_phrases": (
            L,
            'Regexes for talk aimed at the editor ("let me say that again"); matching sentences are cut.',
            {"items": {"type": S}},
        ),
        "cut_fragments": (B, "Also cut 1-3 word fragments that do not end a sentence.", {}),
        "llm": (
            B,
            "Ask the configured LLM to flag false starts and tangents too (validated; deterministic flags always win).",
            {},
        ),
    },
    "plan": {
        "chapters": (B, "Build chapters.", {}),
        "chapter_every": (F, "Rule-based chapters: target spacing in seconds of output time.", {"minimum": 10}),
        "chapter_min_gap": (F, "Minimum seconds between chapters (YouTube needs 10).", {"minimum": 0}),
        "min_chapters": (I, "Fewer chapters than this means none are published (YouTube needs 3).", {"minimum": 0}),
        "llm": (
            B,
            "Let the model tier (llm.provider: a detected local server first, then a configured hosted one) propose "
            "chapters and the topic line; it picks sentence ids, code supplies timestamps and validates every title. "
            "No tier or no valid proposal: the rules result.",
            {},
        ),
    },
    "chapters": {
        "strip": (B, "Show a short chapter label at each chapter start.", {}),
        "strip_duration": (
            F,
            "Seconds each chapter label remains visible from its chapter start.",
            {"minimum": 0.25, "maximum": 30},
        ),
        "strip_corner": (
            S,
            "Corner for the chapter strip on camera-first layouts.",
            {"enum": ["top-left", "top-right", "bottom-left", "bottom-right"]},
        ),
        "strip_screen_corner": (
            S,
            "Preferred corner on screen layouts; bottom corners avoid browser and application chrome.",
            {"enum": ["bottom-left", "bottom-right"]},
        ),
        "strip_style": (
            S,
            "Chapter strip appearance: a translucent pill or plain text with a soft shadow.",
            {"enum": ["pill", "plain"]},
        ),
    },
    "cut": {
        "engine": (
            S,
            "words = cut on word boundaries from the transcript; silence = ffmpeg silencedetect; auto-editor = auto-editor's audio analysis; none = keep everything.",
            {"enum": ["words", "silence", "auto-editor", "none"]},
        ),
        "max_pause": (F, "Pauses longer than this (s) are tightened.", {"minimum": 0.1}),
        "pre_roll": (F, "Seconds kept before speech starts (breath).", {"minimum": 0}),
        "post_roll": (F, "Seconds kept after speech ends (beat).", {"minimum": 0}),
        "lead_in": (
            F,
            "Quiet kept before the first word of the video (s): the lead-in beat. Taken from the source's room before "
            "the voice, never before the scene start; 0 starts on the first breath.",
            {"minimum": 0, "maximum": 5},
        ),
        "tail": (
            F,
            "Quiet kept after the last word of the video (s): the tail beat. Taken from the source after the voice, "
            "never into speech the cut removes or past the source's end.",
            {"minimum": 0, "maximum": 5},
        ),
        "lead_pad": (
            B,
            "Where the source has less room before the first word than lead_in, hold the first picture (silent) for the "
            "rest of the lead-in, joined in front of the edit like an intro. false = fade the picture up instead (edge_fade).",
            {},
        ),
        "key_pause": (
            F,
            "A pause after a key point (a question, a stressed return; the plan's salience when there is one) up to this "
            "long (s) is kept whole, so emphasis lands; keep it at or under qa.max_pause.",
            {"minimum": 0},
        ),
        "key_post": (
            F,
            "A longer pause after a key point is tightened to this much quiet after the last word (s), not post_roll.",
            {"minimum": 0},
        ),
        "end_complete_within_s": (
            F,
            "The edit never ends on a sentence without terminal punctuation (the source stopped mid-sentence) when a complete "
            "sentence ended within this many seconds before it: it ends there instead, plus the tail beat, and says so in "
            "the review warnings. 0 = off.",
            {"minimum": 0},
        ),
        "edge_fade": (
            F,
            "Where the source has less room than lead_in or tail, the picture fades up from / down to black over this "
            "long (s) instead; 0 = never fade.",
            {"minimum": 0, "maximum": 5},
        ),
        "min_piece": (F, "No kept piece shorter than this (s); shorter ones merge into a neighbour.", {"minimum": 0}),
        "fade_ms": (I, "Audio fade at every cut, in ms (avoids clicks).", {"minimum": 0, "maximum": 500}),
        "silence_db": (F, "silence/auto-editor engines: level (dBFS) below which audio counts as silence.", {"maximum": 0}),
        "max_cuts_per_min": (F, "Warn when there are more jump cuts per minute than this.", {"minimum": 0, "maximum": 600}),
        "fillers": (
            S,
            "Filler sounds inside kept sentences (uh, um, er; per language): remove = cut them at word boundaries "
            "(needs aligned word times, see transcribe.align); keep = list them in work/trims.json only.",
            {"enum": ["keep", "remove"]},
        ),
        "repeats": (S, 'Immediate repeats ("the the"): keep or remove.', {"enum": ["keep", "remove"]}),
        "false_starts": (
            S,
            'False starts (an abandoned phrase restarted: "if you are, if you have"): keep or remove.',
            {"enum": ["keep", "remove"]},
        ),
        "filler_words": (
            L,
            'Extra words that count as fillers for this speaker (e.g. "basically"); the built-in lists hold sounds only.',
            {"items": {"type": S}},
        ),
        "max_false_start_words": (
            I,
            "Longest abandoned run (words) that counts as a false start.",
            {"minimum": 1, "maximum": 12},
        ),
        "min_trim": (F, "Word-level removals shorter than this (s) are not worth a cut and stay.", {"minimum": 0}),
        "min_gap": (
            F,
            "Quiet (s) left at a word-level join, half on each side, so the words do not run together.",
            {"minimum": 0, "maximum": 1},
        ),
    },
    "scan": {
        "enabled": (B, "Scan the kept transcript for secrets and personal data before any picture work.", {}),
        "secrets": (
            B,
            "Look for API keys, tokens, private keys and passwords (built-in patterns, plus gitleaks when installed).",
            {},
        ),
        "pii": (B, "Look for e-mail addresses, phone numbers and card numbers.", {}),
        "words": (L, "Extra words or phrases that must not be published (regexes, case-insensitive).", {"items": {"type": S}}),
        "ocr": (B, "Also OCR kept frames (needs the rushes[ocr] extra).", {}),
        "redact": (
            B,
            "Blur a secret or personal datum found on screen (OCR) in the render instead of failing the run.",
            {},
        ),
        "redact_pad": (
            F,
            "Margin added around a blurred on-screen hit, as a share of the frame.",
            {"minimum": 0, "maximum": 0.2},
        ),
        "on_hit": (
            S,
            "fail = stop before render; warn = report and continue; cut = drop the sentence and continue.",
            {"enum": ["fail", "warn", "cut"]},
        ),
    },
    "picture": {
        "layout": (S, "single = the main video; pip = camera file over the main video in a corner.", {"enum": ["single", "pip"]}),
        "pip_corner": (
            S,
            "Corner for the camera in pip layouts.",
            {"enum": ["bottom-right", "bottom-left", "top-right", "top-left"]},
        ),
        "pip_size": (F, "Camera width as a share of the frame width.", {"minimum": 0.05, "maximum": 0.6}),
        "pip_margin": (F, "Gap to the frame edges as a share of the frame width.", {"minimum": 0, "maximum": 0.2}),
        "fit": (S, "How a source with another aspect ratio fills the canvas.", {"enum": ["crop", "pad", "blur"]}),
        "denoise": (S, "Video denoise (ffmpeg hqdn3d).", {"enum": ["off", "light", "medium"]}),
        "lut": (S, "Path to a .cube LUT applied to the main video (empty = none).", {}),
        "eq": (S, 'Extra ffmpeg eq filter arguments for a simple grade, e.g. "contrast=1.03:saturation=1.05".', {}),
        "plugins": (
            L,
            "Reserved, keep empty. The former bgblur and skin entries are the bokeh and skin stages now (bokeh.enabled, "
            "skin.enabled); listing them fails the picture stage with that fix.",
            {"items": {"type": S}},
        ),
    },
    "audio": {
        "target_lufs": (
            [F, S],
            'Integrated loudness of the master (LUFS), or "platform": the first listed platform\'s loudness reference '
            "(youtube: -14, its playback reference). -16 keeps more dynamics for speech.",
            {"minimum": -31, "maximum": -5, "pattern": "^platform$"},
        ),
        "true_peak": (
            F,
            "True-peak ceiling of the mix (dBTP); keep it about 0.5 dB under qa.max_true_peak, the delivered ceiling, "
            "for the AAC encode's overshoot.",
            {"minimum": -9, "maximum": 0},
        ),
        "highpass": (F, "High-pass filter (Hz) for rumble; 0 = off.", {"minimum": 0, "maximum": 300}),
        "denoise": (
            S,
            "auto = DeepFilterNet if installed, else ffmpeg afftdn; off; deepfilternet; afftdn.",
            {"enum": ["auto", "off", "deepfilternet", "afftdn"]},
        ),
        "compress": (B, "Gentle speech leveller (2:1) before loudness normalisation.", {}),
        "deess": (B, "ffmpeg deesser on the voice.", {}),
        "music": (S, "Path to a music bed (licence recorded in the take's manifest); empty = none.", {}),
        "music_duck_db": (F, "Music level under speech, in dB below the voice.", {"minimum": 0, "maximum": 40}),
        "joins": (
            S,
            "How the kept pieces join: crossfade = equal-power crossfade over the pieces' own handles (room tone never "
            "drops at a cut); roomtone = the cut.fade_ms fades with the take's own room tone under them; fade = the "
            "v0.1 fades to silence.",
            {"enum": ["crossfade", "roomtone", "fade"]},
        ),
        "crossfade_ms": (
            F,
            "Length of the equal-power crossfade at each join (ms), audio.joins = crossfade.",
            {"minimum": 2, "maximum": 30},
        ),
        "duck_hold": (
            F,
            "voice chain: pauses in the speech shorter than this (s) keep the music ducked, so the bed does not swell in "
            "every breath; 0 = release in every gap.",
            {"minimum": 0, "maximum": 10},
        ),
        "chain": (
            S,
            "voice = the measured voice finish chain (pre-gain to -23 LUFS, high-pass, de-plosive, conditional denoise, "
            "expander, EQ, de-esser, leveler, peak catcher, gain solve with a true-peak limiter; dynamics gates); "
            "simple = the v0.1 ffmpeg chain (high-pass, denoise, deess, compress, loudnorm).",
            {"enum": ["voice", "simple"]},
        ),
        "eq": (
            L,
            "voice chain: static EQ bells as [Hz, Q, gain dB], e.g. [[250, 1.0, -2.0]] for a 2 dB cut at 250 Hz. Flat by "
            "default: measure the take's band balance first (the bands in work/audio.json) before adding any.",
            {"items": {"type": L, "items": {"type": "number"}, "minItems": 3, "maxItems": 3}},
        ),
        "deplosive": (
            B,
            "voice chain: dip the band under 150 Hz when it bursts 6 dB over its own 95th percentile (p/b pops); "
            "vowels, whose fundamental lives in that band too, are not touched.",
            {},
        ),
        "expander": (
            B,
            "voice chain: downward expander (2:1, at most -8 dB) below 12 dB over the measured room tone; quieter "
            "pauses without a gate's chop.",
            {},
        ),
        "deesser": (
            B,
            "voice chain: split-band de-esser on the take's own sibilance band (found from its most sibilant frames), "
            "acting 6 dB under loud speech or where the band dominates the voice (an s), 3:1, at most -8 dB; the rest of "
            "the spectrum passes untouched. (audio.deess is the simple chain's.)",
            {},
        ),
        "level_lra": (
            F,
            "voice chain: slow VAD-gated gain riding before the compressor, toward this speech-only LRA in LU; "
            "timed words up to 0.5 s apart share a phrase ride, gain is capped at +-6 dB, and untimed audio is never "
            "ridden. 0 = off; 3-5 = on (4 is a natural, even spoken-voice target).",
            {"anyOf": [{"const": 0}, {"minimum": 3, "maximum": 5}]},
        ),
        "air_db": (
            F,
            "voice chain: optional high shelf at 10 kHz after the de-esser, lifting air above 10 kHz without lifting "
            "2-5 kHz presence. 0 = off; 1-2 dB = on.",
            {"anyOf": [{"const": 0}, {"minimum": 1, "maximum": 2}]},
        ),
        "warmth": (
            B,
            "voice chain: warmth, on by default: a broad bell (warmth_shelf_db) on the chest, centred at 1.25 x "
            "the voice's own median pitch (160-200 Hz; 160 Hz when no pitch is measurable), a mud cut at 300 Hz only on "
            "measured excess, and opt-in saturation and parallel compression (both 0 by default). qa's lowmid and boom "
            "gates keep it from turning boxy or boomy.",
            {},
        ),
        "warmth_guard": (
            B,
            "voice chain, with audio.warmth: measure the tentative chest bell and ease it when the voice is at risk of "
            "boom: its median pitch is below 110 Hz, its 150-400 Hz share is above -3 dB, its source or tentative "
            "sub-150 Hz share exceeds qa.max_boom, or the tentative rise exceeds QA's 1 dB source allowance. false "
            "always keeps the configured warmth_shelf_db.",
            {},
        ),
        "warmth_shelf_db": (
            F,
            "voice chain, with audio.warmth: the chest bell's gain (dB); 1.5-3 is tasteful.",
            {"minimum": 0, "maximum": 4},
        ),
        "warmth_mud_cut": (
            B,
            "voice chain, with audio.warmth: cut at 300 Hz when the 150-400 Hz share sits more than 1 dB over the "
            "source's (at most 4 dB).",
            {},
        ),
        "warmth_saturation": (
            F,
            "voice chain, with audio.warmth: light tube-style saturation (wet share 0-1; 4x oversampled, no aliasing); "
            "0 = off. 0.2-0.4 adds richness.",
            {"minimum": 0, "maximum": 1},
        ),
        "warmth_parallel": (
            F,
            "voice chain, with audio.warmth: parallel (New York) compression, the share of a fast 4:1 copy mixed under "
            "the voice (0-1); 0 = off.",
            {"minimum": 0, "maximum": 1},
        ),
        "tone_match": (
            B,
            "voice chain: when the processed voice comes out brighter than its source (energy above 5 kHz, more than "
            "0.5 dB over), a high shelf takes the excess back (at most 4 dB). Never boosts; the chain has no presence "
            "or treble boost unless audio.eq adds one.",
            {},
        ),
        "duck_db": (
            F,
            "voice chain: how far the music bed dips while the voice speaks (dB); between phrases it sits "
            "music_duck_db - duck_db under the voice.",
            {"minimum": 0, "maximum": 40},
        ),
        "duck_attack": (F, "voice chain: music ducking attack (s).", {"minimum": 0.001, "maximum": 2}),
        "duck_release": (F, "voice chain: music ducking release (s).", {"minimum": 0.01, "maximum": 5}),
    },
    "sound": {
        "library": (
            S,
            "Folder of your own music, ambience and SFX (searched recursively); each audio needs a <name>.licence.json "
            "next to it (licence, source, author, title, kind, optional mood, bpm, beat0). Empty = the bundled CC0 "
            "starter pack only.",
            {},
        ),
        "music": (
            S,
            'The music bed: "auto" = chosen per section (intro / body / outro) by mood and tempo from the library and '
            'the starter pack; "none" = no music; or a track id (a licence file\'s id, else the name without its '
            "extension) for the whole video.",
            {"pattern": "^[a-z0-9][a-z0-9._-]{0,63}$"},
        ),
        "music_mood": (
            S,
            "The mood the bed is chosen for; auto = an upbeat intro, a calm body and a warm outro.",
            {"enum": ["auto", "calm", "warm", "upbeat", "focus"]},
        ),
        "music_sections": (
            B,
            "Let the intro and outro have their own track (they change only when another track clearly fits better); "
            "false = one track for the whole video.",
            {},
        ),
        "music_where": (
            S,
            "Where the music plays: all = the whole video; bookends = under the intro and the outro only (the body gets "
            "none; the bed fades out in the first word gap after the intro and back in for the outro; an edit under 60 "
            "s gets no music).",
            {"enum": ["all", "bookends"]},
        ),
        "bookend_max_s": (
            F,
            "With music_where = bookends: the intro and the outro last at most this long (s).",
            {"minimum": 8, "maximum": 60},
        ),
        "music_under_db": (
            F,
            "How far the music sits under the voice while it speaks (dB; 18-25 is the usual range; talking-head and "
            "screen-tutorial default to 24).",
            {"minimum": 12, "maximum": 40},
        ),
        "music_gap_db": (
            F,
            "How far the music sits under the voice's loudness in the gaps between phrases (dB); the duck is "
            "music_under_db - music_gap_db (attack, release and hold: audio.duck_*). At least 10 keeps the gaps under "
            "the loudness gate's relative threshold; more than music_under_db is clamped to it, with a notice.",
            {"minimum": 0, "maximum": 30},
        ),
        "beat_align": (
            B,
            "Start each section's track on the phase that puts one of its beats on the crossfade (beats from the "
            "licence file's bpm and beat0, else a built-in beat tracker).",
            {},
        ),
        "ambience": (
            S,
            "A continuous room bed in gaps, ducked another 24 dB under actual speech, so no cut drops to digital "
            "silence: auto = the take's own room tone when it is within 12 dB of the level, else the pack's room air; "
            "roomtone; pack; none.",
            {"enum": ["auto", "roomtone", "pack", "none"]},
        ),
        "ambience_db": (
            F,
            "Level of the ambience bed in gaps (dBFS RMS per channel; base defaults to -58, just below the -55 "
            "pause-floor ceiling).",
            {"minimum": -60, "maximum": -40},
        ),
        "sfx": (
            S,
            "Sound design on the picture-event groups allowed by sfx_on. Taste rule: sound supports, never distracts. "
            "subtle uses soft whooshes and clicks; energetic also supports push-ins and Ken Burns moves; off.",
            {"enum": ["subtle", "energetic", "off"]},
        ),
        "sfx_on": (
            L,
            "Picture-event groups allowed to carry SFX: graphics, transitions (camera-overlay entrances), or moves "
            "(punch-ins, push-ins and Ken Burns). The default is graphics only; camera moves stay silent.",
            {"items": {"type": S, "enum": ["graphics", "transitions", "moves"]}, "uniqueItems": True},
        ),
        "sfx_max_per_min": (
            I,
            "At most this many SFX in any 60 s (base defaults to 1; 0 = the style's: subtle 4, energetic 8).",
            {"minimum": 0, "maximum": 30},
        ),
        "sfx_mute": (
            L,
            'SFX decision ids to leave out (from the review pack, e.g. "sfx:0123456789").',
            {"items": {"type": S, "pattern": "^sfx:[0-9a-f]{10,64}(-[0-9]+)?$"}},
        ),
    },
    "matte": {
        "enabled": (
            B,
            "Make soft subject alpha only for the output ranges consumed by bokeh or cut-out camera overlays "
            "(work/matte/<range>.mkv); heavy (see matte.engine).",
            {},
        ),
        "stride": (
            [S, I],
            "Matte inference spacing: 1 = every frame; 2 or 3 = infer keyframes and reconstruct intervening low-resolution "
            "alpha with OpenCV DIS optical flow before the existing temporal filter. A reconstructed frame whose two "
            "warped neighbours disagree above 0.12 at the 95th percentile is inferred exactly. auto uses 1 when analyze "
            "activity is at least 0.08 or normalized face-track speed is at least 0.08/s; 3 when available measures are "
            "at most 0.012 and 0.015/s respectively; otherwise 2.",
            {"enum": ["auto", 1, 2, 3]},
        ),
        "refine": (
            S,
            "Experimental, off by default: on the benchmark clip it does not lower bokeh_band_range (worse on the benchmark windows) and leaves visible seams and "
            "carved holes on the head, hands and shoulders. Alpha refinement before the matte is stored: colour = re-estimate the soft band from the local subject and "
            "background colours of the frame (for coarse, low-resolution mattes); off = the engine's alpha as it is; "
            "auto = colour over a coarse engine (matte/mediapipe), off over every other (BiRefNet's alphas and cache keys "
            "stay as they were).",
            {"enum": ["auto", "off", "colour"]},
        ),
    },
    "skin": {
        "enabled": (
            B,
            "Very faint deterministic skin evening on the camera's face (frequency separation, guided filter, redness "
            "pull; never generative). Writes the mezzanine unless bokeh is also on. Needs the face extra and "
            "rushes models fetch mediapipe-face-landmarker (mediapipe-selfie-multiclass sharpens the mask).",
            {},
        ),
        "rushes": (
            S,
            "Which ingest role carries the presenter face: auto = the separate cam rush when present, otherwise the "
            "main talking-head rush; main or cam pins that role. Layout and camera overlays consume the matching "
            "retouched pieces.",
            {"enum": ["auto", "main", "cam"]},
        ),
        "strength": (
            F,
            "skin: blend of the retouch (0 = untouched; 0.5 faint, 0.8 the most). Pores and the high-frequency band are "
            "never changed at any strength. Capped at 0.8: above it the evening's frame-to-frame shimmer on talking "
            "footage exceeds the 0.25/255 qa limit.",
            {"minimum": 0, "maximum": 0.8},
        ),
        "redness": (
            F,
            "skin: share of a red spot's excess a* (over the surrounding skin) removed at full strength.",
            {"minimum": 0, "maximum": 1},
        ),
        "protect_beard": (
            B,
            "skin: keep the jaw, chin and moustache region out of tone evening (a generic full-beard prior); the hair guard "
            "already keeps stubble untouched.",
            {},
        ),
    },
    "bokeh": {
        "enabled": (
            B,
            "Blur the background behind the subject like a fast lens (clean plate, disc kernels in linear light, edge "
            "decontamination; the subject's pixels are never changed). Uses full-frame presenter spans only when a "
            "take has a separate camera; camera overlays keep their recorded background. Needs matte.enabled; without "
            "a matte it reports needs matte and skips without failing. Depth comes from depth.engine (flat by default).",
            {},
        ),
        "strength": (
            F,
            "bokeh: the largest blur disc's diameter as a share of 2.5 % of the frame width (0 = no blur, 0.8 a fast "
            "lens at about a metre, 1.0 stronger).",
            {"minimum": 0, "maximum": 1.5},
        ),
        "keep_sharp": (
            F,
            "bokeh with a depth engine: objects nearer than the subject by more than this share of the subject-to-"
            "background depth span stay sharp (a microphone, a desk edge); unused with depth.engine = flat.",
            {"minimum": 0, "maximum": 1},
        ),
        "grain": (
            B,
            "bokeh: add the camera's own noise (measured on flat background) back where the blur removed it, so the "
            "background does not look plastic next to the face.",
            {},
        ),
        "face_sharpen": (
            F,
            "bokeh: a very gentle unsharp mask on the face (fine detail only, clipped; never a model). 0 = off; 0.35 is "
            "a typical gentle value. It is the only change bokeh may make to the subject.",
            {"minimum": 0, "maximum": 1},
        ),
    },
    "cards": {
        "enabled": (
            B,
            "Experimental, off by default: show named local HTML, screenshot, or network page captures as tilted "
            "source cards over a blurred, dim A-roll plate. Browser capture needs the optional cards extra and "
            "Chromium; network capture is Linux-only.",
            {},
        ),
        "tilt_deg": (F, "Clockwise source-card tilt in degrees.", {"minimum": 3, "maximum": 6}),
        "min_s": (F, "Minimum source-card duration in seconds.", {"minimum": 3, "maximum": 6}),
        "max_s": (F, "Maximum source-card duration in seconds.", {"minimum": 3, "maximum": 6}),
        "accent": (
            S,
            "Marker-sweep accent as a six-digit CSS hex colour.",
            {"pattern": "^#[0-9a-fA-F]{6}$"},
        ),
        "sources": (
            L,
            "Named sources: each entry has an HTTP(S) URL and the phrase that triggers its card. An optional local "
            "html or screenshot path supplies offline material; without one, the URL is captured from the network "
            "on Linux.",
            {
                "items": {
                    "type": D,
                    "additionalProperties": False,
                    "required": ["url"],
                    "not": {"required": ["html", "screenshot"]},
                    "properties": {
                        "url": {"type": S, "pattern": "^https?://"},
                        "phrase": {"type": S, "minLength": 1},
                        "trigger": {"type": S, "minLength": 1},
                        "html": {"type": S, "minLength": 1},
                        "screenshot": {"type": S, "minLength": 1},
                    },
                    "anyOf": [{"required": ["phrase"]}, {"required": ["trigger"]}],
                }
            },
        ),
    },
    "graphics": {
        "enabled": (
            B,
            "Designed cards (lower third, link cards, chapter cards, subscribe, end card) rendered as alpha clips by the graphics "
            "engine (HyperFrames: Node >= 22.19 and `rushes tools install hyperframes`) and placed clear of the face.",
            {},
        ),
        "style": (S, "Template style used for rule cues: <kind>/<style> (built-in: clean).", {}),
        "lower_third": (
            D,
            'Lower third: template ("" = none), at = "first_sentence" or "off", title (empty = the brand name), subtitle.',
            {
                "additionalProperties": False,
                "properties": {
                    "template": {"type": S},
                    "at": {"type": S, "enum": ["first_sentence", "off"]},
                    "title": {"type": S},
                    "subtitle": {"type": S},
                },
            },
        ),
        "link_cards": (B, "Show a link card when a phrase in graphics.links is spoken (once per link).", {}),
        "links": (
            D,
            'Spoken phrase -> {label, url}, e.g. "the docs" = { label = "Docs", url = "https://example.org/docs" }; '
            "the card shows the label and the address without its scheme.",
            {
                "additionalProperties": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["url"],
                    "properties": {"label": {"type": S}, "url": {"type": S}},
                }
            },
        ),
        "chapter_cards": (B, "Show a chapter card at each chapter after the first.", {}),
        "subscribe": (
            B,
            "Show one silent, subtle subscribe-and-bell click animation after value has landed, clear of B-roll and other graphics.",
            {},
        ),
        "end_card": (
            D,
            'End card over the last graphics.hold seconds: template ("" = none), title, subtitle.',
            {
                "additionalProperties": False,
                "properties": {"template": {"type": S}, "title": {"type": S}, "subtitle": {"type": S}},
            },
        ),
        "min_gap": (F, "Seconds at least between two link cards (a mention too soon waits for the next one).", {"minimum": 0}),
        "hold": (F, "Seconds a card stays, clamped to its template's hold window.", {"minimum": 0.5, "maximum": 60}),
    },
    "broll": {
        "enabled": (
            B,
            "broll: lay the inserts of broll.inserts over the A-roll where their phrases are spoken (the voice goes "
            "on). Nothing happens without inserts.",
            {},
        ),
        "inserts": (
            D,
            "Insert name -> { file, phrases, kind, min_s, max_s, min_read_s, window, at_s, years, cumulative, "
            'playback, overrun, layout, transition_s }, e.g. "map" = { file = "screen-*", phrases = ["the map"] }. '
            "file: glob in the take folder (kept out of ingest.main and ingest.cam); phrases: spoken words that place "
            "it (case-insensitive, the last word a prefix); kind: data (a chart or map to read: stays up min_read_s, "
            "eased in and out) or footage; min_s / max_s: span length (default 4 / 14); min_read_s: a data span runs "
            "on through the next sentences to at least this, or is left out (default 8 for data, -1 = default); "
            "window: which part of the clip shows: auto (a time hint, a spoken year, the end of a cumulative "
            "animation, else the start), start or end; at_s: clip second the window starts at (-1 = none); years: "
            "[first, last] year the clip runs through, so a spoken year or decade picks the window; cumulative: the "
            "animation builds up to its end (auto shows the end); playback: restart (from the clip start each time) "
            "or continue; overrun: hold (freeze the last frame), slow (stretch the window down to half speed, then "
            "hold) or loop (crossfaded); layout: screen+cam (the speaker in the camoverlay card over it) or screen "
            "(B-roll only); transition_s: this insert's crossfade (data: 1 s eased; -1 = default).",
            {
                "additionalProperties": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["file", "phrases"],
                    "properties": {
                        "file": {"type": S},
                        "phrases": {"type": L, "items": {"type": S}},
                        "min_s": {"type": F, "minimum": 0.5},
                        "max_s": {"type": F, "minimum": 0.5},
                        "kind": {"type": S, "enum": ["data", "footage"]},
                        "min_read_s": {"type": F, "minimum": -1},
                        "window": {"type": S, "enum": ["auto", "start", "end"]},
                        "at_s": {"type": F, "minimum": -1},
                        "years": {"type": L, "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                        "cumulative": {"type": B},
                        "transition_s": {"type": F, "minimum": -1, "maximum": 3},
                        "playback": {"type": S, "enum": ["restart", "continue"]},
                        "overrun": {"type": S, "enum": ["hold", "slow", "loop"]},
                        "layout": {"type": S, "enum": ["screen+cam", "screen"]},
                    },
                }
            },
        ),
        "max_per_min": (F, "broll: at most this many spans start in any 60 s (0 = no cap).", {"minimum": 0, "maximum": 30}),
        "min_gap_s": (F, "broll: seconds at least between the end of one span and the start of the next.", {"minimum": 0}),
        "lead_s": (F, "broll: a span starts this long before its phrase.", {"minimum": 0, "maximum": 2}),
        "merge_gap_s": (F, "broll: spans of one insert this close (or overlapping) become one.", {"minimum": 0}),
        "join_guard_s": (
            F,
            "broll: a span never starts within this many seconds of a cut join (it moves to just after it).",
            {"minimum": 0, "maximum": 2},
        ),
        "transition_s": (F, "broll: crossfade in and out of each span (seconds, inside the span).", {"minimum": 0, "maximum": 2}),
    },
    "layout": {
        "enabled": (
            B,
            "layout: presenter appearances in a screen recording with a camera rush: the camera full frame (face) at "
            "the hook, opinions, section edges and the close, the screen with the camera card elsewhere. Off in base "
            "(a talking-head take is the face throughout); on in screen-tutorial.",
            {},
        ),
        "mode": (
            S,
            "layout: auto (solve the beats), screen (never the full-frame face) or face (always, where allowed).",
            {"enum": ["auto", "screen", "face"]},
        ),
        "share": (
            F,
            "layout: target share of the runtime on the full-frame face (reference explainer 0.11; a creator's own channel ~0.33).",
            {"minimum": 0, "maximum": 1},
        ),
        "share_band": (F, "layout: a share further than this from layout.share is a qa notice.", {"minimum": 0, "maximum": 1}),
        "min_s": (F, "layout: shortest face beat (seconds; whole sentences).", {"minimum": 0.5, "maximum": 60}),
        "max_s": (
            F,
            "layout: longest face beat (seconds; a longer sentence stays on the screen).",
            {"minimum": 1, "maximum": 300},
        ),
        "target_gap_s": (
            F,
            "layout: typical screen stretch between two beats; the secondary spacing cost uses spread*x^2 + x^4/4, where x is stretch / target_gap_s.",
            {"minimum": 1, "maximum": 600},
        ),
        "spread": (
            F,
            "layout: relative quadratic weight for spreading beats among equally cue-valued plans: each screen stretch costs spread*x^2 + x^4/4, so higher values put more pressure on uneven gaps.",
            {"minimum": 0, "maximum": 100},
        ),
        "max_screen_s": (
            F,
            "layout: never longer than this without the face, wherever a sentence allows it.",
            {"minimum": 5, "maximum": 3600},
        ),
        "min_screen_s": (
            F,
            "layout: no two beats closer than this (seconds of screen between them).",
            {"minimum": 0, "maximum": 120},
        ),
        "first_beat_s": (
            F,
            "layout: no face beat before this output time (the hook stays on the screen); 0 lets the face open the video.",
            {"minimum": 0},
        ),
        "hook_s": (
            F,
            "layout: with first_beat_s = 0, sentences starting in the first hook_s seconds count as the hook (a face cue).",
            {"minimum": 0, "maximum": 120},
        ),
        "outro_share": (
            F,
            "layout: the close is the last outro_share of the runtime (a face cue).",
            {"minimum": 0, "maximum": 0.5},
        ),
        "close_beat": (B, "layout: the close always gets one face beat (the best allowed sentence in it).", {}),
        "busy": (
            F,
            "layout: screen activity (analyze, mean frame difference 0-1) above this means the screen is busy: stay on it.",
            {"minimum": 0, "maximum": 1},
        ),
        "face_height": (
            F,
            "layout: chest-up framing: the face is this share of the full-frame crop's height (0 = the whole camera picture).",
            {"minimum": 0, "maximum": 0.9},
        ),
        "transition": (
            S,
            "layout: crossfade, or morph (the camoverlay card grows into the full frame; needs camoverlay on).",
            {"enum": ["crossfade", "morph"]},
        ),
        "transition_s": (F, "layout: crossfade or morph length (seconds, inside the beat).", {"minimum": 0, "maximum": 2}),
        "opinion": (
            L,
            "layout: phrases that mark an opinion or a personal line (face cue; whole words, case-insensitive; your language's own).",
            {"items": {"type": S}},
        ),
        "address": (
            L,
            "layout: words of direct address (a weak face cue, ignored when the sentence is about the screen).",
            {"items": {"type": S}},
        ),
        "demo": (
            L,
            "layout: phrases that point at the screen (stay on the screen, strongly so while the screen is busy).",
            {"items": {"type": S}},
        ),
        "cta": (L, "layout: call-to-action phrases (face cue).", {"items": {"type": S}}),
        "visual": (
            L,
            "layout: phrases that need the picture (a quote, a list, a figure); numbers and quotation marks count too.",
            {"items": {"type": S}},
        ),
    },
    "screen": {
        "reframe": (
            S,
            "Screen layouts: auto removes stable browser/OS chrome and follows readable cursor, changed-region, OCR "
            "and transcript salience with held framings and eased pans; off leaves screen framing unchanged.",
            {"enum": ["auto", "off"]},
        ),
        "max_zoom": (
            F,
            "Largest absolute screen zoom. Auto also clamps this for source resolution; 2.5 is intended for 4K "
            "screen captures, which tolerate more upscale than camera footage.",
            {"minimum": 1, "maximum": 4},
        ),
        "crop_chrome": (
            B,
            "Crop stable browser tab/address/bookmark bars, window title bars and OS taskbars before choosing the "
            "salient screen region. The crop keeps the source/output aspect inside the detected content rectangle.",
            {},
        ),
    },
    "moves": {
        "style": (
            S,
            "moves: camera moves on the base picture (never on overlays or captions), placed only on what the speaker "
            "stresses (key points, numbers, turns, punchlines): subtle (slow push-ins, gentle punch-ins), energetic "
            "(bigger, more often) or off. Each style is a preset of scale ranges, durations, max_per_min, min_gap_s, "
            "min_salience and max_upscale.",
            {"enum": ["subtle", "energetic", "off"]},
        ),
        "cover_screen_cuts": (
            B,
            "moves: cover every edit cut between screen shots, outside max_per_min and min_gap_s: alternate a small "
            "screen reframe (plus a camera-card pop when the card is present), or crossfade when no safe reframe fits.",
            {},
        ),
        "max_per_min": (
            F,
            "moves: at most this many moves (punch-ins, push-ins, Ken Burns) in any 60 s. 0 = the style's preset "
            "(subtle 3, energetic 6).",
            {"minimum": 0, "maximum": 30},
        ),
        "min_gap_s": (
            F,
            "moves: least seconds between the starts of two moves. 0 = the style's preset (subtle 12, energetic 6).",
            {"minimum": 0, "maximum": 120},
        ),
        "min_salience": (
            F,
            "moves: the least salience (work/salience.json score, plus up to 0.15 for a pause, loudness or pitch peak) a "
            "sentence needs to get a move. Higher = fewer, stronger moments. 0 = the style's preset (subtle 0.5, "
            "energetic 0.4).",
            {"minimum": 0, "maximum": 1},
        ),
        "max_upscale": (
            F,
            "moves: the largest effective upscale (scale / source pixels per output pixel) a move may add past the "
            "source resolution; qa fails above it. 0 = the style's preset (subtle 1.10, energetic 1.15). A 4K source "
            "on a 1080p master has 2x headroom, so its moves stay lossless.",
            {"minimum": 0, "maximum": 2},
        ),
        "over_headroom": (
            S,
            "moves: cap (scale at most headroom x max_upscale) or warn (keep the planned scale; qa reports the "
            "upscale and fails above max_upscale).",
            {"enum": ["cap", "warn"]},
        ),
    },
    "camoverlay": {
        "enabled": (
            B,
            "Place the camera over the screen in a bottom corner that keeps clear of the action (screen formats); "
            "registered as overlays so graphics and captions avoid it. Replaces picture.layout = pip when on.",
            {},
        ),
        "consistent": (
            B,
            "Choose one face-relative crop, size and corner for the take. Automatic placement changes only after at "
            "least 20 seconds of sustained obstruction, through a recorded eased transition.",
            {},
        ),
        "style": (
            S,
            "camoverlay: rounded (rounded frame), circle, or cutout (the person without the room; needs the matte "
            "stage, falls back to rounded per sentence group without one).",
            {"enum": ["rounded", "circle", "cutout"]},
        ),
        "corner": (
            S,
            "camoverlay: auto chooses the duration-weighted calmer take-wide corner when consistent is true; with "
            "consistent false it follows face yaw per sentence group and uses screen busyness as the frontal tie-break; "
            "an explicit corner pins the overlay so busyness never moves or hides it. left and right mean the "
            "corresponding bottom corner.",
            {"enum": ["auto", "bottom-left", "bottom-right", "top-left", "top-right", "left", "right"]},
        ),
        "size": (
            F,
            "camoverlay: overlay width as a share of the frame width (a circle is 0.7 x this across).",
            {"minimum": 0.05, "maximum": 0.6},
        ),
        "margin": (F, "camoverlay: gap to the frame edges as a share of the frame width.", {"minimum": 0, "maximum": 0.2}),
        "face_share": (
            F,
            "camoverlay: face height as a share of the rounded frame's height (the framing is relative to the face).",
            {"minimum": 0.1, "maximum": 0.9},
        ),
        "busy": (
            F,
            "camoverlay: corner score (edge density + 4 x frame difference, 0..5) above which the corner under the "
            "overlay counts as busy.",
            {"minimum": 0, "maximum": 5},
        ),
        "calm_ratio": (
            F,
            "camoverlay: the overlay moves only when the other corner scores below this share of its own.",
            {"minimum": 0, "maximum": 1},
        ),
        "min_dwell": (
            F,
            "camoverlay: seconds the overlay stays in a corner before it may move (moves happen only between sentence groups).",
            {"minimum": 0},
        ),
        "hide_busy": (
            F,
            "camoverlay: when both corners score above this, the overlay ducks out for that sentence group.",
            {"minimum": 0},
        ),
        "morph_s": (F, "camoverlay: seconds of the eased pop in and out.", {"minimum": 0, "maximum": 2}),
        "shadow": (B, "camoverlay: soft two-layer drop shadow under the overlay.", {}),
        "keep_foreground": (
            S,
            "cutout: auto builds a rush-cached static mask from consistently segmented foreground attached to the "
            "presenter (for example a desk microphone), unions it into every scoped overlay alpha and clamps that "
            "region over time; off uses the matte unchanged.",
            {"enum": ["auto", "off"]},
        ),
    },
    "captions": {
        "mode": (
            S,
            "running = full readable captions (the existing default); emphasis = sparse exact spoken-word cards; off = no captions.",
            {"enum": ["running", "emphasis", "off"]},
        ),
        "burn": (B, "Burn captions into the master.", {}),
        "clean_repeats": (
            B,
            "Conservative stutter cleanup: only for resolved English (configured English, or the detected language "
            "when transcribe.language is auto), collapse an immediate case-insensitive repeat of a, an, the, and, "
            "but, or, I, we, he, she, they, our or your (never prepositions, so, it, you or my, which can "
            "legitimately double: sign in in Chrome). Both tokens "
            "must be punctuation-free, in the same cue and sentence, no more than 0.3 s apart, with no edit cut "
            "between them. Every other word is kept. Caption text overrides stay verbatim.",
            {},
        ),
        "style": (
            S,
            "clean = phrase appears; highlight = active word emphasised (vertical formats).",
            {"enum": ["clean", "highlight"]},
        ),
        "max_chars": (I, "Maximum characters per caption line.", {"minimum": 8, "maximum": 80}),
        "lines": (I, "Lines per caption (1 or 2).", {"minimum": 1, "maximum": 2}),
        "size": (F, "Font size as a share of the frame height.", {"minimum": 0.01, "maximum": 0.2}),
        "position": (
            F,
            "Baseline of the last line as a share of the frame height from the top.",
            {"minimum": 0.1, "maximum": 0.98},
        ),
        "outline": (F, "Outline width as a share of the font size.", {"minimum": 0, "maximum": 0.3}),
        "bold": (B, "Bold captions (the whole line; the highlight style still changes colour only).", {}),
        "shadow": (
            F,
            "Soft drop shadow depth as a share of the font size (0 = none); with the outline it keeps white text readable "
            "over bright backgrounds.",
            {"minimum": 0, "maximum": 0.3},
        ),
        "box": (
            F,
            "Opacity of a translucent dark box behind each caption line (0 = no box: the soft outline and shadow only).",
            {"minimum": 0, "maximum": 1},
        ),
        "srt": (B, "Write captions.srt for platform caption tracks.", {}),
        "vtt": (B, "Write captions.vtt.", {}),
        "max_cps": (
            F,
            "Maximum reading speed in characters per second (spaces count): short cues extend into the gap or merge with "
            "a neighbour to meet it; a cue whose speech is faster still is flagged fast. qa gate caption_timing.",
            {"minimum": 5},
        ),
        "min_duration": (
            F,
            "Shortest caption cue (s); shorter cues extend into the gap or merge.",
            {"minimum": 0.1, "maximum": 5},
        ),
        "max_duration": (F, "Longest caption cue (s); longer cues split.", {"minimum": 1, "maximum": 30}),
        "min_gap_frames": (I, "Smallest gap between consecutive cues, in output frames.", {"minimum": 0, "maximum": 30}),
        "pause_split": (F, "A pause longer than this (s) ends a caption phrase.", {"minimum": 0.1, "maximum": 5}),
        "max_late": (
            F,
            "Longest a cue may start after its first word (s); past it the previous cue gives way (ends early, flagged "
            "short). qa gate caption_timing.",
            {"minimum": 0, "maximum": 2},
        ),
        "place": (
            S,
            "auto = each cue takes the first baseline clear of faces, registered overlays and busy UI (position, then "
            "candidates); off = every cue at position.",
            {"enum": ["auto", "off"]},
        ),
        "candidates": (
            L,
            "Alternative baselines (shares of the frame height) tried after position, in order.",
            {"items": {"type": F, "minimum": 0.1, "maximum": 0.98}},
        ),
        "busy": (
            F,
            "Share of strong-edge pixels behind the caption above which the spot counts as busy UI (screen content only).",
            {"minimum": 0, "maximum": 1},
        ),
        "halo_above": (
            F,
            "Mean background luma (0-255) behind the caption above which it gets a soft dark halo instead of the plain outline.",
            {"minimum": 0, "maximum": 255},
        ),
        "emphasis_build": (B, "Emphasis mode: reveal the exact phrase one spoken word at a time.", {}),
        "emphasis_overlays": (
            B,
            "Emphasis mode: allow a card during graphics cards or B-roll; false keeps those picture moments clear.",
            {},
        ),
        "emphasis_max_per_min": (
            F,
            "Emphasis mode: maximum cards per minute of edited runtime (the total is rounded down, with one allowed in a short edit).",
            {"minimum": 0, "maximum": 12},
        ),
        "emphasis_min_gap": (F, "Emphasis mode: minimum seconds between card starts.", {"minimum": 0, "maximum": 600}),
    },
    "intro": {
        "place": (
            S,
            "Where the intro sting plays: start keeps the existing head placement; after_hook opens on a complete "
            "spoken hook, then inserts the sting at a sentence and word boundary (falling back to start for a short edit).",
            {"enum": ["start", "after_hook"]},
        ),
    },
    "render": {
        "width": (I, "Master width in pixels.", {"minimum": 16, "maximum": 7680}),
        "height": (I, "Master height in pixels.", {"minimum": 16, "maximum": 4320}),
        "fps": (F, "Master frame rate; 0 = keep the source rate.", {"minimum": 0, "maximum": 240}),
        "audio_bitrate": (S, "AAC bitrate of the master (stereo; YouTube recommends 384k).", {}),
        "intro": (S, "Path to an intro clip joined before the edit (empty = none).", {}),
        "outro": (S, "Path to an outro clip joined after the edit (empty = none).", {}),
        "bumper_transition_s": (
            F,
            "Picture dissolve and presenter-tail overlap at intro/outro sting edges (s); 0 explicitly asks for hard cuts.",
            {"minimum": 0, "maximum": 1},
        ),
        "export_timeline": (
            B,
            "Also write an editable timeline (OpenTimelineIO .otio when installed, else an EDL) next to the master.",
            {},
        ),
        "mezzanine": (
            S,
            "Codec of the per-piece mezzanine and the composite window parts: ffv1 (lossless, in Matroska) or prores "
            "(ProRes 422 HQ, near-lossless, adds one generation). The delivery encode is the only lossy one with ffv1.",
            {"enum": ["ffv1", "prores"]},
        ),
        "keep_mezzanine": (
            B,
            "Keep work/mezz/ and work/render/ (mezzanine pieces, window parts, joined picture) after the master passes "
            "QA; false deletes them to bound disk use (the range cache still serves heavy stages on a re-run).",
            {},
        ),
    },
    "qa": {
        "loudness_tolerance": (F, "Master integrated loudness must be within this many LU of the target.", {"minimum": 0}),
        "max_true_peak": (
            [F, S],
            'Master true peak must be at or below this (dBTP), or "platform": the first listed platform\'s '
            "true_peak_dbtp (youtube: -1.0).",
            {"maximum": 0, "pattern": "^platform$"},
        ),
        "max_black": (F, "Longest allowed black run (s) outside the last 3 s.", {"minimum": 0}),
        "max_freeze": (F, "Longest allowed frozen-picture run (s); 0 = do not check.", {"minimum": 0}),
        "av_sync_ms": (F, "Maximum audio/video duration difference (ms).", {"minimum": 0}),
        "max_pause": (F, "Longest pause left between words in the master (s).", {"minimum": 0}),
        "min_tail_s": (
            F,
            "edges_clean gate: the master runs at least this long (s) after its last word, so it never ends on the word.",
            {"minimum": 0},
        ),
        "min_lead_s": (
            F,
            "edges_clean gate and cut planner: minimum seconds before the first word; the planner pads when the source has less room.",
            {"minimum": 0, "maximum": 5},
        ),
        "caption_min_contrast": (
            F,
            "captions_render gate: minimum measured contrast of an emphasis card's glyphs against its backing plate.",
            {"minimum": 1, "maximum": 21},
        ),
        "contact_sheet": (B, "Write out/contact.jpg (one frame every few seconds) for a quick human or model glance.", {}),
        "warn_only": (L, "Gate names that warn instead of failing.", {"items": {"type": S}}),
        "min_crest": (
            F,
            "Voice chain crest gate: the voice's crest (sample peak and 400 ms window median over speech RMS) must be at "
            "least this (dB). Natural speech is 13-16; limiter-flattened speech 8-10.",
            {"minimum": 0},
        ),
        "max_limiter_share": (
            F,
            "Voice chain limiter gate: the master limiter may be in gain reduction (> 0.5 dB) at most this share of the "
            "time (0.05 = 5 %).",
            {"minimum": 0, "maximum": 1},
        ),
        "max_harshness": (
            F,
            "Harshness gate: the finished voice (work/voice_bus.wav) may be at most this many dB brighter than its source voice (speech "
            "energy above 5 kHz relative to the whole band).",
            {"minimum": 0},
        ),
        "max_lowmid": (
            F,
            "Low-mid gate: the finished voice's 150-400 Hz share (relative to the whole band) within this many dB of "
            "its source's, either way.",
            {"minimum": 0},
        ),
        "max_boom": (
            F,
            "Boom gate: the finished voice's share under 150 Hz (dB relative to the whole band) at most this, unless "
            "it is no more than 1 dB over its source's.",
            {"maximum": 0},
        ),
        "max_pause_floor": (
            F,
            "Voice chain pause-floor gate: room tone in the pauses (10th percentile of frames 120 ms from any word) "
            "must be at or below this (dBFS, per channel: the stereo mix and the delivered master carry the voice centred, "
            "3 dB under its mono level).",
            {"maximum": 0},
        ),
        "matte_stability": (
            F,
            "matte_stability gate: the most a piece's matte may flicker, as the mean share of pixels whose alpha crosses "
            "0.5 per frame on static-camera frames (0.010 = 1 %).",
            {"minimum": 0, "maximum": 1},
        ),
        "matte_min_area": (
            F,
            "matte_empty gate: the least share of the frame the subject must cover (alpha >= 0.5) on frames where the "
            "face track has a face.",
            {"minimum": 0, "maximum": 1},
        ),
        "overlay_margin": (
            F,
            "overlay_safe gate: every overlay (camera picture-in-picture, graphics) keeps at least this share of the "
            "frame clear on each side, measured on its visible part (a camera card's shadow room may reach the edge); "
            "vertical masters also keep clear of each vertical platform's UI bands.",
            {"minimum": 0, "maximum": 0.25},
        ),
        "overlay_min_variance": (
            F,
            "overlays_not_blank gate: minimum greyscale variance inside a visible graphics box at its sampled frames.",
            {"minimum": 0},
        ),
        "overlay_min_edge_density": (
            F,
            "overlays_not_blank gate: minimum share of strong horizontal or vertical detail edges inside a visible graphics box.",
            {"minimum": 0, "maximum": 1},
        ),
        "min_vmaf": (
            F,
            "VMAF (only when ffmpeg has libvmaf; informational, never a gate): qa.json info.vmaf flags below_threshold "
            "when the lowest VMAF of any mezzanine piece against the same master frames is under this. Not measured "
            "when the fit gives the master another shape than the mezzanine.",
            {"minimum": 0, "maximum": 100},
        ),
    },
    "package": {
        "llm": (
            B,
            "Let the model tier (llm.provider: a detected local server first, then a configured hosted one) propose "
            "title variants, a description lead, tags and at least eight complementary thumbnail-copy candidates "
            "(all validated by code; rules otherwise).",
            {},
        ),
        "title": (S, "Fixed title (overrides generated titles). {topic} and {take} are substituted.", {}),
        "description": (S, "Description template. Fields: {lead} {chapters} {links} {hashtags} {credits}.", {}),
        "tags": (L, "Tags always added.", {"items": {"type": S}}),
        "hashtags": (L, "Hashtags always added (max 3 are used).", {"items": {"type": S}}),
        "category": (
            S,
            "Platform category id (YouTube: 22 People & Blogs, 27 Education, 28 Science & Technology, 20 Gaming).",
            {},
        ),
        "language": (S, "Default language of the metadata.", {}),
        "title_max": (I, "Maximum title length.", {"minimum": 10, "maximum": 100}),
    },
    "thumbnails": {
        "count": (I, "Number of thumbnail candidates.", {"minimum": 0, "maximum": 12}),
        "width": (I, "Thumbnail width.", {"minimum": 64}),
        "height": (I, "Thumbnail height.", {"minimum": 64}),
        "text": (S, 'Text on the thumbnail: a fixed string, "auto" (from the package stage) or "" for none.', {}),
        "max_words": (I, "Scorecard: maximum words of text.", {"minimum": 0}),
        "presenter_source": (
            S,
            "Presenter source for thumbnail cut-outs: auto prefers a dedicated camera rush with a usable face track, "
            "main uses the primary rush, and cam requests the camera but falls back to main when it is unavailable.",
            {"enum": ["auto", "main", "cam"]},
        ),
        "templates": (
            L,
            "Thumbnail templates, one per candidate in turn (<kind>/<style>). The professional built-ins are "
            "thumbnail/split (face over a dimmed screen card/grid), thumbnail/screen-callout (chrome-free 2-3x UI "
            "crop), and thumbnail/text-behind (reaction + transcript-backed number over screen context).",
            {"items": {"type": S}, "minItems": 1},
        ),
        "attempts": (
            I,
            "Maximum frame/crop/copy/grade combinations tried for each candidate. If none passes every gate, the "
            "best failed option is kept with a warning in thumbnails.json and the run log.",
            {"minimum": 1, "maximum": 24},
        ),
        "context_zoom": (
            L,
            "Minimum and maximum screen-context zoom. Chrome is removed before a salient crop in this 2-3x range is chosen.",
            {"items": {"type": F, "minimum": 2, "maximum": 3}, "minItems": 2, "maxItems": 2},
        ),
        "skin_finish": (
            F,
            "Subtle thumbnail-only frequency-separated skin finish with local Lab tone evening (0 = off; capped at "
            "0.2, pores retained, beard/eyes/brows/lips protected, never generative).",
            {"minimum": 0, "maximum": 0.2},
        ),
        "min_phash_distance": (
            I,
            "Minimum 64-bit perceptual-hash Hamming distance from an earlier candidate; lower refuses near-identical patterns.",
            {"minimum": 1, "maximum": 64},
        ),
        "face_range": (
            L,
            "Hard gate: presenter face height as a share of thumbnail height, [min, max] (professional default "
            "[0.40, 0.68]); the full face must also remain inside the frame with margin.",
            {"items": {"type": F, "minimum": 0, "maximum": 1}, "minItems": 2, "maxItems": 2},
        ),
        "min_contrast": (
            F,
            "Scorecard: minimum WCAG contrast of the text against the pixels behind its glyphs.",
            {"minimum": 1, "maximum": 21},
        ),
    },
    "shorts": {
        "enabled": (B, "Cut vertical Shorts from the master (false: none, and qa drops the mezzanine at once).", {}),
        "count": (I, "How many vertical clips to cut from the master (0 = none).", {"minimum": 0, "maximum": 10}),
        "min_s": (F, "Shortest clip (s).", {"minimum": 3}),
        "max_s": (F, "Longest clip (s).", {"minimum": 5}),
        "width": (I, "Clip width.", {"minimum": 16}),
        "height": (I, "Clip height.", {"minimum": 16}),
        "fit": (
            S,
            "How the landscape master fills the vertical frame: reframe = the master's picture (overlays, blur and "
            "retouch kept) cropped 9:16 on the face, overlays and captions re-placed for vertical; blur = the source "
            "letterboxed on a blurred fill; crop = a centre crop; pad = bars.",
            {"enum": ["reframe", "blur", "crop", "pad"]},
        ),
        "group_s": (
            F,
            "reframe: sentences are grouped until a group lasts this long; the crop holds still per group (s).",
            {"minimum": 0},
        ),
        "move_s": (
            F,
            "reframe: shortest eased move between groups (s); on an edit cut the crop reframes instantly.",
            {"minimum": 0.05},
        ),
        "max_speed": (
            F,
            "reframe: fastest crop move, in source frame widths per second (a longer ease when needed, else a cut).",
            {"exclusiveMinimum": 0},
        ),
        "target_lufs": (F, "Integrated loudness of each Short (LUFS), renormalised from the master's mix.", {"maximum": 0}),
        "true_peak": (F, "True-peak ceiling of each Short (dBTP).", {"maximum": 0}),
    },
    "publish": {
        "target": (S, "Where `rushes publish` uploads.", {"enum": ["youtube", "none"]}),
        "privacy": (
            S,
            "Upload privacy. Always sent explicitly and read back. public also needs --confirm-public on the command line.",
            {"enum": ["private", "unlisted", "public"]},
        ),
        "made_for_kids": (B, "selfDeclaredMadeForKids.", {}),
        "synthetic_media": (B, "containsSyntheticMedia (realistic altered or generated content).", {}),
        "paid_placement": (B, "Declares paid product placement.", {}),
        "publish_at": (S, "ISO 8601 time for a scheduled publish (privacy stays private until then).", {}),
        "playlist": (S, "Playlist id to add the upload to (empty = none).", {}),
    },
    "lint": {
        "banned": (L, "Regexes that must never appear in public text (titles, descriptions, captions).", {"items": {"type": S}}),
        "soft": (L, "Regexes that are reported for a second look but do not fail.", {"items": {"type": S}}),
        "proper": (
            D,
            "Spelling fixes applied to captions and metadata: lower-case word -> correct form.",
            {"additionalProperties": {"type": S}},
        ),
    },
    "review": {
        "signoff": (
            B,
            "Hold the final render until cut, look and package are signed off for the current stage keys "
            "(`rushes signoff`, docs/how-to/sign-off.md); `rushes run --no-signoff` overrides it for one run.",
            {},
        ),
    },
    "llm": {
        "provider": (
            S,
            "auto = a local OpenAI-compatible server when one answers on loopback (llm.base_url, then llm.local_urls), "
            "else deterministic only; none = deterministic only; openai-compatible = the server at llm.base_url "
            "(llama.cpp, Ollama, vLLM, LM Studio); openai; anthropic. With openai or anthropic a detected local server "
            "is still asked first.",
            {"enum": ["auto", "none", "openai-compatible", "openai", "anthropic"]},
        ),
        "base_url": (
            S,
            "Base URL for openai-compatible servers, e.g. http://127.0.0.1:8080/v1 (llama.cpp) or http://127.0.0.1:11434/v1 (Ollama).",
            {},
        ),
        "model": (S, "Model name sent to the provider.", {}),
        "detect": (
            B,
            "Look for a local OpenAI-compatible server on loopback (one GET /models per candidate, cached per run). "
            "false: never probe. RUSHES_LLM_DETECT=0 turns it off for a process.",
            {},
        ),
        "local_urls": (
            L,
            "Loopback base URLs to try after llm.base_url (llama.cpp 8080, Ollama 11434, LM Studio 1234); other hosts "
            "are never probed.",
            {"items": {"type": S}},
        ),
        "local_model": (S, "Model name for the local tier (empty: the first model the server lists).", {}),
        "thinking": (
            B,
            "Let a reasoning model think before answering (openai-compatible: chat_template_kwargs.enable_thinking). "
            "Off by default: short validated answers do not need it, and thinking can use up llm.max_tokens.",
            {},
        ),
        "detect_timeout": (
            F,
            "Seconds to wait for a local server to answer GET /models; a down endpoint costs at most this.",
            {"minimum": 0.05, "maximum": 10},
        ),
        "api_key_env": (S, "Environment variable holding the API key (never put keys in profiles).", {}),
        "timeout": (I, "Request timeout in seconds.", {"minimum": 1}),
        "max_tokens": (I, "Maximum tokens per reply.", {"minimum": 64}),
    },
}

TOP: dict[str, tuple] = {
    "name": (S, "Profile name (defaults to the file name).", {}),
    "description": (S, "One line: what kind of video this profile is for.", {}),
    "extends": (S, "Profile this one builds on; only differences need to be written.", {}),
    "brand": (S, "Path to a brand.toml (fonts, colours, logo, links), relative to this profile file.", {}),
    "platforms": (
        L,
        "Delivery targets checked by QA and used by package/shorts (youtube, shorts, tiktok, reels, vimeo).",
        {"items": {"type": S}},
    ),
    "changelog": (L, "One line per edit, newest last, so the format's evolution stays readable.", {"items": {"type": S}}),
}

BRAND: dict[str, tuple] = {
    "name": (S, "Creator or show name (used in descriptions, never invented by a model).", {}),
    "font": (S, "Caption/thumbnail font family name (must be installed or in font_dir).", {}),
    "font_dir": (S, "Folder with font files for libass and the thumbnail renderer.", {}),
    "text_color": (S, "Caption text colour, #RRGGBB.", {"pattern": "^#[0-9a-fA-F]{6}$"}),
    "outline_color": (S, "Caption outline colour, #RRGGBB.", {"pattern": "^#[0-9a-fA-F]{6}$"}),
    "accent_color": (S, "Accent colour for highlights and thumbnails, #RRGGBB.", {"pattern": "^#[0-9a-fA-F]{6}$"}),
    "logo": (S, "Path to a logo image (thumbnails).", {}),
    "links": (D, "Links listed in descriptions: label -> URL.", {"additionalProperties": {"type": S}}),
    "credits": (S, "Credits line for the description (music, footage).", {}),
}


def _tname(t: str | list[str]) -> str:
    return " or ".join(t) if isinstance(t, list) else t


def _prop(t: tuple) -> dict[str, Any]:
    typ, desc, extra = t
    return {"type": typ, "description": desc, **extra}


def _ports(ports: list[Port] | None) -> list[Port]:
    """Ports in family order, so generated files never depend on the order modules or tests registered them."""
    if ports is None:
        from .engines import builtin_ports  # noqa: PLC0415

        ports = builtin_ports()
    return sorted(ports, key=lambda p: p.family)


# A section Rushes does not know is a plugin engine family: it may hold only `engine` and `params` (checked against
# the plugin's own params schema when it is selected).
PLUGIN_FAMILY: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "description": "A plugin engine family: engine id and its params.",
    "properties": {
        "engine": {"type": S, "description": "Plugin engine id (must also be in plugins.allow), or auto."},
        "params": {"type": D, "description": "Plugin engine parameters."},
    },
}


def _engine_key(family: str) -> dict[str, Any]:
    return {"type": S, "description": f"{family} engine id, or auto (the first allowed engine whose backend probe passes)."}


def json_schema(ports: list[Port] | None = None) -> dict[str, Any]:
    """The profile JSON Schema; each engine port adds ``<family>.engine`` and ``<family>.params.*`` (core ports by default)."""
    props: dict[str, Any] = {k: _prop(v) for k, v in TOP.items()}
    for sec, keys in SPEC.items():
        props[sec] = {"type": "object", "additionalProperties": False, "properties": {k: _prop(v) for k, v in keys.items()}}
    for port in _ports(ports):
        sec = props.setdefault(port.family, {"type": "object", "additionalProperties": False, "properties": {}})
        sec["properties"].setdefault("engine", _engine_key(port.family))
        params = port.params_schema()
        if params["properties"]:
            sec["properties"]["params"] = params
    props["brand_values"] = {
        "type": "object",
        "additionalProperties": False,
        "properties": {k: _prop(v) for k, v in BRAND.items()},
        "description": "Filled from the brand file; do not set by hand.",
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://rushes.dev/schema/profile.json",
        "title": "Rushes profile",
        "type": "object",
        "additionalProperties": PLUGIN_FAMILY,
        "properties": props,
    }


def reference_markdown(ports: list[Port] | None = None) -> str:
    lines = [
        "# Profile reference",
        "",
        "Generated from `src/rushes/schema.py` by `rushes profile schema --markdown`. Do not edit by hand.",
        "",
        "Every key below can be set in any profile; unset keys inherit from the profile named in `extends`, and finally from the",
        "built-in `base` profile. `rushes profile explain <name>` prints the effective value of each key and the file it came from.",
        "",
        "## Top level",
        "",
        "| Key | Type | What it does |",
        "|---|---|---|",
    ]
    for k, (t, d, _) in TOP.items():
        lines.append(f"| `{k}` | {_tname(t)} | {d} |")
    for sec, keys in SPEC.items():
        lines += ["", f"## [{sec}]", "", "| Key | Type | Allowed | What it does |", "|---|---|---|---|"]
        for k, (t, d, extra) in keys.items():
            allowed = ", ".join(f"`{e}`" for e in extra.get("enum", [])) or (
                f"{extra.get('minimum', '')}..{extra.get('maximum', '')}" if "minimum" in extra or "maximum" in extra else ""
            )
            if "pattern" in extra and isinstance(t, list):
                allowed = " or ".join(x for x in (allowed, "`" + extra["pattern"].strip("^$") + "`") if x)
            lines.append(f"| `{k}` | {_tname(t)} | {allowed} | {d.replace('|', '/')} |")
        if sec == "rushes":
            for role in ("main", "cam"):
                delay = keys[role][2]["properties"]["video_delay_ms"]
                lines += [
                    "",
                    f"### [rushes.{role}]",
                    "",
                    "| Key | Type | Allowed | What it does |",
                    "|---|---|---|---|",
                    f"| `video_delay_ms` | number or string | `auto` | {delay['description']} |",
                ]
    for port in _ports(ports):
        params = port.params_schema()["properties"]
        if not params:
            continue
        lines += ["", f"## [{port.family}.params]", "", "| Key | Type | What it does |", "|---|---|---|"]
        for k, v in params.items():
            lines.append(f"| `{k}` | {v.get('type', 'any')} | {v.get('description', '').replace('|', '/')} |")
    lines += ["", "## brand.toml `[brand]`", "", "| Key | Type | What it does |", "|---|---|---|"]
    for k, (t, d, _) in BRAND.items():
        lines.append(f"| `{k}` | {t} | {d} |")
    return "\n".join(lines) + "\n"
