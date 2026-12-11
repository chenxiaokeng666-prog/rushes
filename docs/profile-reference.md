# Profile reference

Generated from `src/rushes/schema.py` by `rushes profile schema --markdown`. Do not edit by hand.

Every key below can be set in any profile; unset keys inherit from the profile named in `extends`, and finally from the
built-in `base` profile. `rushes profile explain <name>` prints the effective value of each key and the file it came from.

## Top level

| Key | Type | What it does |
|---|---|---|
| `name` | string | Profile name (defaults to the file name). |
| `description` | string | One line: what kind of video this profile is for. |
| `extends` | string | Profile this one builds on; only differences need to be written. |
| `brand` | string | Path to a brand.toml (fonts, colours, logo, links), relative to this profile file. |
| `platforms` | array | Delivery targets checked by QA and used by package/shorts (youtube, shorts, tiktok, reels, vimeo). |
| `changelog` | array | One line per edit, newest last, so the format's evolution stays readable. |

## [stages]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `skip` | array |  | Stage names to skip for this video type (e.g. ["shorts"]). Skipped stages pass through. |

## [hardware]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `accel` | string | `auto`, `cpu`, `cuda`, `rocm`, `coreml`, `directml`, `openvino`, `mps`, `vulkan`, `vaapi`, `qsv`, `amf`, `metal`, `videotoolbox` | Compute backend: auto picks the fastest working one per stage and falls back to CPU. |
| `encode` | string | `auto`, `cpu`, `cuda`, `vaapi`, `qsv`, `amf`, `videotoolbox` | Delivery encoder, apart from hardware.accel (which places models): auto = the best working encoder on this machine (an encoder-only accel such as vaapi first), whatever hardware.accel says; cpu = libx264/libx265/SVT-AV1; a named one falls back to the CPU when its probe fails. |
| `codec` | string | `h264`, `hevc`, `av1` | Delivery video codec for the master. |
| `quality` | integer | 0..51 | Encoder quality (CRF/CQ/QP scale, lower = better). 18-22 is visually lossless for most footage. |
| `max_memory_gb` | number | 0.. | Peak memory budget per stage in GB; heavy engines get floor(this / their mem_gb) workers. 0 = auto: 60 % of the RAM this process may use (host RAM, or its cgroup v2 memory.max / memory.high when lower). |
| `schedule` | string | `dag`, `serial` | How a run orders its stages (ADR 0020): dag = each stage starts as soon as its inputs exist, independent stages run at once; serial = one at a time in the listed order (debugging). rushes run --serial and RUSHES_SERIAL=1 also force serial. |
| `parallel` | integer | 0.. | Stages that may run at once on this machine's CPU (a local GPU and each remote worker run one at a time; hardware.max_memory_gb bounds the sum). 0 = auto: a quarter of the cores, 1 to 4. |
| `threads` | integer | 0.. | CPU threads available to each compute-heavy stage. 0 = affinity/cgroup cpu.max quota minus hardware.reserve_cores; an explicit value is still capped by affinity and quota. |
| `reserve_cores` | integer | 0.. | Logical CPU cores left free for the OS and pipeline coordination when hardware.threads is automatic. |
| `utilization` | boolean |  | Sample host CPU busy cores and local/remote GPU busy percent once per second and write work/utilization.json. |
| `remote` | string | `auto`, `off` | Remote GPU worker (docs/remote-workers.md): auto uses the worker named by RUSHES_REMOTE_URL when one is set; off keeps every engine on this machine, whatever the environment says. The URL and token stay in environment variables, never in a profile. |
| `remote_families` | array |  | Engine families the remote worker may run, e.g. ["matte"]. Empty = every family with a GPU backend; RUSHES_REMOTE_FAMILIES, when set, restricts further (a family must be in both). |
| `remote_busy` | string | `wait`, `fallback`, `fail` | What a run does when the remote worker is busy (its owner is using the GPU): wait = retry until it is free, for at most hardware.remote_wait_max seconds per run, then run on this machine with a warning; fallback = run on this machine at once, with a warning, a notice in state.json and qa.json and a time estimate; fail = stop the stage (engine_unavailable). Never part of a stage key. |
| `remote_wait_max` | number | 0.. | Seconds a run may wait in total for a busy remote worker (hardware.remote_busy = wait) before it falls back to this machine. |
| `remote_cold_start_s` | number | 0.. | Seconds run preflight retries a configured remote worker while it cold-starts before planning heavy model stages on local fallback lanes. The retry uses bounded backoff; 0 makes one health attempt. |

## [plugins]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `allow` | array |  | Plugin engine ids allowed to run (out of process), e.g. ["matte/matanyone2"]. Plugins carry their own licence, often non-commercial; each one used is recorded in the run. Empty = core engines only. |

## [cache]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `range_max_gb` | number | 0.. | Size cap, in GB, of the per-piece range cache that heavy engines (matte, depth, ...) share in the user cache folder; least-recently-used entries are pruned past it. `rushes cache gc` prunes on demand. |

## [models]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `auto_fetch_core` | boolean |  | Fetch a missing permissive model a stage needs (the core set: `rushes models fetch --core`; the thumbnail cut-out's BiRefNet) on first need, with progress events, instead of degrading with a warning. Off by default: runs never touch the network unless this is on. |

## [ingest]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `main` | string |  | Glob (relative to the take folder) for the main video; empty = the largest video file (B-roll files of broll.inserts never count). |
| `cam` | string |  | Glob for a separate camera file (picture-in-picture layouts); empty = none. |
| `cam_as_main_when_alone` | boolean |  | Use a file matched by ingest.cam as the main video when it is the take's only non-B-roll video. Off by default so profiles that require gameplay or screen footage still fail when only a camera file exists. |
| `audio` | string |  | Glob for a separate audio recorder file to use as the master audio; empty = the main file's audio. |
| `audio_track` | integer or string | 0.. | Which audio stream of the main file (or of the ingest.audio file) is the voice: auto reads the stream titles and takes the one marked edit, raw, mic or voice (in that order), never one marked mix, desktop, game or music, else the first; a number is the stream index (0 = first); other text picks the first stream whose title contains it. ingest.json records the choice and why. |
| `sync` | string | `xcorr`, `none` | How extra files are synced to the main file: xcorr (audio cross-correlation) or none. |

## [rushes]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `main` | object |  | Per-main-rush picture timing. Audio sync stays in ingest.offsets and is never changed here. |
| `cam` | object |  | Per-cam-rush picture timing. Audio sync stays in ingest.offsets and is never changed here. |

### [rushes.main]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `video_delay_ms` | number or string | `auto` | Picture-only delay in milliseconds. auto measures jawOpen against the rush's own voice at ingest; a number overrides measurement. Positive reads a later picture frame. Audio, transcript and cut times never move. |

### [rushes.cam]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `video_delay_ms` | number or string | `auto` | Picture-only delay in milliseconds. auto measures jawOpen against the rush's own voice at ingest; a number overrides measurement. Positive reads a later picture frame. Audio, transcript and cut times never move. |

## [analyze]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `workers` | integer | 0.. | Concurrent analyze jobs. 0 = the affinity/cgroup-aware CPU budget, further limited by the stage memory budget. |
| `fps` | number | ..60 | Samples per second for the face track and screen activity (a low-rate proxy of each rush with picture). |
| `width` | integer | 64.. | Proxy width in px (never upscaled); screen activity uses half of it. face/yunet's model has a fixed 640x640 input, so its frames are letterboxed to 640 whatever this is; face/mediapipe sees the proxy as is. |

## [transcribe]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `engine` | string | `auto`, `whisper.cpp`, `faster-whisper`, `sidecar`, `none` | ASR engine. auto = sidecar transcript if present, else whisper.cpp, else faster-whisper, else none. |
| `model` | string |  | Model name for faster-whisper (tiny, base, small, medium, large-v3, large-v3-turbo, distil-*) . |
| `whisper_cpp_model` | string |  | Path to a ggml model for whisper.cpp (env RUSHES_WHISPER_MODEL overrides). |
| `language` | string |  | Spoken language code, or auto. |
| `sentence_gap` | number | 0.. | A pause longer than this (s) also ends a sentence once it has 4+ words. |
| `verbatim` | string | `auto`, `on`, `off` | Ask the recogniser to keep fillers (uh, um) with a disfluent initial prompt. auto = on when cut.fillers, cut.repeats or cut.false_starts is remove. |
| `align` | string | `auto`, `ctc`, `none` | Word times: ctc = force-align the words on the audio (wav2vec2-base-960h on onnxruntime, English; rushes models fetch wav2vec2-base-960h-onnx); none = the recogniser's times; auto = ctc when word-level trims are on and the model is fetched. |

## [retakes]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `enabled` | boolean |  | Detect retakes, false starts, pure filler and editor talk, and cut them. |
| `min_shared_words` | integer | 2.. | A sentence restarted by one of the next two with at least this many identical opening words is a dropped take. |
| `filler_words` | array |  | Words that make a sentence pure filler when it has nothing else. |
| `editor_phrases` | array |  | Regexes for talk aimed at the editor ("let me say that again"); matching sentences are cut. |
| `cut_fragments` | boolean |  | Also cut 1-3 word fragments that do not end a sentence. |
| `llm` | boolean |  | Ask the configured LLM to flag false starts and tangents too (validated; deterministic flags always win). |

## [plan]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `chapters` | boolean |  | Build chapters. |
| `chapter_every` | number | 10.. | Rule-based chapters: target spacing in seconds of output time. |
| `chapter_min_gap` | number | 0.. | Minimum seconds between chapters (YouTube needs 10). |
| `min_chapters` | integer | 0.. | Fewer chapters than this means none are published (YouTube needs 3). |
| `llm` | boolean |  | Let the model tier (llm.provider: a detected local server first, then a configured hosted one) propose chapters and the topic line; it picks sentence ids, code supplies timestamps and validates every title. No tier or no valid proposal: the rules result. |

## [chapters]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `strip` | boolean |  | Show a short chapter label at each chapter start. |
| `strip_duration` | number | 0.25..30 | Seconds each chapter label remains visible from its chapter start. |
| `strip_corner` | string | `top-left`, `top-right`, `bottom-left`, `bottom-right` | Corner for the chapter strip on camera-first layouts. |
| `strip_screen_corner` | string | `bottom-left`, `bottom-right` | Preferred corner on screen layouts; bottom corners avoid browser and application chrome. |
| `strip_style` | string | `pill`, `plain` | Chapter strip appearance: a translucent pill or plain text with a soft shadow. |

## [cut]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `engine` | string | `words`, `silence`, `auto-editor`, `none` | words = cut on word boundaries from the transcript; silence = ffmpeg silencedetect; auto-editor = auto-editor's audio analysis; none = keep everything. |
| `max_pause` | number | 0.1.. | Pauses longer than this (s) are tightened. |
| `pre_roll` | number | 0.. | Seconds kept before speech starts (breath). |
| `post_roll` | number | 0.. | Seconds kept after speech ends (beat). |
| `lead_in` | number | 0..5 | Quiet kept before the first word of the video (s): the lead-in beat. Taken from the source's room before the voice, never before the scene start; 0 starts on the first breath. |
| `tail` | number | 0..5 | Quiet kept after the last word of the video (s): the tail beat. Taken from the source after the voice, never into speech the cut removes or past the source's end. |
| `lead_pad` | boolean |  | Where the source has less room before the first word than lead_in, hold the first picture (silent) for the rest of the lead-in, joined in front of the edit like an intro. false = fade the picture up instead (edge_fade). |
| `key_pause` | number | 0.. | A pause after a key point (a question, a stressed return; the plan's salience when there is one) up to this long (s) is kept whole, so emphasis lands; keep it at or under qa.max_pause. |
| `key_post` | number | 0.. | A longer pause after a key point is tightened to this much quiet after the last word (s), not post_roll. |
| `end_complete_within_s` | number | 0.. | The edit never ends on a sentence without terminal punctuation (the source stopped mid-sentence) when a complete sentence ended within this many seconds before it: it ends there instead, plus the tail beat, and says so in the review warnings. 0 = off. |
| `edge_fade` | number | 0..5 | Where the source has less room than lead_in or tail, the picture fades up from / down to black over this long (s) instead; 0 = never fade. |
| `min_piece` | number | 0.. | No kept piece shorter than this (s); shorter ones merge into a neighbour. |
| `fade_ms` | integer | 0..500 | Audio fade at every cut, in ms (avoids clicks). |
| `silence_db` | number | ..0 | silence/auto-editor engines: level (dBFS) below which audio counts as silence. |
| `max_cuts_per_min` | number | 0..600 | Warn when there are more jump cuts per minute than this. |
| `fillers` | string | `keep`, `remove` | Filler sounds inside kept sentences (uh, um, er; per language): remove = cut them at word boundaries (needs aligned word times, see transcribe.align); keep = list them in work/trims.json only. |
| `repeats` | string | `keep`, `remove` | Immediate repeats ("the the"): keep or remove. |
| `false_starts` | string | `keep`, `remove` | False starts (an abandoned phrase restarted: "if you are, if you have"): keep or remove. |
| `filler_words` | array |  | Extra words that count as fillers for this speaker (e.g. "basically"); the built-in lists hold sounds only. |
| `max_false_start_words` | integer | 1..12 | Longest abandoned run (words) that counts as a false start. |
| `min_trim` | number | 0.. | Word-level removals shorter than this (s) are not worth a cut and stay. |
| `min_gap` | number | 0..1 | Quiet (s) left at a word-level join, half on each side, so the words do not run together. |

## [scan]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `enabled` | boolean |  | Scan the kept transcript for secrets and personal data before any picture work. |
| `secrets` | boolean |  | Look for API keys, tokens, private keys and passwords (built-in patterns, plus gitleaks when installed). |
| `pii` | boolean |  | Look for e-mail addresses, phone numbers and card numbers. |
| `words` | array |  | Extra words or phrases that must not be published (regexes, case-insensitive). |
| `ocr` | boolean |  | Also OCR kept frames (needs the rushes[ocr] extra). |
| `redact` | boolean |  | Blur a secret or personal datum found on screen (OCR) in the render instead of failing the run. |
| `redact_pad` | number | 0..0.2 | Margin added around a blurred on-screen hit, as a share of the frame. |
| `on_hit` | string | `fail`, `warn`, `cut` | fail = stop before render; warn = report and continue; cut = drop the sentence and continue. |

## [picture]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `layout` | string | `single`, `pip` | single = the main video; pip = camera file over the main video in a corner. |
| `pip_corner` | string | `bottom-right`, `bottom-left`, `top-right`, `top-left` | Corner for the camera in pip layouts. |
| `pip_size` | number | 0.05..0.6 | Camera width as a share of the frame width. |
| `pip_margin` | number | 0..0.2 | Gap to the frame edges as a share of the frame width. |
| `fit` | string | `crop`, `pad`, `blur` | How a source with another aspect ratio fills the canvas. |
| `denoise` | string | `off`, `light`, `medium` | Video denoise (ffmpeg hqdn3d). |
| `lut` | string |  | Path to a .cube LUT applied to the main video (empty = none). |
| `eq` | string |  | Extra ffmpeg eq filter arguments for a simple grade, e.g. "contrast=1.03:saturation=1.05". |
| `plugins` | array |  | Reserved, keep empty. The former bgblur and skin entries are the bokeh and skin stages now (bokeh.enabled, skin.enabled); listing them fails the picture stage with that fix. |

## [audio]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `target_lufs` | number or string | -31..-5 or `platform` | Integrated loudness of the master (LUFS), or "platform": the first listed platform's loudness reference (youtube: -14, its playback reference). -16 keeps more dynamics for speech. |
| `true_peak` | number | -9..0 | True-peak ceiling of the mix (dBTP); keep it about 0.5 dB under qa.max_true_peak, the delivered ceiling, for the AAC encode's overshoot. |
| `highpass` | number | 0..300 | High-pass filter (Hz) for rumble; 0 = off. |
| `denoise` | string | `auto`, `off`, `deepfilternet`, `afftdn` | auto = DeepFilterNet if installed, else ffmpeg afftdn; off; deepfilternet; afftdn. |
| `compress` | boolean |  | Gentle speech leveller (2:1) before loudness normalisation. |
| `deess` | boolean |  | ffmpeg deesser on the voice. |
| `music` | string |  | Path to a music bed (licence recorded in the take's manifest); empty = none. |
| `music_duck_db` | number | 0..40 | Music level under speech, in dB below the voice. |
| `joins` | string | `crossfade`, `roomtone`, `fade` | How the kept pieces join: crossfade = equal-power crossfade over the pieces' own handles (room tone never drops at a cut); roomtone = the cut.fade_ms fades with the take's own room tone under them; fade = the v0.1 fades to silence. |
| `crossfade_ms` | number | 2..30 | Length of the equal-power crossfade at each join (ms), audio.joins = crossfade. |
| `duck_hold` | number | 0..10 | voice chain: pauses in the speech shorter than this (s) keep the music ducked, so the bed does not swell in every breath; 0 = release in every gap. |
| `chain` | string | `voice`, `simple` | voice = the measured voice finish chain (pre-gain to -23 LUFS, high-pass, de-plosive, conditional denoise, expander, EQ, de-esser, leveler, peak catcher, gain solve with a true-peak limiter; dynamics gates); simple = the v0.1 ffmpeg chain (high-pass, denoise, deess, compress, loudnorm). |
| `eq` | array |  | voice chain: static EQ bells as [Hz, Q, gain dB], e.g. [[250, 1.0, -2.0]] for a 2 dB cut at 250 Hz. Flat by default: measure the take's band balance first (the bands in work/audio.json) before adding any. |
| `deplosive` | boolean |  | voice chain: dip the band under 150 Hz when it bursts 6 dB over its own 95th percentile (p/b pops); vowels, whose fundamental lives in that band too, are not touched. |
| `expander` | boolean |  | voice chain: downward expander (2:1, at most -8 dB) below 12 dB over the measured room tone; quieter pauses without a gate's chop. |
| `deesser` | boolean |  | voice chain: split-band de-esser on the take's own sibilance band (found from its most sibilant frames), acting 6 dB under loud speech or where the band dominates the voice (an s), 3:1, at most -8 dB; the rest of the spectrum passes untouched. (audio.deess is the simple chain's.) |
| `level_lra` | number |  | voice chain: slow VAD-gated gain riding before the compressor, toward this speech-only LRA in LU; timed words up to 0.5 s apart share a phrase ride, gain is capped at +-6 dB, and untimed audio is never ridden. 0 = off; 3-5 = on (4 is a natural, even spoken-voice target). |
| `air_db` | number |  | voice chain: optional high shelf at 10 kHz after the de-esser, lifting air above 10 kHz without lifting 2-5 kHz presence. 0 = off; 1-2 dB = on. |
| `warmth` | boolean |  | voice chain: warmth, on by default: a broad bell (warmth_shelf_db) on the chest, centred at 1.25 x the voice's own median pitch (160-200 Hz; 160 Hz when no pitch is measurable), a mud cut at 300 Hz only on measured excess, and opt-in saturation and parallel compression (both 0 by default). qa's lowmid and boom gates keep it from turning boxy or boomy. |
| `warmth_guard` | boolean |  | voice chain, with audio.warmth: measure the tentative chest bell and ease it when the voice is at risk of boom: its median pitch is below 110 Hz, its 150-400 Hz share is above -3 dB, its source or tentative sub-150 Hz share exceeds qa.max_boom, or the tentative rise exceeds QA's 1 dB source allowance. false always keeps the configured warmth_shelf_db. |
| `warmth_shelf_db` | number | 0..4 | voice chain, with audio.warmth: the chest bell's gain (dB); 1.5-3 is tasteful. |
| `warmth_mud_cut` | boolean |  | voice chain, with audio.warmth: cut at 300 Hz when the 150-400 Hz share sits more than 1 dB over the source's (at most 4 dB). |
| `warmth_saturation` | number | 0..1 | voice chain, with audio.warmth: light tube-style saturation (wet share 0-1; 4x oversampled, no aliasing); 0 = off. 0.2-0.4 adds richness. |
| `warmth_parallel` | number | 0..1 | voice chain, with audio.warmth: parallel (New York) compression, the share of a fast 4:1 copy mixed under the voice (0-1); 0 = off. |
| `tone_match` | boolean |  | voice chain: when the processed voice comes out brighter than its source (energy above 5 kHz, more than 0.5 dB over), a high shelf takes the excess back (at most 4 dB). Never boosts; the chain has no presence or treble boost unless audio.eq adds one. |
| `duck_db` | number | 0..40 | voice chain: how far the music bed dips while the voice speaks (dB); between phrases it sits music_duck_db - duck_db under the voice. |
| `duck_attack` | number | 0.001..2 | voice chain: music ducking attack (s). |
| `duck_release` | number | 0.01..5 | voice chain: music ducking release (s). |

## [sound]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `library` | string |  | Folder of your own music, ambience and SFX (searched recursively); each audio needs a <name>.licence.json next to it (licence, source, author, title, kind, optional mood, bpm, beat0). Empty = the bundled CC0 starter pack only. |
| `music` | string |  | The music bed: "auto" = chosen per section (intro / body / outro) by mood and tempo from the library and the starter pack; "none" = no music; or a track id (a licence file's id, else the name without its extension) for the whole video. |
| `music_mood` | string | `auto`, `calm`, `warm`, `upbeat`, `focus` | The mood the bed is chosen for; auto = an upbeat intro, a calm body and a warm outro. |
| `music_sections` | boolean |  | Let the intro and outro have their own track (they change only when another track clearly fits better); false = one track for the whole video. |
| `music_where` | string | `all`, `bookends` | Where the music plays: all = the whole video; bookends = under the intro and the outro only (the body gets none; the bed fades out in the first word gap after the intro and back in for the outro; an edit under 60 s gets no music). |
| `bookend_max_s` | number | 8..60 | With music_where = bookends: the intro and the outro last at most this long (s). |
| `music_under_db` | number | 12..40 | How far the music sits under the voice while it speaks (dB; 18-25 is the usual range; talking-head and screen-tutorial default to 24). |
| `music_gap_db` | number | 0..30 | How far the music sits under the voice's loudness in the gaps between phrases (dB); the duck is music_under_db - music_gap_db (attack, release and hold: audio.duck_*). At least 10 keeps the gaps under the loudness gate's relative threshold; more than music_under_db is clamped to it, with a notice. |
| `beat_align` | boolean |  | Start each section's track on the phase that puts one of its beats on the crossfade (beats from the licence file's bpm and beat0, else a built-in beat tracker). |
| `ambience` | string | `auto`, `roomtone`, `pack`, `none` | A continuous room bed in gaps, ducked another 24 dB under actual speech, so no cut drops to digital silence: auto = the take's own room tone when it is within 12 dB of the level, else the pack's room air; roomtone; pack; none. |
| `ambience_db` | number | -60..-40 | Level of the ambience bed in gaps (dBFS RMS per channel; base defaults to -58, just below the -55 pause-floor ceiling). |
| `sfx` | string | `subtle`, `energetic`, `off` | Sound design on the picture-event groups allowed by sfx_on. Taste rule: sound supports, never distracts. subtle uses soft whooshes and clicks; energetic also supports push-ins and Ken Burns moves; off. |
| `sfx_on` | array |  | Picture-event groups allowed to carry SFX: graphics, transitions (camera-overlay entrances), or moves (punch-ins, push-ins and Ken Burns). The default is graphics only; camera moves stay silent. |
| `sfx_max_per_min` | integer | 0..30 | At most this many SFX in any 60 s (base defaults to 1; 0 = the style's: subtle 4, energetic 8). |
| `sfx_mute` | array |  | SFX decision ids to leave out (from the review pack, e.g. "sfx:0123456789"). |

## [matte]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `enabled` | boolean |  | Make soft subject alpha only for the output ranges consumed by bokeh or cut-out camera overlays (work/matte/<range>.mkv); heavy (see matte.engine). |
| `stride` | string or integer | `auto`, `1`, `2`, `3` | Matte inference spacing: 1 = every frame; 2 or 3 = infer keyframes and reconstruct intervening low-resolution alpha with OpenCV DIS optical flow before the existing temporal filter. A reconstructed frame whose two warped neighbours disagree above 0.12 at the 95th percentile is inferred exactly. auto uses 1 when analyze activity is at least 0.08 or normalized face-track speed is at least 0.08/s; 3 when available measures are at most 0.012 and 0.015/s respectively; otherwise 2. |
| `refine` | string | `auto`, `off`, `colour` | Experimental, off by default: on the benchmark clip it does not lower bokeh_band_range (worse on the benchmark windows) and leaves visible seams and carved holes on the head, hands and shoulders. Alpha refinement before the matte is stored: colour = re-estimate the soft band from the local subject and background colours of the frame (for coarse, low-resolution mattes); off = the engine's alpha as it is; auto = colour over a coarse engine (matte/mediapipe), off over every other (BiRefNet's alphas and cache keys stay as they were). |

## [skin]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `enabled` | boolean |  | Very faint deterministic skin evening on the camera's face (frequency separation, guided filter, redness pull; never generative). Writes the mezzanine unless bokeh is also on. Needs the face extra and rushes models fetch mediapipe-face-landmarker (mediapipe-selfie-multiclass sharpens the mask). |
| `rushes` | string | `auto`, `main`, `cam` | Which ingest role carries the presenter face: auto = the separate cam rush when present, otherwise the main talking-head rush; main or cam pins that role. Layout and camera overlays consume the matching retouched pieces. |
| `strength` | number | 0..0.8 | skin: blend of the retouch (0 = untouched; 0.5 faint, 0.8 the most). Pores and the high-frequency band are never changed at any strength. Capped at 0.8: above it the evening's frame-to-frame shimmer on talking footage exceeds the 0.25/255 qa limit. |
| `redness` | number | 0..1 | skin: share of a red spot's excess a* (over the surrounding skin) removed at full strength. |
| `protect_beard` | boolean |  | skin: keep the jaw, chin and moustache region out of tone evening (a generic full-beard prior); the hair guard already keeps stubble untouched. |

## [bokeh]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `enabled` | boolean |  | Blur the background behind the subject like a fast lens (clean plate, disc kernels in linear light, edge decontamination; the subject's pixels are never changed). Uses full-frame presenter spans only when a take has a separate camera; camera overlays keep their recorded background. Needs matte.enabled; without a matte it reports needs matte and skips without failing. Depth comes from depth.engine (flat by default). |
| `strength` | number | 0..1.5 | bokeh: the largest blur disc's diameter as a share of 2.5 % of the frame width (0 = no blur, 0.8 a fast lens at about a metre, 1.0 stronger). |
| `keep_sharp` | number | 0..1 | bokeh with a depth engine: objects nearer than the subject by more than this share of the subject-to-background depth span stay sharp (a microphone, a desk edge); unused with depth.engine = flat. |
| `grain` | boolean |  | bokeh: add the camera's own noise (measured on flat background) back where the blur removed it, so the background does not look plastic next to the face. |
| `face_sharpen` | number | 0..1 | bokeh: a very gentle unsharp mask on the face (fine detail only, clipped; never a model). 0 = off; 0.35 is a typical gentle value. It is the only change bokeh may make to the subject. |

## [cards]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `enabled` | boolean |  | Experimental, off by default: show named local HTML, screenshot, or network page captures as tilted source cards over a blurred, dim A-roll plate. Browser capture needs the optional cards extra and Chromium; network capture is Linux-only. |
| `tilt_deg` | number | 3..6 | Clockwise source-card tilt in degrees. |
| `min_s` | number | 3..6 | Minimum source-card duration in seconds. |
| `max_s` | number | 3..6 | Maximum source-card duration in seconds. |
| `accent` | string |  | Marker-sweep accent as a six-digit CSS hex colour. |
| `sources` | array |  | Named sources: each entry has an HTTP(S) URL and the phrase that triggers its card. An optional local html or screenshot path supplies offline material; without one, the URL is captured from the network on Linux. |

## [graphics]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `enabled` | boolean |  | Designed cards (lower third, link cards, chapter cards, subscribe, end card) rendered as alpha clips by the graphics engine (HyperFrames: Node >= 22.19 and `rushes tools install hyperframes`) and placed clear of the face. |
| `style` | string |  | Template style used for rule cues: <kind>/<style> (built-in: clean). |
| `lower_third` | object |  | Lower third: template ("" = none), at = "first_sentence" or "off", title (empty = the brand name), subtitle. |
| `link_cards` | boolean |  | Show a link card when a phrase in graphics.links is spoken (once per link). |
| `links` | object |  | Spoken phrase -> {label, url}, e.g. "the docs" = { label = "Docs", url = "https://example.org/docs" }; the card shows the label and the address without its scheme. |
| `chapter_cards` | boolean |  | Show a chapter card at each chapter after the first. |
| `subscribe` | boolean |  | Show one silent, subtle subscribe-and-bell click animation after value has landed, clear of B-roll and other graphics. |
| `end_card` | object |  | End card over the last graphics.hold seconds: template ("" = none), title, subtitle. |
| `min_gap` | number | 0.. | Seconds at least between two link cards (a mention too soon waits for the next one). |
| `hold` | number | 0.5..60 | Seconds a card stays, clamped to its template's hold window. |

## [broll]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `enabled` | boolean |  | broll: lay the inserts of broll.inserts over the A-roll where their phrases are spoken (the voice goes on). Nothing happens without inserts. |
| `inserts` | object |  | Insert name -> { file, phrases, kind, min_s, max_s, min_read_s, window, at_s, years, cumulative, playback, overrun, layout, transition_s }, e.g. "map" = { file = "screen-*", phrases = ["the map"] }. file: glob in the take folder (kept out of ingest.main and ingest.cam); phrases: spoken words that place it (case-insensitive, the last word a prefix); kind: data (a chart or map to read: stays up min_read_s, eased in and out) or footage; min_s / max_s: span length (default 4 / 14); min_read_s: a data span runs on through the next sentences to at least this, or is left out (default 8 for data, -1 = default); window: which part of the clip shows: auto (a time hint, a spoken year, the end of a cumulative animation, else the start), start or end; at_s: clip second the window starts at (-1 = none); years: [first, last] year the clip runs through, so a spoken year or decade picks the window; cumulative: the animation builds up to its end (auto shows the end); playback: restart (from the clip start each time) or continue; overrun: hold (freeze the last frame), slow (stretch the window down to half speed, then hold) or loop (crossfaded); layout: screen+cam (the speaker in the camoverlay card over it) or screen (B-roll only); transition_s: this insert's crossfade (data: 1 s eased; -1 = default). |
| `max_per_min` | number | 0..30 | broll: at most this many spans start in any 60 s (0 = no cap). |
| `min_gap_s` | number | 0.. | broll: seconds at least between the end of one span and the start of the next. |
| `lead_s` | number | 0..2 | broll: a span starts this long before its phrase. |
| `merge_gap_s` | number | 0.. | broll: spans of one insert this close (or overlapping) become one. |
| `join_guard_s` | number | 0..2 | broll: a span never starts within this many seconds of a cut join (it moves to just after it). |
| `transition_s` | number | 0..2 | broll: crossfade in and out of each span (seconds, inside the span). |

## [layout]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `enabled` | boolean |  | layout: presenter appearances in a screen recording with a camera rush: the camera full frame (face) at the hook, opinions, section edges and the close, the screen with the camera card elsewhere. Off in base (a talking-head take is the face throughout); on in screen-tutorial. |
| `mode` | string | `auto`, `screen`, `face` | layout: auto (solve the beats), screen (never the full-frame face) or face (always, where allowed). |
| `share` | number | 0..1 | layout: target share of the runtime on the full-frame face (reference explainer 0.11; a creator's own channel ~0.33). |
| `share_band` | number | 0..1 | layout: a share further than this from layout.share is a qa notice. |
| `min_s` | number | 0.5..60 | layout: shortest face beat (seconds; whole sentences). |
| `max_s` | number | 1..300 | layout: longest face beat (seconds; a longer sentence stays on the screen). |
| `target_gap_s` | number | 1..600 | layout: typical screen stretch between two beats; the secondary spacing cost uses spread*x^2 + x^4/4, where x is stretch / target_gap_s. |
| `spread` | number | 0..100 | layout: relative quadratic weight for spreading beats among equally cue-valued plans: each screen stretch costs spread*x^2 + x^4/4, so higher values put more pressure on uneven gaps. |
| `max_screen_s` | number | 5..3600 | layout: never longer than this without the face, wherever a sentence allows it. |
| `min_screen_s` | number | 0..120 | layout: no two beats closer than this (seconds of screen between them). |
| `first_beat_s` | number | 0.. | layout: no face beat before this output time (the hook stays on the screen); 0 lets the face open the video. |
| `hook_s` | number | 0..120 | layout: with first_beat_s = 0, sentences starting in the first hook_s seconds count as the hook (a face cue). |
| `outro_share` | number | 0..0.5 | layout: the close is the last outro_share of the runtime (a face cue). |
| `close_beat` | boolean |  | layout: the close always gets one face beat (the best allowed sentence in it). |
| `busy` | number | 0..1 | layout: screen activity (analyze, mean frame difference 0-1) above this means the screen is busy: stay on it. |
| `face_height` | number | 0..0.9 | layout: chest-up framing: the face is this share of the full-frame crop's height (0 = the whole camera picture). |
| `transition` | string | `crossfade`, `morph` | layout: crossfade, or morph (the camoverlay card grows into the full frame; needs camoverlay on). |
| `transition_s` | number | 0..2 | layout: crossfade or morph length (seconds, inside the beat). |
| `opinion` | array |  | layout: phrases that mark an opinion or a personal line (face cue; whole words, case-insensitive; your language's own). |
| `address` | array |  | layout: words of direct address (a weak face cue, ignored when the sentence is about the screen). |
| `demo` | array |  | layout: phrases that point at the screen (stay on the screen, strongly so while the screen is busy). |
| `cta` | array |  | layout: call-to-action phrases (face cue). |
| `visual` | array |  | layout: phrases that need the picture (a quote, a list, a figure); numbers and quotation marks count too. |

## [screen]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `reframe` | string | `auto`, `off` | Screen layouts: auto removes stable browser/OS chrome and follows readable cursor, changed-region, OCR and transcript salience with held framings and eased pans; off leaves screen framing unchanged. |
| `max_zoom` | number | 1..4 | Largest absolute screen zoom. Auto also clamps this for source resolution; 2.5 is intended for 4K screen captures, which tolerate more upscale than camera footage. |
| `crop_chrome` | boolean |  | Crop stable browser tab/address/bookmark bars, window title bars and OS taskbars before choosing the salient screen region. The crop keeps the source/output aspect inside the detected content rectangle. |

## [moves]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `style` | string | `subtle`, `energetic`, `off` | moves: camera moves on the base picture (never on overlays or captions), placed only on what the speaker stresses (key points, numbers, turns, punchlines): subtle (slow push-ins, gentle punch-ins), energetic (bigger, more often) or off. Each style is a preset of scale ranges, durations, max_per_min, min_gap_s, min_salience and max_upscale. |
| `cover_screen_cuts` | boolean |  | moves: cover every edit cut between screen shots, outside max_per_min and min_gap_s: alternate a small screen reframe (plus a camera-card pop when the card is present), or crossfade when no safe reframe fits. |
| `max_per_min` | number | 0..30 | moves: at most this many moves (punch-ins, push-ins, Ken Burns) in any 60 s. 0 = the style's preset (subtle 3, energetic 6). |
| `min_gap_s` | number | 0..120 | moves: least seconds between the starts of two moves. 0 = the style's preset (subtle 12, energetic 6). |
| `min_salience` | number | 0..1 | moves: the least salience (work/salience.json score, plus up to 0.15 for a pause, loudness or pitch peak) a sentence needs to get a move. Higher = fewer, stronger moments. 0 = the style's preset (subtle 0.5, energetic 0.4). |
| `max_upscale` | number | 0..2 | moves: the largest effective upscale (scale / source pixels per output pixel) a move may add past the source resolution; qa fails above it. 0 = the style's preset (subtle 1.10, energetic 1.15). A 4K source on a 1080p master has 2x headroom, so its moves stay lossless. |
| `over_headroom` | string | `cap`, `warn` | moves: cap (scale at most headroom x max_upscale) or warn (keep the planned scale; qa reports the upscale and fails above max_upscale). |

## [camoverlay]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `enabled` | boolean |  | Place the camera over the screen in a bottom corner that keeps clear of the action (screen formats); registered as overlays so graphics and captions avoid it. Replaces picture.layout = pip when on. |
| `consistent` | boolean |  | Choose one face-relative crop, size and corner for the take. Automatic placement changes only after at least 20 seconds of sustained obstruction, through a recorded eased transition. |
| `style` | string | `rounded`, `circle`, `cutout` | camoverlay: rounded (rounded frame), circle, or cutout (the person without the room; needs the matte stage, falls back to rounded per sentence group without one). |
| `corner` | string | `auto`, `bottom-left`, `bottom-right`, `top-left`, `top-right`, `left`, `right` | camoverlay: auto chooses the duration-weighted calmer take-wide corner when consistent is true; with consistent false it follows face yaw per sentence group and uses screen busyness as the frontal tie-break; an explicit corner pins the overlay so busyness never moves or hides it. left and right mean the corresponding bottom corner. |
| `size` | number | 0.05..0.6 | camoverlay: overlay width as a share of the frame width (a circle is 0.7 x this across). |
| `margin` | number | 0..0.2 | camoverlay: gap to the frame edges as a share of the frame width. |
| `face_share` | number | 0.1..0.9 | camoverlay: face height as a share of the rounded frame's height (the framing is relative to the face). |
| `busy` | number | 0..5 | camoverlay: corner score (edge density + 4 x frame difference, 0..5) above which the corner under the overlay counts as busy. |
| `calm_ratio` | number | 0..1 | camoverlay: the overlay moves only when the other corner scores below this share of its own. |
| `min_dwell` | number | 0.. | camoverlay: seconds the overlay stays in a corner before it may move (moves happen only between sentence groups). |
| `hide_busy` | number | 0.. | camoverlay: when both corners score above this, the overlay ducks out for that sentence group. |
| `morph_s` | number | 0..2 | camoverlay: seconds of the eased pop in and out. |
| `shadow` | boolean |  | camoverlay: soft two-layer drop shadow under the overlay. |
| `keep_foreground` | string | `auto`, `off` | cutout: auto builds a rush-cached static mask from consistently segmented foreground attached to the presenter (for example a desk microphone), unions it into every scoped overlay alpha and clamps that region over time; off uses the matte unchanged. |

## [captions]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `mode` | string | `running`, `emphasis`, `off` | running = full readable captions (the existing default); emphasis = sparse exact spoken-word cards; off = no captions. |
| `burn` | boolean |  | Burn captions into the master. |
| `clean_repeats` | boolean |  | Conservative stutter cleanup: only for resolved English (configured English, or the detected language when transcribe.language is auto), collapse an immediate case-insensitive repeat of a, an, the, and, but, or, I, we, he, she, they, our or your (never prepositions, so, it, you or my, which can legitimately double: sign in in Chrome). Both tokens must be punctuation-free, in the same cue and sentence, no more than 0.3 s apart, with no edit cut between them. Every other word is kept. Caption text overrides stay verbatim. |
| `style` | string | `clean`, `highlight` | clean = phrase appears; highlight = active word emphasised (vertical formats). |
| `max_chars` | integer | 8..80 | Maximum characters per caption line. |
| `lines` | integer | 1..2 | Lines per caption (1 or 2). |
| `size` | number | 0.01..0.2 | Font size as a share of the frame height. |
| `position` | number | 0.1..0.98 | Baseline of the last line as a share of the frame height from the top. |
| `outline` | number | 0..0.3 | Outline width as a share of the font size. |
| `bold` | boolean |  | Bold captions (the whole line; the highlight style still changes colour only). |
| `shadow` | number | 0..0.3 | Soft drop shadow depth as a share of the font size (0 = none); with the outline it keeps white text readable over bright backgrounds. |
| `box` | number | 0..1 | Opacity of a translucent dark box behind each caption line (0 = no box: the soft outline and shadow only). |
| `srt` | boolean |  | Write captions.srt for platform caption tracks. |
| `vtt` | boolean |  | Write captions.vtt. |
| `max_cps` | number | 5.. | Maximum reading speed in characters per second (spaces count): short cues extend into the gap or merge with a neighbour to meet it; a cue whose speech is faster still is flagged fast. qa gate caption_timing. |
| `min_duration` | number | 0.1..5 | Shortest caption cue (s); shorter cues extend into the gap or merge. |
| `max_duration` | number | 1..30 | Longest caption cue (s); longer cues split. |
| `min_gap_frames` | integer | 0..30 | Smallest gap between consecutive cues, in output frames. |
| `pause_split` | number | 0.1..5 | A pause longer than this (s) ends a caption phrase. |
| `max_late` | number | 0..2 | Longest a cue may start after its first word (s); past it the previous cue gives way (ends early, flagged short). qa gate caption_timing. |
| `place` | string | `auto`, `off` | auto = each cue takes the first baseline clear of faces, registered overlays and busy UI (position, then candidates); off = every cue at position. |
| `candidates` | array |  | Alternative baselines (shares of the frame height) tried after position, in order. |
| `busy` | number | 0..1 | Share of strong-edge pixels behind the caption above which the spot counts as busy UI (screen content only). |
| `halo_above` | number | 0..255 | Mean background luma (0-255) behind the caption above which it gets a soft dark halo instead of the plain outline. |
| `emphasis_build` | boolean |  | Emphasis mode: reveal the exact phrase one spoken word at a time. |
| `emphasis_overlays` | boolean |  | Emphasis mode: allow a card during graphics cards or B-roll; false keeps those picture moments clear. |
| `emphasis_max_per_min` | number | 0..12 | Emphasis mode: maximum cards per minute of edited runtime (the total is rounded down, with one allowed in a short edit). |
| `emphasis_min_gap` | number | 0..600 | Emphasis mode: minimum seconds between card starts. |

## [intro]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `place` | string | `start`, `after_hook` | Where the intro sting plays: start keeps the existing head placement; after_hook opens on a complete spoken hook, then inserts the sting at a sentence and word boundary (falling back to start for a short edit). |

## [render]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `width` | integer | 16..7680 | Master width in pixels. |
| `height` | integer | 16..4320 | Master height in pixels. |
| `fps` | number | 0..240 | Master frame rate; 0 = keep the source rate. |
| `audio_bitrate` | string |  | AAC bitrate of the master (stereo; YouTube recommends 384k). |
| `intro` | string |  | Path to an intro clip joined before the edit (empty = none). |
| `outro` | string |  | Path to an outro clip joined after the edit (empty = none). |
| `bumper_transition_s` | number | 0..1 | Picture dissolve and presenter-tail overlap at intro/outro sting edges (s); 0 explicitly asks for hard cuts. |
| `export_timeline` | boolean |  | Also write an editable timeline (OpenTimelineIO .otio when installed, else an EDL) next to the master. |
| `mezzanine` | string | `ffv1`, `prores` | Codec of the per-piece mezzanine and the composite window parts: ffv1 (lossless, in Matroska) or prores (ProRes 422 HQ, near-lossless, adds one generation). The delivery encode is the only lossy one with ffv1. |
| `keep_mezzanine` | boolean |  | Keep work/mezz/ and work/render/ (mezzanine pieces, window parts, joined picture) after the master passes QA; false deletes them to bound disk use (the range cache still serves heavy stages on a re-run). |

## [qa]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `loudness_tolerance` | number | 0.. | Master integrated loudness must be within this many LU of the target. |
| `max_true_peak` | number or string | ..0 or `platform` | Master true peak must be at or below this (dBTP), or "platform": the first listed platform's true_peak_dbtp (youtube: -1.0). |
| `max_black` | number | 0.. | Longest allowed black run (s) outside the last 3 s. |
| `max_freeze` | number | 0.. | Longest allowed frozen-picture run (s); 0 = do not check. |
| `av_sync_ms` | number | 0.. | Maximum audio/video duration difference (ms). |
| `max_pause` | number | 0.. | Longest pause left between words in the master (s). |
| `min_tail_s` | number | 0.. | edges_clean gate: the master runs at least this long (s) after its last word, so it never ends on the word. |
| `min_lead_s` | number | 0..5 | edges_clean gate and cut planner: minimum seconds before the first word; the planner pads when the source has less room. |
| `caption_min_contrast` | number | 1..21 | captions_render gate: minimum measured contrast of an emphasis card's glyphs against its backing plate. |
| `contact_sheet` | boolean |  | Write out/contact.jpg (one frame every few seconds) for a quick human or model glance. |
| `warn_only` | array |  | Gate names that warn instead of failing. |
| `min_crest` | number | 0.. | Voice chain crest gate: the voice's crest (sample peak and 400 ms window median over speech RMS) must be at least this (dB). Natural speech is 13-16; limiter-flattened speech 8-10. |
| `max_limiter_share` | number | 0..1 | Voice chain limiter gate: the master limiter may be in gain reduction (> 0.5 dB) at most this share of the time (0.05 = 5 %). |
| `max_harshness` | number | 0.. | Harshness gate: the finished voice (work/voice_bus.wav) may be at most this many dB brighter than its source voice (speech energy above 5 kHz relative to the whole band). |
| `max_lowmid` | number | 0.. | Low-mid gate: the finished voice's 150-400 Hz share (relative to the whole band) within this many dB of its source's, either way. |
| `max_boom` | number | ..0 | Boom gate: the finished voice's share under 150 Hz (dB relative to the whole band) at most this, unless it is no more than 1 dB over its source's. |
| `max_pause_floor` | number | ..0 | Voice chain pause-floor gate: room tone in the pauses (10th percentile of frames 120 ms from any word) must be at or below this (dBFS, per channel: the stereo mix and the delivered master carry the voice centred, 3 dB under its mono level). |
| `matte_stability` | number | 0..1 | matte_stability gate: the most a piece's matte may flicker, as the mean share of pixels whose alpha crosses 0.5 per frame on static-camera frames (0.010 = 1 %). |
| `matte_min_area` | number | 0..1 | matte_empty gate: the least share of the frame the subject must cover (alpha >= 0.5) on frames where the face track has a face. |
| `overlay_margin` | number | 0..0.25 | overlay_safe gate: every overlay (camera picture-in-picture, graphics) keeps at least this share of the frame clear on each side, measured on its visible part (a camera card's shadow room may reach the edge); vertical masters also keep clear of each vertical platform's UI bands. |
| `overlay_min_variance` | number | 0.. | overlays_not_blank gate: minimum greyscale variance inside a visible graphics box at its sampled frames. |
| `overlay_min_edge_density` | number | 0..1 | overlays_not_blank gate: minimum share of strong horizontal or vertical detail edges inside a visible graphics box. |
| `min_vmaf` | number | 0..100 | VMAF (only when ffmpeg has libvmaf; informational, never a gate): qa.json info.vmaf flags below_threshold when the lowest VMAF of any mezzanine piece against the same master frames is under this. Not measured when the fit gives the master another shape than the mezzanine. |

## [package]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `llm` | boolean |  | Let the model tier (llm.provider: a detected local server first, then a configured hosted one) propose title variants, a description lead, tags and at least eight complementary thumbnail-copy candidates (all validated by code; rules otherwise). |
| `title` | string |  | Fixed title (overrides generated titles). {topic} and {take} are substituted. |
| `description` | string |  | Description template. Fields: {lead} {chapters} {links} {hashtags} {credits}. |
| `tags` | array |  | Tags always added. |
| `hashtags` | array |  | Hashtags always added (max 3 are used). |
| `category` | string |  | Platform category id (YouTube: 22 People & Blogs, 27 Education, 28 Science & Technology, 20 Gaming). |
| `language` | string |  | Default language of the metadata. |
| `title_max` | integer | 10..100 | Maximum title length. |

## [thumbnails]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `count` | integer | 0..12 | Number of thumbnail candidates. |
| `width` | integer | 64.. | Thumbnail width. |
| `height` | integer | 64.. | Thumbnail height. |
| `text` | string |  | Text on the thumbnail: a fixed string, "auto" (from the package stage) or "" for none. |
| `max_words` | integer | 0.. | Scorecard: maximum words of text. |
| `presenter_source` | string | `auto`, `main`, `cam` | Presenter source for thumbnail cut-outs: auto prefers a dedicated camera rush with a usable face track, main uses the primary rush, and cam requests the camera but falls back to main when it is unavailable. |
| `templates` | array |  | Thumbnail templates, one per candidate in turn (<kind>/<style>). The professional built-ins are thumbnail/split (face over a dimmed screen card/grid), thumbnail/screen-callout (chrome-free 2-3x UI crop), and thumbnail/text-behind (reaction + transcript-backed number over screen context). |
| `attempts` | integer | 1..24 | Maximum frame/crop/copy/grade combinations tried for each candidate. If none passes every gate, the best failed option is kept with a warning in thumbnails.json and the run log. |
| `context_zoom` | array |  | Minimum and maximum screen-context zoom. Chrome is removed before a salient crop in this 2-3x range is chosen. |
| `skin_finish` | number | 0..0.2 | Subtle thumbnail-only frequency-separated skin finish with local Lab tone evening (0 = off; capped at 0.2, pores retained, beard/eyes/brows/lips protected, never generative). |
| `min_phash_distance` | integer | 1..64 | Minimum 64-bit perceptual-hash Hamming distance from an earlier candidate; lower refuses near-identical patterns. |
| `face_range` | array |  | Hard gate: presenter face height as a share of thumbnail height, [min, max] (professional default [0.40, 0.68]); the full face must also remain inside the frame with margin. |
| `min_contrast` | number | 1..21 | Scorecard: minimum WCAG contrast of the text against the pixels behind its glyphs. |

## [shorts]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `enabled` | boolean |  | Cut vertical Shorts from the master (false: none, and qa drops the mezzanine at once). |
| `count` | integer | 0..10 | How many vertical clips to cut from the master (0 = none). |
| `min_s` | number | 3.. | Shortest clip (s). |
| `max_s` | number | 5.. | Longest clip (s). |
| `width` | integer | 16.. | Clip width. |
| `height` | integer | 16.. | Clip height. |
| `fit` | string | `reframe`, `blur`, `crop`, `pad` | How the landscape master fills the vertical frame: reframe = the master's picture (overlays, blur and retouch kept) cropped 9:16 on the face, overlays and captions re-placed for vertical; blur = the source letterboxed on a blurred fill; crop = a centre crop; pad = bars. |
| `group_s` | number | 0.. | reframe: sentences are grouped until a group lasts this long; the crop holds still per group (s). |
| `move_s` | number | 0.05.. | reframe: shortest eased move between groups (s); on an edit cut the crop reframes instantly. |
| `max_speed` | number |  | reframe: fastest crop move, in source frame widths per second (a longer ease when needed, else a cut). |
| `target_lufs` | number | ..0 | Integrated loudness of each Short (LUFS), renormalised from the master's mix. |
| `true_peak` | number | ..0 | True-peak ceiling of each Short (dBTP). |

## [publish]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `target` | string | `youtube`, `none` | Where `rushes publish` uploads. |
| `privacy` | string | `private`, `unlisted`, `public` | Upload privacy. Always sent explicitly and read back. public also needs --confirm-public on the command line. |
| `made_for_kids` | boolean |  | selfDeclaredMadeForKids. |
| `synthetic_media` | boolean |  | containsSyntheticMedia (realistic altered or generated content). |
| `paid_placement` | boolean |  | Declares paid product placement. |
| `publish_at` | string |  | ISO 8601 time for a scheduled publish (privacy stays private until then). |
| `playlist` | string |  | Playlist id to add the upload to (empty = none). |

## [lint]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `banned` | array |  | Regexes that must never appear in public text (titles, descriptions, captions). |
| `soft` | array |  | Regexes that are reported for a second look but do not fail. |
| `proper` | object |  | Spelling fixes applied to captions and metadata: lower-case word -> correct form. |

## [review]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `signoff` | boolean |  | Hold the final render until cut, look and package are signed off for the current stage keys (`rushes signoff`, docs/how-to/sign-off.md); `rushes run --no-signoff` overrides it for one run. |

## [llm]

| Key | Type | Allowed | What it does |
|---|---|---|---|
| `provider` | string | `auto`, `none`, `openai-compatible`, `openai`, `anthropic` | auto = a local OpenAI-compatible server when one answers on loopback (llm.base_url, then llm.local_urls), else deterministic only; none = deterministic only; openai-compatible = the server at llm.base_url (llama.cpp, Ollama, vLLM, LM Studio); openai; anthropic. With openai or anthropic a detected local server is still asked first. |
| `base_url` | string |  | Base URL for openai-compatible servers, e.g. http://127.0.0.1:8080/v1 (llama.cpp) or http://127.0.0.1:11434/v1 (Ollama). |
| `model` | string |  | Model name sent to the provider. |
| `detect` | boolean |  | Look for a local OpenAI-compatible server on loopback (one GET /models per candidate, cached per run). false: never probe. RUSHES_LLM_DETECT=0 turns it off for a process. |
| `local_urls` | array |  | Loopback base URLs to try after llm.base_url (llama.cpp 8080, Ollama 11434, LM Studio 1234); other hosts are never probed. |
| `local_model` | string |  | Model name for the local tier (empty: the first model the server lists). |
| `thinking` | boolean |  | Let a reasoning model think before answering (openai-compatible: chat_template_kwargs.enable_thinking). Off by default: short validated answers do not need it, and thinking can use up llm.max_tokens. |
| `detect_timeout` | number | 0.05..10 | Seconds to wait for a local server to answer GET /models; a down endpoint costs at most this. |
| `api_key_env` | string |  | Environment variable holding the API key (never put keys in profiles). |
| `timeout` | integer | 1.. | Request timeout in seconds. |
| `max_tokens` | integer | 64.. | Maximum tokens per reply. |

## [depth.params]

| Key | Type | What it does |
|---|---|---|
| `vda_short_side` | integer | depth/vda-small: the short side of the frames the model sees, px (a multiple of 14; 280 is its native CPU size, 504x280 for 16:9). The long side follows the aspect ratio, capped at 504x280 pixels' worth. |

## [face.params]

| Key | Type | What it does |
|---|---|---|
| `min_score` | number | Detection confidence below which a face is ignored. |
| `nms` | number | Overlap (IoU) above which two detections count as the same face. |

## [matte.params]

| Key | Type | What it does |
|---|---|---|
| `model` | string | BiRefNet model: auto (CPU or a GPU with under 10 GB of memory -> general-lite; 10 GB or more -> portrait; 24 GB or more -> hr-matting), or one named explicitly (always wins): hr-matting (2048 px input, best hair), portrait (1024 px) or general-lite (1024 px, fastest). Fetch it first: rushes models fetch birefnet-<model>. |
| `precision` | string | ONNX precision. auto uses fp16 on CUDA when onnxconverter-common is installed, otherwise fp32. FP16 is never used on non-CUDA backends; the first remote-worker frame is checked against fp32. |
| `cuda_algo` | string | CUDA EP cuDNN convolution search. exhaustive gives the fastest steady state; heuristic starts faster. |
| `trt` | boolean | Use TensorRT EP ahead of CUDA when ONNX Runtime exposes it. Off by default because engine build is slow. |
| `temporal` | number | Strength of the motion-adaptive temporal alpha filter: 0 = per-frame mattes, 1 = strongest smoothing on still pixels (moving pixels always follow the new frame). |
| `mediapipe_model` | string | matte/mediapipe segmenter: multiclass (hair is its own class; person = 1 - background) or selfie (smaller, single class). |

## brand.toml `[brand]`

| Key | Type | What it does |
|---|---|---|
| `name` | string | Creator or show name (used in descriptions, never invented by a model). |
| `font` | string | Caption/thumbnail font family name (must be installed or in font_dir). |
| `font_dir` | string | Folder with font files for libass and the thumbnail renderer. |
| `text_color` | string | Caption text colour, #RRGGBB. |
| `outline_color` | string | Caption outline colour, #RRGGBB. |
| `accent_color` | string | Accent colour for highlights and thumbnails, #RRGGBB. |
| `logo` | string | Path to a logo image (thumbnails). |
| `links` | object | Links listed in descriptions: label -> URL. |
| `credits` | string | Credits line for the description (music, footage). |
