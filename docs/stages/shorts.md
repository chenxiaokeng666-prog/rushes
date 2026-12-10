# shorts

**Layer:** derived

## What it does

Finds stand-alone moments in the passed master and renders each as a vertical 9:16 clip. A window is a run of whole kept sentences that starts on a strong opener and ends on a full stop, so a clip never starts or ends mid-thought.

With `shorts.fit = "reframe"` (the default), each Short is built from the master's own picture, not from the raw source:

- **Picture.** The frames come through the render's window path. Those are the mezzanine pieces when skin or bokeh ran (so the retouch and background blur are kept), or else the source pieces, with redaction and the picture plan (denoise, LUT, eq).
- **Crop.** A 9:16 crop the full height of the frame, centred on the face from the [analyze](analyze.md) face track. It holds still for each sentence group (`shorts.group_s`). Between groups it eases (smoothstep, at least `shorts.move_s`, never faster than `shorts.max_speed`), or reframes instantly when the group starts on an edit cut, where the jump cut hides it. A hold is split when the subject would leave it, so the face is inside the crop on every frame. Without a face the crop stays centred, or holds its last position. The face is aimed at the middle of the platform's safe width.
- **Scale.** The crop is applied per frame with `sendcmd` on a `crop`, followed by one lanczos scale. It never uses `zoompan`.
- **Overlays.** The camera card and graphics are re-placed for vertical, not cropped in half. Each keeps its side and its band (top or bottom), is scaled like the picture and capped (a camera card at 45 % of the width), and stacks with others shown at the same time. Each stays clear of the face and inside the safe box.
- **Captions.** Re-burned last in a band just above the platforms' bottom UI zone and centred in the safe width, clear of the right-hand buttons. `captions.mode = "running"` uses the vertical word-highlight style; `off` burns no captions; `emphasis` reuses only the cards selected for the master that fall in this window, with their exact words, accent and timing shifted into Short-local time. The master's 16:9 captions are never in the Short.
- **Safe zones.** Taken from the vertical platform files: `safe_bottom_px`, `safe_right_px` and `safe_top_px`, stated at 1080x1920. If the profile lists no vertical platform, the built-in `shorts` platform is used.

- **Camera moves are ignored.** The push-ins and punch-ins of the moves stage (`work/moves.json`) are applied to the master only. A Short is cut from the base picture before any move, where the face track is true, so a move is never applied twice and the Short does its own reframing.
- **Picture-in-picture.** `picture.layout = "pip"` is not carried into a reframed Short (`pip` in `shorts.json` says so); the [camoverlay](camoverlay.md) camera card is the one that is re-placed for vertical.
- **No room.** An overlay that has no room left while others show (the safe box, the caption band and the face all taken) is left out of that Short and listed in `overlays_skipped` with the reason. Overlays shown at the same time never overlap.
- **Tall sources.** A source taller than 9:16 (a phone frame) is cropped full width, and the crop's height is placed on the face (static for the Short).
- **The mezzanine.** qa keeps `work/mezz` after a passed master when a reframed Short will need it (`shorts.enabled`, `shorts.count > 0`, `fit = "reframe"`, not skipped). The shorts stage removes it when it is done, and also on a cache hit or `stages.skip`, but only once `out/qa.json` says the master passed (a failed or ungated master keeps it for the re-render) and unless `render.keep_mezzanine` is set. A piece that is gone anyway is linked back from the range cache. If it was pruned there too, the Short is built from the source pieces (no skin or bokeh look): a WARNING in the log, a `notice` event (kind `warning`, with the fix), `mezzanine_fallback` in `shorts.json`, and a warning in the review pack.

`blur` (the source letterboxed on a blurred fill), `crop` (a centre crop) and `pad` (bars) are the v0.1 single pass from the source. They remain available. When a Short crosses an after-hook sting, source redactions after it are shifted onto the collapsed A-roll stream before the sting picture is inserted, so their frame ranges still match the final timeline.

**Audio.** The finished mix is cut to the window with short fades (50 ms in, 250 ms out), then renormalised to `shorts.target_lufs` / `shorts.true_peak` (default -14 LUFS / -1 dBTP). This uses the audio chain's own gain solver, with the true-peak limiter in the loop.

**Gates.** Like the master's: exactly the window's frames, and audio and picture within one frame of each other.

**Review.** Every Short has a review id, `short:<h>`, anchored on the take time of its first sentence, so it survives cuts earlier in the edit. Every crop hold has its own `crop:<h>` id. Both are listed in the review pack (`rushes review-pack`).

## Why this tool

- The window finder is deterministic. It keeps only windows between `min_s` and `max_s` seconds of output time, skips windows that open with a connective ("and", "so", "but", "this"), ends on a sentence that finishes with `.` or `!`, and scores on opener strength, filler density, back-references ("as I said", "earlier") and closeness to the middle of the length range. Chosen windows do not overlap.
- Rendering reuses the `render` window path and encoder, so the mezzanine, overlays, GPU encoder and CPU fallback behave the same way as for the master.
- Running captions reuse the chunking rules from [captions](captions.md) in `highlight` style: 2 lines of at most 16 characters (`reframe`) or 18 (the other fits). Emphasis Shorts reuse the selected records from `work/captions.json` instead of selecting a denser set.
- The crop path is a small renderer of this stage's own. The shared crop+scale renderer of the zoom and moves stages (DESIGN 10.10/10.10b) is meant to take it over.

Alternatives:

| Tool | Licence | Note |
|---|---|---|
| AutoClip | MIT | Clip selection for podcasts and talking heads; a possible helper. |
| OpenShorts | MIT core; some parts source-available commercial | Plugin only. |
| RF-DETR | Apache-2.0 (listed sizes only) | Roadmap: subject tracking. |
| MediaPipe | Apache-2.0 | Roadmap: face tracking. |
| PySceneDetect | BSD-3-Clause | Possible shot boundaries for window edges. |
| Ultralytics YOLO | AGPL-3.0 | Plugin only. |

## Profile keys it reads

`[shorts]`, `captions`, `brand_values`, `picture`, `platforms`, `hardware.accel`, `hardware.codec`, `hardware.quality`, `render.audio_bitrate`, `cache.range_max_gb`, `camoverlay.enabled`, `graphics.enabled` and the mezzanine stages' switches.

| Key | Default | Meaning |
|---|---|---|
| `shorts.count` | `1` | How many clips to cut. 0 writes an empty list. |
| `shorts.min_s` | `20.0` | Shortest clip in seconds. |
| `shorts.max_s` | `60.0` | Longest clip in seconds. |
| `shorts.width` | `1080` | Clip width. |
| `shorts.height` | `1920` | Clip height. |
| `shorts.fit` | `"reframe"` | `reframe`, `blur`, `crop` or `pad`. |
| `shorts.group_s` | `6.0` | reframe: sentences are grouped until a group lasts this long; the crop holds still per group. |
| `shorts.move_s` | `0.5` | reframe: the shortest eased move between groups (s). |
| `shorts.max_speed` | `0.6` | reframe: the fastest crop move, in source frame widths per second. |
| `shorts.target_lufs` | `-14.0` | Integrated loudness of each Short. |
| `shorts.true_peak` | `-1.0` | True-peak ceiling of each Short (dBTP). |
| `captions.max_chars` | `32` | The clip uses the smaller of this and 18. |
| `hardware.accel`, `hardware.codec`, `hardware.quality`, `render.audio_bitrate` | see [render](render.md) | Encoder choice and AAC bitrate. |
| `picture.*` | see [picture](picture.md) | Denoise, LUT and eq filters carry over. |
| `platforms` | `["youtube"]` | Vertical platform files give the safe zones (the built-in `shorts` one when none is listed). |

## Inputs and outputs

- Input: `work/edl.json`, `work/ingest.json`, `work/words_out.json`, `work/captions.json`, `work/mix.wav`, `work/picture.json`, `work/sentences.json`, `work/analysis.json`, `work/redact.json`, the mezzanine manifest (when skin or bokeh ran), the overlay manifests and their clips, `out/qa.json`, and the take's `edits.json`.
- `out/short_1.mp4`, `out/short_2.mp4`, ...: the clips, each a little longer than its window (0.2 s before, 0.35 s after).
- `out/shorts.json`: `{schema, items: [...]}`, one item per Short. Each item has: window ids, times, score and text; the file and the encoder used; a title taken from the first sentence; `audio` (target, gain, measured LUFS and true peak); `id`, `key` and `rev` (review); and for `reframe`, `crop` (the size, holds with their `crop:` ids and reasons, moves), `overlays` (where each was re-placed), `captions` (the band) and `safe` (the safe box).
- `work/short<N>.ass`, `work/short<N>.wav`, `work/short<N>.crop`: the captions, audio and crop path (a `sendcmd` script) of each clip.

If no window of whole sentences fits the length range, the list is empty and the log says so.

## GPU and hardware

| Role | Backends (fastest first) |
|---|---|
| encode | cuda, videotoolbox, qsv, vaapi, amf, cpu |

Same selection and CPU fallback as `render`.

## How to drive it

```
rushes run <take> --profile talking-head --only shorts
rushes run <take> --profile talking-head --set shorts.count=3 --set shorts.max_s=45 --only shorts
rushes run <take> --profile talking-head --set shorts.fit=crop --only shorts
rushes run <take> --profile short-vertical
rushes publish <take> --profile talking-head --short 1 --dry-run
```

To skip shorts for a video type, set `stages.skip = ["shorts"]` in the profile.

## How to update the tool

Registry ids: `autoclip`, `openshorts` (plugin), `rf-detr` (roadmap), `mediapipe` (roadmap), `pyscenedetect`, `ffmpeg`.

```
rushes deps check rf-detr mediapipe
rushes deps bump rf-detr
```
