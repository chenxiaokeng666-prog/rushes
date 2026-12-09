# shorts

**Layer:** derived

## What it does

Finds stand-alone moments in the passed master and renders each as a vertical 9:16 clip with word-highlight captions. A window is a run of whole kept sentences that starts on a strong opener and ends on a full stop, so a clip never starts or ends mid-thought. Audio comes from the finished mix, cut to the window with short fades.

## v0.1 status

**Simple.** Window finder plus a blurred-background or crop vertical fit. Face and subject tracking (follow the speaker with RF-DETR and MediaPipe, smoothed, then crop) is on the roadmap. Until then a `crop` fit centres the frame and does not follow anyone.

## Why this tool

- The window finder is deterministic. It keeps only windows between `min_s` and `max_s` seconds of output time, skips windows that open with a connective ("and", "so", "but", "this"), ends on a sentence that finishes with `.` or `!`, and scores on opener strength, filler density, back-references ("as I said", "earlier") and closeness to the middle of the length range. Chosen windows do not overlap.
- Rendering reuses the `render` encoder, so the GPU encoder and CPU fallback behave the same way.
- Captions reuse the chunking rules from [captions](captions.md) in `highlight` style, 2 lines of at most 18 characters, placed in the safe area.
- The picture look from `picture` (denoise, LUT, eq) carries over. Picture-in-picture does not.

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

`[shorts]`, `captions`, `brand_values`, `picture`, `platforms`, `hardware.accel`, `hardware.codec`, `hardware.quality`, `render.audio_bitrate`.

| Key | Default | Meaning |
|---|---|---|
| `shorts.count` | `1` | How many clips to cut. 0 writes an empty list. |
| `shorts.min_s` | `20.0` | Shortest clip in seconds. |
| `shorts.max_s` | `60.0` | Longest clip in seconds. |
| `shorts.width` | `1080` | Clip width. |
| `shorts.height` | `1920` | Clip height. |
| `shorts.fit` | `"blur"` | `crop`, `blur` or `pad`. |
| `captions.max_chars` | `32` | The clip uses the smaller of this and 18. |
| `hardware.accel`, `hardware.codec`, `hardware.quality`, `render.audio_bitrate` | see [render](render.md) | Encoder choice and AAC bitrate. |
| `picture.*` | see [picture](picture.md) | Denoise, LUT and eq filters carry over. |
| `platforms` | `["youtube"]` | Vertical platform profiles move captions above their interface area. |

## Inputs and outputs

- Input: `work/edl.json`, `work/ingest.json`, `work/words_out.json`, `work/mix.wav`, `work/picture.json`, `work/sentences.json`, `out/qa.json`, and the take's `edits.json`.
- `out/short_1.mp4`, `out/short_2.mp4`, ...: the clips, each a little longer than its window (0.2 s before, 0.35 s after).
- `out/shorts.json`: `{schema, items: [...]}`, one item per short: window ids, times, score, text, file, encoder used, and a title taken from the first sentence.
- `work/short<N>.ass`, `work/short<N>.wav`: caption and audio files for each clip.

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
