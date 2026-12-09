# render

**Layer:** picture

## What it does

Renders the master video in one ffmpeg pass. The pass selects the kept pieces frame-accurately, applies the picture plan (look, fit, optional camera overlay), burns the captions, muxes the finished audio, and encodes with the fastest encoder that works on the machine. Because everything happens in one pass, the picture is encoded once. Optional intro and outro clips are joined afterwards.

## v0.1 status

**Full.** Single-pass render, GPU encoder with automatic CPU fallback, bumpers, timeline export (done in `cut`). Motion-graphics overlays (lower thirds, link cards, callouts) rendered with HyperFrames as alpha layers are on the roadmap.

## Why this tool

- **FFmpeg** (LGPL, GPL when built with x264 or x265; called as a separate program) is the only engine that covers every hardware encoder.
- `auto` picks the first GPU encoder that passes a real 0.2 s test encode (listing an encoder is not proof that it works). The probe result is cached per ffmpeg build in `~/.cache/rushes` (set `RUSHES_CACHE` to move it).
- If the GPU encode fails at run time, render retries on CPU.
- Codec per accel: h264, hevc and av1 are mapped to `h264_nvenc`, `h264_vaapi`, `h264_qsv`, `h264_videotoolbox`, `h264_amf` (and the hevc and av1 equivalents where they exist), with `libx264`, `libx265` and `libsvtav1` on CPU.

Alternatives:

| Tool | Licence | Note |
|---|---|---|
| SVT-AV1 | BSD-3-Clause-Clear plus AOM patent licence | Used for CPU AV1. |
| HyperFrames | Apache-2.0 | Roadmap: HTML motion graphics rendered as alpha overlays (needs Node 22). |
| Remotion | Source-available | Plugin only. |
| MLT / melt | LGPL-2.1, some modules GPL | Plugin only; an export target, not the renderer. |
| MoviePy, Blender VSE | MIT, GPL | Not used (too slow for this job). |

## Profile keys it reads

`[render]`, `[hardware]`, `captions.burn`, `brand_values.font_dir`.

| Key | Default | Meaning |
|---|---|---|
| `render.width` | `1920` | Master width in pixels. |
| `render.height` | `1080` | Master height in pixels. |
| `render.fps` | `0.0` | Master frame rate; 0 keeps the source rate. |
| `render.audio_bitrate` | `"320k"` | AAC bitrate. |
| `render.intro` | `""` | Intro clip joined before the edit. |
| `render.outro` | `""` | Outro clip joined after the edit. |
| `render.export_timeline` | `true` | Read by `cut`, which writes the timeline. |
| `hardware.accel` | `"auto"` | `auto`, `cpu`, `cuda`, `rocm`, `vulkan`, `vaapi`, `qsv`, `amf`, `metal`, `videotoolbox`, `directml`, `openvino`. |
| `hardware.codec` | `"h264"` | `h264`, `hevc` or `av1`. |
| `hardware.quality` | `20` | CRF, CQ or QP scale; lower is better. 18 to 22 is visually lossless for most footage. |
| `captions.burn` | `true` | Burn captions in. |
| `brand_values.font_dir` | from the brand file | Font folder passed to libass. |

Intro and outro clips are conformed to the master size and frame rate and re-encoded with libx264 (CRF 18), so the join step is always CPU.

## Inputs and outputs

- Input: `work/edl.json`, `work/picture.json`, `work/captions.ass`, `work/mix.wav`, `work/ingest.json`.
- `out/master.mp4`: the master (faststart MP4, AAC audio).
- `out/master.json`: file, runtime, size, encoder used, whether captions were burned, piece count.
- `work/render.filter`: the ffmpeg filter graph, useful when debugging a look.

## GPU and hardware

| Role | Backends (fastest first) |
|---|---|
| encode | cuda, videotoolbox, qsv, vaapi, amf, cpu |
| decode (declared) | cuda, videotoolbox, qsv, vaapi, cpu |

In v0.1 only the encoder is chosen. Decoding is done in software. Run `rushes doctor` to see which encoders were detected and which passed the live probe.

## How to drive it

```
rushes run <take> --profile talking-head --only render
rushes run <take> --profile talking-head --set hardware.accel=cpu --only render
rushes run <take> --profile talking-head --set hardware.codec=hevc --set hardware.quality=22 --only render
rushes run <take> --profile talking-head --set render.intro=./intro.mp4 --set render.outro=./outro.mp4 --only render
rushes run <take> --profile vlog --set render.width=3840 --set render.height=2160 --only picture captions render
```

## How to update the tool

Registry ids: `ffmpeg`, `hardware-encoder-auto-select`, `svt-av1`, `opentimelineio`, `hyperframes` (roadmap), `remotion` and `mlt-melt` (plugins).

```
rushes deps check ffmpeg svt-av1
rushes deps bump svt-av1
```

FFmpeg is installed from your system package manager. The registry pin records the version Rushes was tested with.
