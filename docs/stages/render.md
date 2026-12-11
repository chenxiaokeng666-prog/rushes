# render

**Layer:** picture

## What it does

Renders the master video. Every kept piece is cut by frame index on a stream conformed to a constant frame rate (the
exact output rate, e.g. `30000/1001`): a piece starts on source frame `round(src0 x fps)` and lasts exactly `f1 - f0`
frames, so the master always has `sum(f1 - f0) = round(runtime x fps)` frames (checked; a mismatch fails with
`gate_failed`). Two paths:

- **Fast path** (no mezzanine stage enabled, no overlay in `work/overlays/<stage>.json`, no redaction box in `work/redact.json`, no intro/outro, pieces in source
  order): one ffmpeg pass. The kept pieces, the
  picture plan (look, fit, optional camera picture-in-picture), burned captions and the finished audio go to the
  fastest encoder that works on the machine. The picture is encoded once.
- **Window path** (a pixel-changing stage such as skin or bokeh is enabled, overlays are registered, or redaction boxes exist): the last
  enabled pixel-changing stage (the writer) writes `work/mezz/<piece>.mkv` and the manifest `work/mezz.json`
  (`rushes.mezz/1`: each piece written, with its range cache key, or skipped with a reason). Render reads `work/mezz`
  only when a writer is enabled, and only the pieces the manifest lists; skipped pieces are read from the source. A
  missing manifest, or a listed piece found neither in `work/mezz` nor in the range cache, fails the stage with the fix
  (re-run the writer); there is no silent fallback to the source. **Every per-piece writer produces output-rate
  frames**: exactly `f1 - f0` frames at the EDL's `out_fps`. Like matte, a writer decodes on the output grid
  (`range_cache.piece_range(p, out_fps, out_fps, offset)` through `media.cfr_filter(out_fps)`, so a 25 fps camera in a
  30 fps edit is converted once, at that decode). `rushes.mezzanine.write_piece` never converts: another rate or count
  is `gate_failed`, and render checks every piece's count again. The output is split into windows wherever the set of active overlays changes. Each window reads
  its pieces through the picture plan, adds the camera picture-in-picture, blurs the redaction boxes of `work/redact.json` active in the window on each source piece before the picture plan and fit (24x down, up, Gaussian; windows also split where a box starts or ends), composites only its own overlays bottom to
  top (each shifted so its own frame 0 lands on its start), burns the captions last in output time, and is written as
  a lossless FFV1 part (always FFV1; `render.mezzanine` only sets what the pixel stages write). Intro and outro clips
  are conformed to FFV1 parts (plan size, exact rate, the master's colour). The intro is at the head by default or in
  the EDL's frame-exact gap after the hook; the outro remains at the tail. Their audio is
  joined to the mix as PCM. Each sting part is trimmed to its counted CFR frame span and its joins dissolve in place
  for `render.bumper_transition_s` (0.3 s by default), changing no part or master frame count; 0 explicitly requests
  hard cuts. An after-hook sting also lets the presenter's natural post-word tail finish under its opening audio. The
  parts are read as one ffconcat list with explicit durations and encoded once for
  delivery; audio and picture must end within one frame of each other.

**Colour** is decided once per render: the source's tags when it has a known matrix, otherwise BT.709 for HD (720 lines
and up) and BT.601 (smpte170m) for SD, always limited range. Every picture run is tagged with it, RGB(A) overlays are
converted into it, and the master carries `colorspace`, `color_primaries`, `color_trc` and `color_range`.

**Render gates:** the master has exactly the planned frames (edit plus bumpers) and A/V durations within one frame.
Render deletes `out/qa.json` when it starts and writes a failing one (`render.frame_count` or `render.av_duration`)
when one of its gates fails, so `rushes publish` (which also needs render then qa done in `state.json`) never ships an
ungated master.

## v0.2 status

Fast path and window path, frame-exact. Overlays come from `work/overlays/<stage>.json` (`{id, kind, owner, out0, out1, box, clip, z}`, one file per registering stage, cleared when that stage starts,
box normalised to the frame); the stages that register them (camoverlay, graphics) arrive later in v0.2.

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

`[render]`, `hardware.accel`, `hardware.codec`, `hardware.quality`, `captions.burn`, `brand_values.font_dir`, `cache.range_max_gb` (mezzanine pieces restored from the range cache), `stages.skip`, `skin.enabled`, `bokeh.enabled` (which stage writes the mezzanine).

| Key | Default | Meaning |
|---|---|---|
| `render.width` | `1920` | Master width in pixels. |
| `render.height` | `1080` | Master height in pixels. |
| `render.fps` | `0.0` | Master frame rate; 0 keeps the source rate. |
| `render.audio_bitrate` | `"320k"` | AAC bitrate. |
| `render.intro` | `""` | Intro clip; joined before the edit unless `intro.place = "after_hook"`. |
| `render.outro` | `""` | Outro clip joined after the edit. |
| `render.bumper_transition_s` | `0.3` | In-place picture dissolve and presenter-tail overlap at sting edges; `0` requests hard cuts. |
| `render.export_timeline` | `true` | Read by `cut`, which writes the timeline. |
| `render.mezzanine` | `"ffv1"` | Mezzanine and window-part codec: `ffv1` (lossless) or `prores` (ProRes 422 HQ, one more near-lossless generation). |
| `render.keep_mezzanine` | `false` | Keep `work/mezz/` and `work/render/` after the master passes QA. With `false`, window parts go after every render and the mezzanine after a passed QA; a later render links the pieces back from the range cache (the writer does not run again unless its inputs changed), so only the window render is repeated. |
| `hardware.accel` | `"auto"` | `auto`, `cpu`, `cuda`, `rocm`, `vulkan`, `vaapi`, `qsv`, `amf`, `metal`, `videotoolbox`, `directml`, `openvino`. |
| `hardware.codec` | `"h264"` | `h264`, `hevc` or `av1`. |
| `hardware.quality` | `20` | CRF, CQ or QP scale; lower is better. 18 to 22 is visually lossless for most footage. |
| `captions.burn` | `true` | Burn captions in. |
| `brand_values.font_dir` | from the brand file | Font folder passed to libass. |

Intro and outro clips are conformed to the master size, frame rate and colour as lossless parts and go through the same single delivery encode.

Set `intro.place = "after_hook"` to open on speech. The audio stage makes the EDL's sting span part of the mix timeline and replaces that span—not the whole mix—with the conformed intro audio before finishing, so music starts once under the hook and ambience, captions and later cues keep their final output times. Render inserts the conformed intro picture into the same span and muxes the already-finished mix.

## Inputs and outputs

- Input: `work/edl.json`, `work/picture.json`, `work/captions.ass`, `work/mix.wav`, `work/ingest.json`, and when present `work/overlays/<stage>.json` (with its clips); with a writer enabled, `work/mezz.json` (the render is keyed on the manifest, not on the folder) and the pieces it lists.
- `out/master.mp4`: the master (faststart MP4, AAC audio).
- `out/master.json`: file, runtime, size, encoder used, whether captions were burned, piece count, path (`fast` or `windows`), frames, and on the window path the window count, mezzanine codec and writer.
- `work/render/` (window path, kept only with `render.keep_mezzanine`): `window_NNNN.mkv` parts, `intro.mkv`/`outro.mkv`, `joined.ffconcat`, `audio_full.wav` (with bumpers), filter scripts.
- `work/master.filter`: the ffmpeg filter graph, useful when debugging a look.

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
rushes run <take> --profile talking-head --set render.intro=./intro.mp4 --set intro.place=after_hook --from cut
rushes run <take> --profile vlog --set render.width=3840 --set render.height=2160 --only picture captions render
```

## How to update the tool

Registry ids: `ffmpeg`, `hardware-encoder-auto-select`, `svt-av1`, `opentimelineio`, `hyperframes` (roadmap), `remotion` and `mlt-melt` (plugins).

```
rushes deps check ffmpeg svt-av1
rushes deps bump svt-av1
```

FFmpeg is installed from your system package manager. The registry pin records the version Rushes was tested with.
