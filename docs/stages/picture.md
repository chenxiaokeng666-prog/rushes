# picture

**Layer:** picture

## What it does

Plans the look of the video: single camera or picture-in-picture, how a source with another aspect ratio fills the canvas, optional denoise, a LUT and a simple grade. It does not touch pixels itself. It writes a filter plan that `render` applies in the same single ffmpeg pass as the cut and the captions, so there is no extra generation loss.

## v0.1 status

**Simple.** Layout, fit, denoise, LUT and eq are implemented. Background blur and skin evening are their own stages
now: [bokeh](bokeh.md) (`bokeh.enabled = true`, with the subject matte of [matte](matte.md)) and [skin](skin.md)
(`skin.enabled = true`). Planned: auto-zoom for screen recordings, driven by a cursor and click log.

`[picture] plugins` is reserved and should stay empty. The names it once reserved, `bgblur` and `skin`, fail the stage
with the key to set instead (`bokeh.enabled` or `skin.enabled`); any other name fails too.

## Why this tool

FFmpeg filters are deterministic, fast and need nothing else installed: `hqdn3d` for denoise, `lut3d` for a `.cube` LUT, `eq` for a small grade, `scale`, `crop`, `pad`, `boxblur` and `overlay` for fit and picture-in-picture.

Alternatives:

| Tool | Licence | Note |
|---|---|---|
| BiRefNet (ONNX, matte stage) | MIT code and weights | Soft person matte, see [matte](matte.md). Always an explicit model. |
| MediaPipe | Apache-2.0 | Roadmap: face and person mask. |
| SAM 3 | Meta custom licence (commercial use allowed with a prohibited-use list) | Plugin only. |
| MatAnyone 2 | S-Lab 1.0, non-commercial | Plugin only (`plugins/rushes-matanyone2`, opt in with `plugins.allow`). Never a default. |
| Video Depth Anything | Apache-2.0 (Small); Base and Large CC-BY-NC | Roadmap option for portrait blur. Small only in core. |
| colour-science and OpenColorIO | BSD-3-Clause | Generate a `.cube` LUT, applied with ffmpeg. |
| Gyroflow | GPL-3.0 | Plugin only (stabilization with gyro data). |
| VidStab (libvidstab) | GPL-2+ | Used only inside a GPL ffmpeg build, as a separate process. |

## Profile keys it reads

`[picture]`, `render.width`, `render.height`.

| Key | Default | Meaning |
|---|---|---|
| `picture.layout` | `"single"` | `single` is the main video. `pip` puts the camera file over it in a corner (falls back to `single` with no camera). |
| `picture.pip_corner` | `"bottom-right"` | Corner for the camera: `bottom-right`, `bottom-left`, `top-right`, `top-left`. |
| `picture.pip_size` | `0.22` | Camera width as a share of the frame width. |
| `picture.pip_margin` | `0.025` | Gap to the frame edges as a share of the frame width. |
| `picture.fit` | `"pad"` | `crop` fills the frame, `pad` adds black bars, `blur` fills the bars with a blurred copy. |
| `picture.denoise` | `"off"` | `off`, `light` or `medium` (ffmpeg `hqdn3d`). |
| `picture.lut` | `""` | Path to a `.cube` LUT applied to the main video. The stage fails if the file is missing. |
| `picture.eq` | `""` | Extra ffmpeg `eq` arguments, for example `contrast=1.03:saturation=1.05`. |
| `picture.plugins` | `[]` | Reserved, keep empty: `bgblur` and `skin` are now `bokeh.enabled` and `skin.enabled`. |
| `render.width`, `render.height` | `1920`, `1080` | Canvas size. |

## Inputs and outputs

- Input: `work/ingest.json` (camera file and its offset).
- `work/picture.json`: layout, fit, the list of filters to apply first, canvas size, picture-in-picture geometry and camera offset (`plugins_skipped` is always empty).

## GPU and hardware

CPU in v0.1: everything is an ffmpeg software filter. The hardware table lists ONNX (cuda, rocm, directml, metal, openvino, cpu) and PyTorch (cuda, rocm, metal, cpu) backends for this stage, for the roadmap matting models. Those models will run through ONNX Runtime where possible, with CPU as the fallback.

## How to drive it

```
rushes run <take> --profile screen-tutorial --only picture
rushes run <take> --profile talking-head --set picture.denoise=light --set picture.eq=contrast=1.03 --only picture render
rushes run <take> --profile vlog --set picture.lut=./looks/warm.cube --only picture render
rushes run <take> --profile screen-tutorial --set picture.pip_corner=top-left --set picture.pip_size=0.18
```

## How to update the tool

Registry ids: `ffmpeg`, `colour-science-ffmpeg-lut3d`, `birefnet`, `mediapipe`, `skin-retouch` (roadmap, built into Rushes), `sam-3` and `matanyone-2` and `gyroflow` (plugins).

```
rushes deps check birefnet mediapipe
rushes deps bump birefnet
```
