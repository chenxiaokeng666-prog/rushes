# analyze

**Layer:** source (after ingest)

## What it does

For every rush with picture (the main file and, when there is one, the camera file), one decode makes a low-rate
proxy: `[analyze] fps` samples per second, at most `[analyze] width` pixels wide. On that proxy it builds:

- **A face track** through the `face` engine port: the largest face per sample, median-filtered over about one second
  that never crosses a scene cut. A sample has a face when most of its window does (a single missed detection inside
  a run is bridged, a single stray hit is dropped); the window's boxes are gated to one face first (two people seen in
  turn are never averaged), and its box, score, yaw and pitch are their medians. Each sample also says whether the face is
  **frontal** (looking roughly at the camera).
- **Screen activity**: the mean absolute luma difference between samples at half the proxy width, 0..1, averaged per
  second of the rush.
- **Scenes**: hard cuts, found where the difference jumps well above its neighbours and then refined to the exact
  source frame by decoding only that stretch.

Later stages share this instead of decoding again: matte skips pieces without a face, camoverlay frames the camera on
the median face box and picks calm corners, captions avoid the face, thumbnails pick frontal frames, shorts reframe.

A take with no face visible, or a machine without the face extra under `face.engine = "auto"`, is not an error: the
track is empty and `face_reason` in `analysis.json` says why and how to fix it. An engine named explicitly in
`face.engine` that cannot run fails the stage with the fix (install the extra, fetch the model).

## Engines

| Engine | Licence | Needs | Note |
|---|---|---|---|
| `face/yunet` | MIT | `onnxruntime` (`pip install 'rushes[face]'`) and `rushes models fetch yunet` | Default under `auto`. YuNet 2023mar decoded in numpy; no OpenCV. The model has a fixed 640x640 input, so samples are letterboxed into it. |
| `face/mediapipe` | Apache-2.0 | `mediapipe` (same extra) and `rushes models fetch mediapipe-face-detector` | BlazeFace short range: fast, but misses faces smaller than about a sixth of the frame. |

`face.engine` (default `auto`) picks the engine: `auto` takes the first one whose runtime and model are installed. `[face] params` sets `min_score` (default 0.6) and
`nms` (0.3) for either engine.

## Profile keys it reads

| Key | Default | Meaning |
|---|---|---|
| `analyze.fps` | `5` | Samples per second. |
| `analyze.width` | `960` | Proxy width in pixels (never upscaled); activity uses half of it. YuNet's model has a fixed 640x640 input, so YuNet sees the proxy letterboxed to 640 whatever this is. |
| `face.engine` | `auto` | `face/yunet`, `face/mediapipe` or `auto`. |

It also reads `[face] params`, `plugins.allow` and `hardware.accel` (engine choice).

## Inputs and outputs

- Input: `work/ingest.json` and the rushes it names (hashed in full for the cache key).
- `work/analysis.json` (`rushes.analysis/1`): per rush role, `faces` (one entry per sample: take time `t`, `box`
  `[x, y, w, h]` normalised or null, `score`, `yaw`, `pitch`, `frontal`), `face_stats` (`found`, `present`,
  `median_box`, `jitter`), `frontal` (`share`, `of_faces`), `activity` (per second), `scenes` (`t`, source `frame`),
  `face_engine` and `face_reason`. Times are take time: rush time minus the rush's sync offset.

## GPU and hardware

The proxy decode uses the GPU when `hardware.accel` allows it (`auto`, the default): CUDA (`scale_cuda`) on an NVIDIA
card, VAAPI (`scale_vaapi`) where there is a render node (AMD, Intel). Only the sampled frames are scaled, on the GPU, so
the CPU never touches a full-size frame. A decoder that fails falls back to the next one and finally to a threaded CPU
decode; a rotated rush always decodes on the CPU. `state.json` `stages.analyze.decode` records the decoder each rush
used. The samples are the same whatever the decoder (the fps filter on the same timestamps), so the stage key does not
depend on it. The face engines run on the CPU.

With 8 GB of RAM or more, the main and camera rushes decode side by side; the face engine runs on one rush at a time
(the other rush decodes meanwhile). The proxy (MJPEG, about 50-100 kB a sample at 960 px) needs roughly 1-2 GB per
hour of rush in the run folder while the stage runs and is deleted after it.

Progress: the stage reports samples done for each rush and step (`main: decode 1200/2787`, `cam: face 400/2787`)
as `progress` events; the fraction covers decode and face steps of every rush.

## How to drive it

```
rushes run <take> --profile talking-head --only analyze
rushes run <take> --profile talking-head --set face.engine='"face/mediapipe"' --only analyze
```
