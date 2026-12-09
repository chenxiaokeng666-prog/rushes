# matte

**Layer:** picture (after audio). Off by default (`[matte] enabled = false`).

## What it does

For every kept piece of the edit, a soft alpha of the person on camera: `work/matte/<piece>.mkv`, FFV1 `gray16le`,
exactly the piece's frames at the rush's own size (0 = background, 65535 = subject). Skin retouch, background blur
(bokeh), cut-out camera overlays and thumbnail cut-outs read it. The camera rush is the take's camera file when it has
one, else the main file; pieces are mapped to it with its sync offset.

Per piece, the engine is asked for the piece's **source** frame range (padded by half a second on each side so the
temporal filter is warm at the first frame). Results are cached per range in the user cache folder, so after an edit
only the pieces whose source range changed are matted again (`cache.range_max_gb` caps the cache).

Every engine's raw matte goes through the same steps: inference at low resolution, a guided-filter upsample against the
full-resolution luma that may only move the edge inside the low-resolution matte's own 3x3 band (no dark-hair smear),
the motion-adaptive temporal filter (still pixels average over frames, moving pixels follow at once; strength
`matte.params.temporal`), and a 0.8 px feather at 1920 px wide.

A piece where the analyze face track has no face at any sample (a screen-only piece, the camera pointed away) is
**skipped** with a reason in `matte.json`; it never gets an empty subject. Without a face track (analyze skipped, or no
face engine installed) every piece is matted.

## Engines

| Engine | Licence | Needs | Note |
|---|---|---|---|
| `matte/birefnet` | MIT (code and weights) | `onnxruntime` (`pip install 'rushes[matte]'`) and `rushes models fetch birefnet-<model>` | Default. `matte.params.model`: `auto` (default, see below), `hr-matting` (2048 px input, best hair, very heavy), `portrait` or `general-lite` (1024 px). Always a BiRefNet model; rembg and its non-commercial default model are never used. Slow on CPU (about 6.5 s a frame with general-lite); a GPU backend (CUDA, ROCm, CoreML, DirectML) is used when ONNX Runtime offers it. |
| `matte/mediapipe` | Apache-2.0 | `mediapipe` (same extra) and `rushes models fetch mediapipe-selfie-multiclass` | Fast on CPU; softer at hair. Good enough for a small corner camera overlay. `matte.params.mediapipe_model`: `multiclass` (default) or `selfie`. |

Memory per worker on CPU (measured at 1080p): `matte/mediapipe` about 0.5 GB; `matte/birefnet` 6-8 GB with the
1024 px models (`general-lite` about 6.4 GB, `portrait` about 8 GB); `hr-matting` at 2048 px needs roughly four times
the activations (an estimated 24 GB), so on a CPU-only machine with less memory than that choose `portrait` or
`general-lite`. `rushes doctor` plans workers from the engine's `mem_gb`.

`matte.params.model = "auto"` (ADR 0009 addendum) picks the BiRefNet model from the backend and measured memory: CPU,
or a GPU whose free memory is unknown or under 10 GB, gets `general-lite` (measured 6.2 GB peak, clean edges); a GPU
with 10 GB or more free gets `portrait`; 24 GB or more gets `hr-matting`. A model named explicitly always wins.
`rushes doctor` shows the resolved model and why; the run records it in `state.json` (`resolved`), and the range cache
is keyed on the resolved model. `matte/mediapipe` stays the fast preview engine.

`matte.engine` names the engine (`matte/birefnet`, or the short name `birefnet`; `auto` takes the first one whose
runtime is installed). An engine that cannot run fails the stage with the fix.

## Profile keys it reads

| Key | Default | Meaning |
|---|---|---|
| `matte.enabled` | `false` | Run the stage. |
| `matte.engine` | `matte/birefnet` | Engine id. |
| `matte.params.model` | `auto` | BiRefNet model (`auto`, `hr-matting`, `portrait`, `general-lite`). |
| `matte.params.temporal` | `0.6` | Temporal filter strength, 0..1. |
| `matte.params.mediapipe_model` | `multiclass` | MediaPipe segmenter. |
| `cache.range_max_gb` | `20` | Range cache cap. |

## Writes

`work/matte/<piece>.mkv` and `work/matte.json` (`rushes.matte/1`): per piece the engine, backend, frames, source range,
`stability` (mean share of pixels whose alpha crosses 0.5 between consecutive frames, on static-camera frames: no scene
cut and analyze activity at most 0.04 in that second) and `area` (mean share of the frame with alpha >= 0.5 on frames
with a face), or `skipped` with the reason.

## Gates (in qa)

- `matte_stability`: every piece's stability at most `qa.matte_stability` (default 0.010, 1 % of pixels per frame).
- `matte_empty`: every piece with a face covers at least `qa.matte_min_area` (default 0.02) of the frame.
