# Blur the background behind a speaker (and even out skin)

Goal: the person on camera stays exactly as filmed, the room behind them goes soft like a fast lens, and optionally
their skin tone is evened a little. Three stages do it, in this order: **matte** (who is the subject), **skin**
(optional retouch) and **bokeh** (the blur). All three are off in every built-in profile.

## 1. Install the extras and the models

```bash
pip install "rushes[matte,face]"
rushes models fetch birefnet-general-lite        # the matte model "auto" picks on CPU or a GPU under 10 GB
rushes models fetch birefnet-portrait            # GPUs with 10 GB or more
rushes models fetch mediapipe-face-landmarker    # skin's face mesh
rushes models fetch mediapipe-selfie-multiclass  # sharpens skin's mask; also the matte/mediapipe engine
rushes models fetch yunet                        # face track (analyze)
```

`rushes models fetch` is the only command that downloads; `rushes run` never does. Each file is checked against its
sha256. `rushes doctor` then shows which matte model and backend your machine will use.

## 2. Turn the stages on in your profile

```toml
# profiles/my-show.toml
extends = "talking-head"

[matte]
enabled = true            # bokeh needs it: bokeh.enabled without matte.enabled is a profile error

[bokeh]
enabled = true
strength = 0.8            # largest blur disc = strength x 2.5 % of the frame width

[skin]
enabled = true            # optional
strength = 0.5            # 0 untouched ... 0.8 at most
```

```bash
rushes run ./my-take --profile my-show
```

## 3. Pick the matte engine for your hardware

| You have | Use | Cost on a 1080p take |
|---|---|---|
| An NVIDIA GPU with 10 GB or more (or a remote worker with one) | `matte/birefnet` (default), `model = "auto"` picks `portrait` | about 2 frames a second on an RTX 5080 over the LAN |
| A smaller GPU, or a CPU and patience | `matte/birefnet`, `auto` picks `general-lite` | about 6.5 s a frame on CPU: fine for a short clip, hours for a long take |
| A CPU and a long take | `matte.engine = "matte/mediapipe"` | about 0.25 s a frame, softer at hair |

Blur over the MediaPipe matte is the riskier choice for qa: its alpha is made at 640 px and its soft edge is wide, so
the blur composite can leave out-of-range pixels in the band (`bokeh_band_range`). `rushes profile validate` and
`rushes run` warn when a profile turns bokeh on over `matte/mediapipe`. Two things help:

- `matte.refine = "auto"` (the default) re-estimates MediaPipe's soft edge from the frame's colours before bokeh
  uses it ([stages/matte.md](../stages/matte.md)). On eight 30-frame windows of the 1080p benchmark interview it took
  `bokeh_band_range` from 6.8e-3 to 7.5e-5 (limit 1e-4; BiRefNet portrait measured 1.2e-4 on the same windows) for
  about 0.2 s a frame on CPU. It cannot fix a person whose colours match the wall behind them.
- For a blurred master that must pass qa on any footage, BiRefNet on a GPU or a remote worker is still the safe
  choice.

`model = "auto"` is resolved once per run for the backend in front (CPU, or a GPU's total memory: under 10 GB
`general-lite`, 10 GB or more `portrait`, 24 GB or more `hr-matting`), and the stage record says which model ran and
why. Set `matte.params.model` to pin one. No GPU here but one on another machine on your network:
[remote workers](../remote-workers.md) send the matte there and keep everything else local.

## 4. Check the result

`out/qa.json` carries the gates of each stage that ran:

- matte: `matte_stability` (at most 1 % of pixels flipping per frame on still shots, `qa.matte_stability`) and
  `matte_empty`.
- bokeh: `bokeh_halo` and `bokeh_halo_p90` (the composite's edge band no further from the source than the source's own
  blend), `bokeh_band_range`, `bokeh_plate_flicker` and `bokeh_subject` (not one sample of the solid subject changed).
- skin: `skin_change_mean`, `skin_texture`, `skin_shimmer` and `skin_outside` (nothing outside the face changed).

When skin or bokeh is on but processed no piece (no face found, matte off for that rush), qa lists a notice instead of
silently passing a master without the effect.

## Why skin stops at 0.8

`skin.strength` above 0.8 is refused. The limit comes from the shimmer gate (frame-to-frame flicker of the retouch,
motion-compensated, at most 0.25 of one 8-bit level): on a 1080p interview with a face about 200 px wide the retouch
measured 0.221/255 at 0.8, 0.249/255 at 0.9 (no margin left) and 0.276/255 at 1.0. The gate stays absolute rather than
loosening with strength, so the cap is where a typical take still passes with room. Skin never generates, restores
or relights a face (ADR 0010); it only evens tone and redness on the pixels that are there.

## Things to know

- **Screen plus camera takes** (`screen-tutorial`): skin and bokeh work on the main rush. When the main rush is the
  screen and you are on a separate camera file, neither touches the camera picture shown in the overlay.
- **Speed**: skin runs about 4x real time on CPU, bokeh about 1.2-1.5 s a frame on CPU (flat depth). Both cache per
  piece, so editing one sentence later re-renders only the pieces that changed.
- **Depth**: `depth.engine = "depth/flat"` (default) blurs the whole background evenly. `"depth/vda-small"` (fetch
  `video-depth-anything-small-onnx`) grows the blur with distance and keeps objects in front of you (a microphone)
  sharp.
- Measured engine comparisons: [explanation/matting-benchmark.md](../explanation/matting-benchmark.md); how mattes
  work and why the gates are what they are: [explanation/matting.md](../explanation/matting.md).

Reference: [stages/matte.md](../stages/matte.md), [stages/skin.md](../stages/skin.md),
[stages/bokeh.md](../stages/bokeh.md).
