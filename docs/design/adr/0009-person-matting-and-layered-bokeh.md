# 0009: Permissive person matte by default; SAM 3 + MatAnyone 2 as a plugin; clean-plate layered bokeh

## Status
Proposed.

## Date
2026-12-09

## Context
Background blur and cut-out camera overlays fail visibly at hair and hands. Evidence from the research notes:
- MatAnyone 2 (mask-guided video matting, CVPR 2026) leads the open benchmarks (VideoMatte240K MAD 4.04, dtSSD 1.13;
  about 35 fps at 1K on an H100, 3.4 GB at 1K and 22.4 GB at 2K) but is S-Lab 1.0, **non-commercial**, CUDA-first.
- SAM 3 gives the first-frame person mask from a text prompt; custom Meta licence (commercial use allowed, with a
  prohibited-use list), gated weights.
- RVM, used by the predecessor pipeline, is GPL-3.0 and more than twice the portrait error of current models
  (P3M-500-NP MAD 10.89 vs about 4-5).
- BiRefNet (MIT code and weights; HR-matting and portrait variants) is the only permissive high-quality matte found, and
  it has no temporal variant. No permissively licensed video matting model was found that beats BiRefNet plus temporal
  smoothing.
- rembg's default model (BRIA RMBG-2.0) is CC BY-NC; HyperFrames' and OpenMontage's u2net cut-outs flicker more than
  RVM (1.32 % vs 0.76 % of pixels flipping per frame).
- Halo and smear in portrait blur come from blurring across the subject boundary with one depth map; a clean background
  plate blurred once removes them by construction. Video Depth Anything Small is Apache-2.0 (Base and Large are
  CC-BY-NC, to be verified at source).

## Decision
- **`matte` port, engines:**
  - `birefnet` (core default for quality): BiRefNet HR-matting or portrait, model named explicitly (never rembg's
    default), run at about 1024 px on the kept ranges, plus the Rushes **temporal alpha filter**: motion-adaptive EMA,
    guided-filter upsample against the full-resolution luma clamped between the eroded and dilated low-resolution
    matte, and a 0.8 px feather. ONNX Runtime with the best available execution provider.
  - `mediapipe` (core, fast): the Apache-2.0 selfie segmenter plus the same temporal filter; real time on CPU, good
    enough for a small corner **Cam overlay**.
  - `matanyone2` (plugin, non-commercial, out of process): SAM 3 first-frame mask (or a user mask) -> MatAnyone 2 at
    about 1080p -> guided upsample by core. Opt-in through `plugins.allow`; the **Master**'s gate report flags it.
- **`bokeh` stage:** subject **Matte** -> **Clean plate** per shot (temporal median of frames where the subject moved,
  else push-pull fill of the dilated subject hole; optional empty-room clip in the **Take**) -> plate split into 2-3
  depth layers from Video Depth Anything **Small** (or no depth: a flat blur) -> each layer blurred once in linear light
  with disc kernels -> sharp subject composited over it with edge decontamination
  (`out = I + (1 - a)(B' - B_old)` in the soft-edge band) -> camera grain re-added. Default strength moderate
  (about 2.5 % of frame width maximum circle of confusion); a `keep_sharp` depth threshold keeps near objects (a
  microphone) sharp.
- **Matte stability gate:** share of pixels whose alpha crosses 0.5 between consecutive frames on static-camera ranges,
  thresholded per profile (default: no worse than 1.0 %); and a halo gate on the composite edge band.

## Alternatives considered
- **MatAnyone 2 as default**: best quality, but non-commercial terms would make every default user's output legally
  unclear. Rejected; plugin.
- **RVM**: GPL and weaker. Excluded from core; may be wrapped as a plugin by a third party.
- **Per-frame depth blur of the whole frame** (the predecessor's v1): halos and shimmer. Rejected for the clean-plate
  method.
- **Diffusion bokeh (Any-to-Bokeh) or diffusion matting (VideoMaMa++)**: higher ceilings, impractical speed (VideoMaMa++
  1.17 fps at 1K on an H100) and unclear licences. Reference only.

## Consequences
- The temporal alpha filter is a Rushes-built component (a true gap) with its own property tests (bounded change on
  static input, idempotent on a constant matte).
- A benchmark clip (public-domain, single person, desk) and a matte comparison report are part of v0.2's definition of
  done; the default engine may change by a later ADR if a permissive model wins on that report.

## Addendum (2026-12-09): default BiRefNet model depends on the hardware
Measured on CPU at 1080p (public-domain benchmark clip, 8 GB memory cap): `general-lite` peaks at 6.2 GB per worker
(about 6.5 s a frame, stability 0.11 % of pixels per frame, clean edges); `portrait` needs about 7.6 GB for the ONNX
session alone and was killed under the 8 GB cap; `hr-matting` takes a 2048 px input, about four times the activations
(estimated 24 GB). So `matte.params.model` defaults to `auto`, resolved by the engine selection and the hardware plan:
CPU, or a GPU with under 10 GB (or unknown) -> `general-lite`; a GPU with 10 GB or more -> `portrait`; 24 GB or more
-> `hr-matting`, counting the **total** memory of the GPU ONNX Runtime uses (device 0 of the visible devices), so the
choice is the same on every run of a machine. It is resolved once per stage and backend (every piece of a run gets the
same model; a fallback to CPU takes the CPU rule). A model named explicitly always wins. `rushes doctor` reports the resolved model and the
reason; the range cache is keyed on the resolved model. `matte/mediapipe` stays the fast preview engine.
