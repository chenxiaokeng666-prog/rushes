# matte

**Layer:** picture (after audio). Off in `base`; on in `talking-head` and `screen-tutorial`.

## What it does

For the kept ranges that a picture stage will actually consume, a soft alpha of the person on camera:
`work/matte/<range>.mkv`, FFV1 `gray16le`, exactly that range's frames at the **output rate**, at the rush's own size
(0 = background, 65535 = subject). Bokeh consumes whole visible main-picture pieces. A cut-out camera overlay consumes
only its shown sentence groups outside full-face layout beats; its ranges are expanded on both sides by
`camoverlay.morph_s + layout.transition_s`. Hidden groups and the rest of the full-frame camera beats are not matted.
Thumbnail cut-outs infer their selected still independently, and skin does not read alpha. The camera rush is the
take's camera file when it has one, else the main file; ranges are mapped to it with its sync offset.

Per planned range, the engine is asked for those frames on the camera rush **conformed to the output rate** from the
rush's start: the same constant-frame-rate grid render cuts on, so alpha frame `i` is the picture of output frame
`f0 + i` whatever the rush's own rate (a 25 fps camera in a 30 fps edit, a variable-frame-rate phone recording). The
range is padded by half a second on each side so the temporal filter is warm at the first frame. Results are cached
per range in the user cache folder, keyed on the planned rush-frame bounds (which do not move when an earlier piece
changes), the resolved stride and the engine fingerprint. Changing an unrelated overlay span therefore does not
invalidate another range (`cache.range_max_gb` caps the cache).

For a cut-out overlay with `camoverlay.keep_foreground = "auto"`, matte also samples up to 12 of the planned overlay
alphas and their camera pixels across the take. Pixels that stay visually stationary, have recurring segmentation
confidence and belong to a component attached to the stable presenter become one low-resolution static foreground mask. The mask is slightly dilated and feathered, cached
per rush and sampled alpha content, then unioned into only the scoped files consumed by camoverlay. Marked pixels are
clamped to the same alpha on every frame, so a stationary microphone or boom arm cannot turn translucent or flicker.
`work/matte/foreground.mkv` is the one-frame cached mask; no full unscoped take alpha is created.

A piece must lie on the camera rush: one that starts before the rush does (a camera started after the main
recording) or ends more than 2 frames after its last frame is **skipped** with a reason. Up to 2 frames past the end
are clones of the last frame, as render clones them.

Every engine's raw matte goes through the same steps: inference at low resolution, a guided-filter upsample against the
full-resolution luma that may only move the edge inside the low-resolution matte's own 3x3 band (no dark-hair smear),
the motion-adaptive temporal filter (still pixels average over frames, moving pixels follow at once; strength
`matte.params.temporal`), and a 0.8 px feather at 1920 px wide.

`matte.stride` controls low-resolution inference. `1` infers every frame. `2` or `3` infers the first, last and every
stride-th frame; an in-between alpha is reconstructed before temporal smoothing by warping both neighbouring keyframe
alphas into it with OpenCV DIS flow on low-resolution luma, then blending by temporal distance. If the 95th percentile
of the two warped alphas' absolute disagreement exceeds 0.12, that frame is inferred too. `auto` resolves per range:
stride 1 when analyze activity reaches 0.08 or normalized face-centre speed reaches 0.08 frame diagonals/s; stride 3
when the available measures stay at or below 0.012 and 0.015/s respectively; otherwise stride 2 (including missing
analysis). The resolved stride and adaptive inference count are recorded. On a remote run the client sends only the
scheduled keyframes and adaptive refinements in its lossless proxy; the worker simply infers the frames it receives.

**Refinement for coarse mattes** (`matte.refine`, default `off`; experimental). A low-resolution matte
(`matte/mediapipe`) has a wide soft edge: a little alpha over plain background next to the person, too little inside
the edge, and now and then a soft blob on a nearby object. Background blur over it leaves out-of-range pixels in that
band (`bokeh_band_range`). `colour` (or `auto`, which is `colour` over `matte/mediapipe` and `off` over every other
engine) refines the alpha before the stage stores and measures it: every band pixel is re-estimated from smooth local
models of the sure subject and sure background colours around it (`I = a F + (1 - a) B` solved along `F - B`), fading
back to the engine's alpha where the two colours are alike or support is thin; a band pixel with no sure subject in
reach becomes background; alpha never crosses 0.5, is never lowered where the coarse matte is above 0.9, and alpha 1
stays exactly 1; an edge-aware guided filter on the frame smooths the change. Each refined piece is checked against
its coarse matte (`refine_area_loss`, `refine_blockiness` in `matte.json`; the `matte_refine_area` and
`matte_refine_blocks` qa gates).

**Why it is off by default.** On the 1080p benchmark interview it does not lower `bokeh_band_range` (it is worse than raw on the benchmark
windows, 1.1e-2 against 8.9e-3) and does not look better than the raw MediaPipe matte: a vertical seam at the side of the crown, slivers along the shoulder, a hole carved into
the globe beside the hand and stair-stepped wrist edges, where the frame's colours cannot tell subject from
background. A pixel metric that improves while the picture gets worse is not a fix, and it costs 2 to 3 times the
matte's own time on CPU. Use `matte/birefnet` (a GPU or a remote worker) for a blurred master that must pass qa;
`docs/explanation/matting-benchmark.md` has the numbers. When it is on, the engine's range cache never sees the
setting, refined pieces are cached in their own right (switching it re-runs only the refinement), `matte.json`
records `refine` per refined piece, and `state.json` the refine cache hits and misses. With `off` (and with `auto`
over any engine but MediaPipe) BiRefNet's alphas, range-cache keys and stage keys are what they were before the key
existed.

A piece where the analyze face track has no face at any sample (a screen-only piece, the camera pointed away) is
**skipped** with a reason in `matte.json`; it never gets an empty subject. Without a face track (analyze skipped, or no
face engine installed) every piece is matted.

## Engines

| Engine | Licence | Needs | Note |
|---|---|---|---|
| `matte/birefnet` | MIT (code, weights and fp16 converter) | `onnxruntime` + `onnxconverter-common` (`pip install 'rushes[matte]'`) and `rushes models fetch birefnet-<model>` | Default. `matte.params.model`: `auto` (default, see below), `hr-matting` (2048 px input, best hair, very heavy), `portrait` or `general-lite` (1024 px). Always a BiRefNet model; rembg and its non-commercial default model are never used. Slow on CPU (about 6.5 s a frame with general-lite); a GPU backend (CUDA, ROCm, CoreML, DirectML) is used when ONNX Runtime offers it. |
| `matte/mediapipe` | Apache-2.0 | `mediapipe` (same extra) and `rushes models fetch mediapipe-selfie-multiclass` | Fast on CPU; softer at hair. Good enough for a small corner camera overlay. `matte.params.mediapipe_model`: `multiclass` (default) or `selfie`. |

Memory per worker on CPU (measured at 1080p): `matte/mediapipe` about 0.5 GB; `matte/birefnet` 6-8 GB with the
1024 px models (`general-lite` about 6.4 GB, `portrait` about 8 GB); `hr-matting` at 2048 px needs roughly four times
the activations (an estimated 24 GB), so on a CPU-only machine with less memory than that choose `portrait` or
`general-lite`. `rushes doctor` plans workers from the engine's `mem_gb`.

`matte.params.model = "auto"` (ADR 0009 addendum) picks the BiRefNet model from the backend and the **total** memory
of the GPU ONNX Runtime runs on (device 0 of `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`, else device 0): CPU, or a
GPU whose memory is unknown or under 10 GB, gets `general-lite` (measured 6.2 GB peak, clean edges); 10 GB or more gets
`portrait`; 24 GB or more gets `hr-matting`. Total, not free, memory: the choice is the same on every run of a machine.
It is made once per stage and backend, so every piece of a run gets the same model; a fallback from a GPU to the CPU
switches to the CPU choice. A model named explicitly always wins. `rushes doctor` shows the resolved model and why; the
run records it once in `state.json` (`resolved`), and the range cache is keyed on the resolved model. With several
different GPUs set `CUDA_DEVICE_ORDER=PCI_BUS_ID` so CUDA and `nvidia-smi` number them alike. `matte/mediapipe` stays the fast preview engine.

`matte.engine` names the engine (`matte/birefnet`, or the short name `birefnet`; `auto` takes the first one whose
runtime is installed). An engine that cannot run fails the stage with the fix.

On a remote worker, dynamic BiRefNet exports infer ordered frames in batches. `RUSHES_MATTE_BATCH` on the worker sets
the limit (1-32); otherwise it is 4, or 8 on a GPU with at least 24 GB. Before inference, the model/source geometry
and `RUSHES_MATTE_BUDGET_MB` reduce that limit to a deterministic effective width. Batch boundaries restart at each
piece even when tiny pieces share a transport job. The width is a performance setting: alpha may differ at the ULP
level between batch sizes (within one 8-bit code), and the range cache treats them as the same result, so it is not in
the engine fingerprint (precision, model and stride are). It is recorded in `state.json` as
`engines[].cache_material.inference_batch`, and the widths a worker actually used as
`engines[].worker_inference_batches`, for diagnostics only. On a CUDA worker that width is an
upper bound: the worker lowers it to what fits the GPU memory free when the job starts, and halves it when inference
crawls under memory pressure, with a warning event either way (docs/remote-workers.md).

CUDA uses full ONNX Runtime graph optimisation, TF32, `kSameAsRequested` arena growth and explicit input/output
binding. `matte.params.cuda_algo = "exhaustive"` (default) lets cuDNN benchmark convolution algorithms for the best
steady-state speed; use `"heuristic"` when worker startup time matters more. `matte.params.precision = "auto"` builds
one fp16 ONNX copy next to the downloaded model when the converter is installed, while keeping float32 inputs and
outputs. Its name is keyed by the source SHA-256 and converter version, and a `.sha256` sidecar verifies the converted
file. This is CUDA-only; other backends resolve to fp32. On a worker, the first fp16 frame is also inferred with a
low-memory CPU fp32 reference, so full fp16 and fp32 CUDA arenas never coexist. Rushes keeps fp16 only when the mean
alpha drift is at most 0.5/255, the 99.9th percentile at most 4/255 and every pixel within 64/255 (a few matte-edge
pixels always move in half precision; the bulk of the frame must not), with no non-finite values; otherwise the worker logs the measured drift, releases
fp16 and uses fp32 CUDA for that model and device. The resolved precision and converter version are in the range-cache
fingerprint and `state.json` `engines[].cache_material`.

`matte.params.trt = true` puts TensorRT EP ahead of CUDA when ONNX Runtime exposes it, enables its engine cache below
the Rushes models cache, and follows the selected precision. It is off by default because the first engine build can
take minutes. To verify a run, inspect the worker log for `onnxruntime providers`, `effective precision`, and the fp16
numerics check, then inspect `state.json` for `engines[].cache_material.precision` (and `tensorrt`).

## Profile keys it reads

| Key | Default | Meaning |
|---|---|---|
| `matte.enabled` | `false` | Run the stage. |
| `matte.engine` | `matte/birefnet` | Engine id. |
| `matte.stride` | `auto` | `auto`, 1, 2 or 3; inference spacing with flow reconstruction and adaptive refinement. |
| `matte.refine` | `off` | Experimental. `off`, `colour`, or `auto` (`colour` over `matte/mediapipe`, `off` over every other engine). |
| `matte.params.model` | `auto` | BiRefNet model (`auto`, `hr-matting`, `portrait`, `general-lite`). |
| `matte.params.precision` | `auto` | `auto` uses fp16 on CUDA when conversion is available; `fp32` or `fp16` pins it. Non-CUDA backends use fp32. |
| `matte.params.cuda_algo` | `exhaustive` | cuDNN convolution search on CUDA: `exhaustive` or faster-starting `heuristic`. |
| `matte.params.trt` | `false` | Use TensorRT EP when available; its first engine build can take minutes. |
| `matte.params.temporal` | `0.6` | Temporal filter strength, 0..1. |
| `matte.params.mediapipe_model` | `multiclass` | MediaPipe segmenter. |
| `camoverlay.keep_foreground` | `auto` | Build and clamp the cached static attached-foreground mask for cut-out consumers; `off` skips it. |
| `cache.range_max_gb` | `20` | Range cache cap. |

## Writes

`work/matte/<range>.mkv` and `work/matte.json` (`rushes.matte/1`): per range the original piece, output and rush frame
bounds, consumers, resolved stride, engine, backend, rate (`fps`), frames, `stability` and `area`, or `skipped` with
the reason. Foreground-clamped ranges also record `foreground_flicker` and `foreground_pixels`; the top-level
`foreground` record names its algorithm, sample count and cache hit/miss. A whole-piece range retains the historical four-digit file name.

- **Static shot** (what `stability` counts): a pair of consecutive frames where no scene cut from analyze falls between
  them and the analyze activity (mean absolute luma difference per second, 0..1) of the rush second holding the frame
  is at most 0.04. A seated talking head measures about 0.005-0.03; a pan, a zoom or a handheld camera measures more
  and is left out, since the subject's edge legitimately moves there. Activity is used whenever analyze ran, with or
  without a face engine; with no analysis at all every frame counts as static.
- `stability`: the mean share of pixels whose alpha crosses 0.5 between the two frames of a static pair (null when
  the piece has none).
- `area`: the mean share of the frame with alpha >= 0.5 on frames whose nearest face-track sample has a face (every
  frame when there is no face track).

## Gates (in qa)

- `matte_stability`: every piece's stability at most `qa.matte_stability` (default 0.010, 1 % of pixels per frame).
- `matte_empty`: every piece with a face covers at least `qa.matte_min_area` (default 0.02) of the frame.
- `overlay_alpha_stable` (through camoverlay): static attached-foreground alpha flicker at most 0.002 per frame.
- `matte_refine_area`, `matte_refine_blocks` (only when `matte.refine` refined a piece): the refinement lost at most
  1 % of the coarse subject in its box, and added no tile-border structure (blockiness at most 1.5 over the coarse
  matte's own).
