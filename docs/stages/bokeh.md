# bokeh

**Layer:** picture (after matte and skin, before captions). Off in `base`; on in `talking-head` and `screen-tutorial`.

## What it does

Blurs the background behind the person on camera the way a fast lens would, after the recording: the subject stays
exactly as it was, the room behind goes soft. It needs the subject matte. When `bokeh.enabled = true` but
`matte.enabled = false`, the profile remains valid: bokeh records `needs matte`, passes every piece through and does
not fail the run. On a single-camera take it writes the **mezzanine** (the last pixel stage), on top of skin's retouch.

Blurring a frame that still holds the person smears their colours into the background around them (the glow around
every webcam blur) and leaves the old background in the hair as a rim. Bokeh avoids both by construction (ADR 0009):

1. **Base.** Per kept piece of the presenter rush, at the output rate on the grid render cuts on (as
   [matte](matte.md)): skin's piece when skin retouched it, else the rush. It is decoded as its stored YUV planes.
2. **Clean plate.** Up to 48 frames spread over the piece, at most 960 px wide: each pixel is the temporal median of
   the frames on which it was background (outside the subject's alpha, grown by 0.4 % of the width), so wherever the
   subject moved, the real background behind them comes back; the rest is filled by push-pull interpolation from
   the background around it. A piece whose camera moves (analyze activity) fills each frame's hole from that frame.
3. **Depth** (`depth.engine`): `flat` (default) blurs the whole background at one strength. `vda-small` (Video Depth
   Anything Small) gives relative depth: the blur grows with distance behind the subject's plane, and objects nearer
   than the subject by more than `bokeh.keep_sharp` of the depth span (a microphone) stay sharp.
4. **Blur.** Each frame's background (the frame outside the subject, the plate behind them) is blurred in linear light
   with anti-aliased disc kernels: one blur per layer radius, each pixel between the two radii around its own circle
   of confusion. The largest disc's diameter is `bokeh.strength` x 2.5 % of the frame width. No highlight is lifted
   (a lift glowed along window bars on real footage), so a clipped window stays exactly as bright as it was.
5. **Composite.** First the matte's soft band (0.02 <= alpha < 1) is refined: a guided filter guided by the frame's
   luma moves it onto the picture's edge, and a band pixel that lies outside the envelope of every background
   estimate (the plate, the darkest and brightest background within 12 px) by more than 0.05 gets the least alpha
   that explains it (a dark sleeve edge the matte missed comes back as subject). On the soft edge the camera saw
   `I = a F + (1 - a) B_old`; bokeh writes `aF + (1 - a) B_new` with `aF = clip(I - (1 - a) B_old, 0, a)` and
   `B_old` the background under the edge (a full-resolution push-pull of the frame weighted by `(1 - a)^4`: no
   threshold, no erosion), faded in over `B_new` with `smoothstep(0.02, 0.10, a)`. Bounded: no pixel can go below
   `(1 - a) B_new` or above `a + (1 - a) B_new`, so a wrong `B_old` gives no black rim and nothing clips, which is `a F + (1 - a) B_new`: no rim of the old background,
   no division by alpha. Where alpha is 1 the frame is untouched.
6. **Grain.** The camera's noise (robust temporal and spatial estimates on flat background, the smaller one) is added
   back where the blur removed it (`bokeh.grain`), seeded per source frame so a re-run is identical.
7. **Face sharpen** (`bokeh.face_sharpen`, default 0): a very gentle unsharp mask inside an ellipse on the analyze face
   box, detail clipped to 12 levels. Never a model (ADR 0010).
8. **Splice.** The result goes back to the base's YUV layout and every stored sample of a pixel whose alpha is exactly
   1 is copied from the base before the lossless FFV1 encode: the subject is bit-exact (checked on the written file).

Pass-through with a recorded reason, never a failure: no matte (matte off, a matte of a separate camera rush, or a
piece the matte skipped: no face, outside the rush), a piece outside the rush. A passed-through piece that skin
retouched is delivered as skin's file, so the retouch is never lost. When no piece at all was blurred, qa lists a notice
(`bokeh: enabled but no piece was blurred (<reasons>)`) in `qa.json` `notices`: the master has no bokeh although it
was asked for.

**Screen plus camera takes.** `output_ranges()` reports the frame-exact bodies of layout's full-frame face
appearances. Those ranges consume camera bokeh; screen ranges and the rounded/circle/cut-out camera card consume skin
or the raw camera instead. Bokeh may cache a whole intersecting EDL camera piece, but only the reported full-frame
spans read it. The explicit range report also lets matte range scoping count bokeh as a consumer without treating the
cut-out card as blurred.

## Tools

| Tool | Licence | Role |
|---|---|---|
| NumPy, SciPy, Pillow | BSD, BSD, HPND | Plate, blur, composite, YUV. No OpenCV. |
| Video Depth Anything Small, ONNX export (`rushes models fetch video-depth-anything-small-onnx`) | Apache-2.0 (code and Small weights) | Optional depth (`depth.engine = "vda-small"`); ONNX Runtime on CUDA, ROCm, CoreML, DirectML or CPU, or a remote worker's GPU. Base and Large are non-commercial and never used. |
| FFmpeg | LGPL/GPL (external program) | Decode and FFV1 encode. |

The VDA file is a community format conversion of the upstream Small checkpoint (upstream publishes PyTorch weights
only); the registry pins it by sha256 and records the upstream checkpoint it was made from. It takes 32-frame windows at
a short side of `depth.params.vda_short_side` (280 px by default, 504x280 for 16:9); windows overlap by 10 frames and
each one's scale and shift is fitted to the previous one, so a piece has one relative depth scale.

## Profile keys it reads

| Key | Default | Meaning |
|---|---|---|
| `bokeh.enabled` | `false` | Run the stage. |
| `bokeh.strength` | `0.8` | Largest blur disc's diameter as a share of 2.5 % of the frame width (`0.45` in the two presenter built-ins). |
| `bokeh.keep_sharp` | `0.1` | With a depth engine: what is nearer than the subject by this share of the depth span stays sharp. |
| `bokeh.grain` | `true` | Add the camera's noise back where the blur removed it. |
| `bokeh.face_sharpen` | `0.0` | Gentle unsharp mask on the face (0.35 is a typical gentle value). |
| `depth.engine` | `"depth/flat"` | `flat` or `vda-small`. |
| `depth.params.vda_short_side` | `280` | vda-small's input short side (multiple of 14). |
| `stages.skip`, `skin.enabled`, `bokeh.enabled` | | Whether bokeh writes the mezzanine (it does whenever it runs). |
| `render.mezzanine` | `ffv1` | Codec of the pieces written (the bit-exact subject holds for FFV1). |
| `cache.range_max_gb` | `20` | Range cache cap (blurred pieces and depth ranges are cached). |
| `plugins.allow`, `hardware.accel`, `hardware.remote`, `hardware.remote_families` | | Depth engine selection and backend. |

## Reads and writes

- Reads `work/layout.json`, `work/matte.json` and `work/matte/<piece>.mkv`, `work/skin.json` and skin's piece,
  `work/analysis.json` (face track, camera activity), the EDL and the presenter rush.
- `work/bokeh/<piece>.mkv`: exactly the piece's frames at the output rate, the rush's size, pixel format and colour tags
  (`work/bokeh/cam/<piece>.mkv` for a separate camera).
- `work/bokeh.json` (`rushes.bokeh/1`): per piece the base (`skin` or `source`), depth engine and backend, plate kind,
  grain, and the gate measurements; or `skipped` with the reason.
- `work/mezz/<piece>.mkv` and `work/mezz.json` (a passed-through skin piece is listed with `passthrough: "skin"`).

## Gates (in qa)

`bokeh_halo` (halo score of the composite at most 0.05 above the source's on the same alpha), `bokeh_halo_p90` (the
90th percentile of the per-pixel halo deviation at most 0.10 above the source's; the 99th saturates at the cap of 1
even in the source), `bokeh_band_range` (on every frame, measured on an at-most-960 px proxy of the stored luma: the
output, source and background use the same source colour matrix; at most 1e-4 of the soft band's pixel-frames may lie
outside the local [min, max] by more than 0.05 plus one stored luma code of rounding uncertainty, or be clipped),
`bokeh_plate_flicker`
(the blurred background flickers no more than the source's on static frames), `bokeh_subject` (0 alpha-1 samples
changed in the delivered piece; left out when the mezzanine is ProRes, which is not checked bit-exact:
`subject_changed` is null then).

## Speed

The default flat-depth path builds its plate and blur at 960 px, converts that static result straight to full-size
planar YUV once, then composites six ordered frames in parallel. It avoids full-size float RGB and keeps solid
subject samples exact. On the synthetic 3840x2160 benchmark (`scripts/bench_bokeh.py --frames 6`, 24-thread CPU),
the bokeh/2 reference steps total 0.45 fps; bokeh/3's serial steps total 4.62 fps and its six-worker frame pool runs
at 15.24 fps. Dynamic depth and opt-in face sharpen retain their more expensive paths. The render-graph alternative
was rejected: it would duplicate the cached plate, matte-edge QA, deterministic per-frame grain and
subject-preservation logic in an ffmpeg graph and make previews and range-cache reuse harder. The pool normally holds
at most two pending full-resolution frames per worker, but also caps their conservative byte estimate to the smaller
of 1 GiB and one quarter of current memory headroom (with one frame as the minimum); 4K/8K and 4:4:4 inputs therefore
retain fewer frames. `RUSHES_FRAME_THREADS` controls its worker count and skin's together.
