# 0006: Decide the edit on words first; run picture work only on kept pieces; one mezzanine; overlays then captions last

## Status
Proposed. Changes the v0.1 single-pass render.

## Date
2026-12-09

## Context
v0.1 renders the **Master** in one ffmpeg pass: select the kept **Pieces**, apply fit/LUT/picture-in-picture, burn
**Captions**, encode. v0.2 adds work that an ffmpeg filter cannot do (matting, clean-plate **Bokeh**, skin evening,
animated **Graphics** from a browser renderer). The private predecessor pipeline found that a single filter graph with
every **Overlay** queued future frames of all of them (28 GB, killed under an 8 GB cap), and that concatenating
separately rendered pieces drifted up to 0.5 s against the voice unless frame counts were rounded cumulatively. The
video-use rules require subtitles last, per-segment extract then lossless concat, 30 ms audio fades at every cut,
PTS-shifted overlays and output-timeline caption offsets.

## Decision
1. **Words before pixels.** The words **Layer** (transcribe, retakes, plan, cut) fixes the **Edit decision list**
   before any picture work. Picture stages receive the **Pieces** and process only kept ranges (often 30-60 % less
   footage than the **Rushes**).
2. **Mezzanine.** When any pixel-changing stage (skin, bokeh) is enabled, the last enabled one in layer order writes a
   per-piece **Mezzanine** (FFV1 in Matroska by default; ProRes 422 HQ when `render.mezzanine = "prores"`), cached per
   piece (ADR 0005). The matte stage writes alpha only; cam overlay and graphics write alpha overlay clips. Stages that
   only plan (fit, LUT, zoom path) stay filter plans applied while reading the mezzanine.
3. **Frame-exact piece timing.** Piece *k* starts on frame `round(out0_k * fps)` and lasts
   `round(out1_k * fps) - round(out0_k * fps)` frames; concat lists carry explicit durations. A property test checks
   that the sum of frame counts equals `round(runtime * fps)` for any piece list.
4. **Compose in windows.** The render timeline is split wherever the set of active **Overlays** changes; each window is
   composited with only its own overlays (alpha clips with `setpts=PTS-STARTPTS+T/TB`), then **Captions** are burned
   last inside each window. Windows are written as lossless FFV1 parts, stream-copied together, and the joined
   picture is encoded once for delivery with the chosen encoder. One lossy generation, and no dependence on a hardware
   encoder producing clean GOP boundaries.
5. **Audio** is built once on the **Voice track** with 30 ms fades at every piece edge (equal-power), finished and
   gated independently, then muxed.
6. **Captions** are computed in **Output time** from the **Edit decision list**; a word belongs to a caption only if more
   than half of it lies inside a kept **Piece** (fixes the video-use defect where a removed word leaked into a caption).

## Alternatives considered
- **Keep one ffmpeg pass and add matting as a pre-pass over whole Rushes**: simplest, but mattes footage that is cut
  and re-mattes everything when the cut changes. Rejected.
- **Render in the browser engine end to end** (HyperFrames composition of everything): measured about 4x slower than
  real time at 4K on CPU and re-encodes the camera picture through a screenshot path. Rejected for the main picture;
  kept for **Graphics** only (ADR 0008).
- **ProRes 4444 everywhere**: very large on disk (the predecessor's lesson). FFV1 is lossless and smaller; ProRes is an
  option.

## Consequences
- Disk: a 10-minute 1080p mezzanine is several GB in FFV1; `rushes cache gc` and a `render.keep_mezzanine = false`
  default after a passed **Master** keep it bounded.
- Simple formats with no pixel-changing stages skip the mezzanine and keep the v0.1 single pass (fast path), which
  the e2e test covers.
