# skin

**Layer:** picture (after matte, before captions). Off in `base`; on in `talking-head` and `screen-tutorial`.

## What it does

A very faint complexion evening on the face of the person on camera: blotches and red spots calm down, pores, stubble,
lines, eyes, brows and lips stay as they are. It is never generative (ADR 0010): models only place the mask; every
changed pixel comes from classical filters on the frame itself, blended at a low strength.

Per kept piece of the presenter rush selected by `skin.rushes`, at the **output rate** on the grid render cuts on (as
[matte](matte.md)). `auto` uses the separate `cam` role when one exists, otherwise the `main` talking-head role:

1. **Decode** to RGB with the source's matrix and range and ffmpeg's accurate conversion flags (`accurate_rnd`,
   `full_chroma_int`, `full_chroma_inp`). swscale's default rounding darkens a round trip by about 1.3 levels; with these
   flags natural footage comes back within 0.1 level.
2. **Landmarks**: MediaPipe face landmarker (478 points) on a copy at most 1280 px wide, smoothed over frames (EMA
   0.55) and reset when the face jumps more than 1.5 % of its width, so the mask never lags. Every piece gets a fresh
   landmarker: its tracking never carries over from the piece before, so a piece's pixels depend only on its own
   frames (what the range cache key assumes).
3. **Mask**: the face oval grown by 3 % of the face width, minus the eyes, brows, lips and nostrils (their hulls plus
   1.75 %, hard zeros); with the selfie multiclass segmenter (every 5th frame, blended) times face-skin and minus hair;
   minus anything with strong fine texture (the hair guard: stubble, brow hair, the hairline), with a threshold set
   relative to the face's own median texture so a noisy or sharp camera keeps its skin covered; feathered (1.2 %) and
   blended 50/50 with the previous frame's mask; values under 1/512 are 0 after the blend too. `skin.protect_beard` also keeps the jaw, chin and moustache region out
   of tone evening (a generic full-beard prior). When that rush has a subject matte, the face mask is multiplied by
   it, so even the feathered face region cannot leave the tracked presenter.
4. **Frequency separation**: `low = Gaussian(I, 0.45 % of the face width, at least 1.5 px)`. `I - low` (pores,
   stubble, lashes) is never modified.
5. **Tone**: a self-guided filter on `low` (radius 2.2 % of the face width, eps 0.016^2) evens blotches and bumps and
   keeps real edges; its change is low-passed again at the split scale, so it carries no grain and does not shimmer.
6. **Redness**: in CIE Lab, a* is pulled toward the *local* skin mean (sigma 14 % of the face width) only where it is
   redder, by `skin.redness` of the excess; a spot that is red and darker is lifted by half its deficit. The face's
   overall colour never moves.
7. **Carry**: the tone and redness changes are blended 50/50 with the previous frame's, warped by the face's motion
   (an affine fit on stable landmarks: eye corners, nose, forehead, temples, cheekbones; bilinear) and reset when the
   face jumps or is lost. The guided filter answers to the camera's grain frame by frame; without
   this the evening flickers slightly at high strength.
8. `change = strength x (tone mask x d_tone + red mask x d_red)`; zero wherever the mask is 0.
9. **Splice in YUV**: the same frames are decoded as YUV planes (same conform, no matrix step); the change goes
   through the matrix (YUV is linear in the gamma-encoded RGB) and is added to them, with chroma averaged per cell.
   Wherever the mask grown by 1 px is 0, and in every chroma cell it does not reach, the source's own samples are
   written: with the lossless mezzanine the delivered piece is byte-identical to the source there.

All radii are shares of the measured face width, so a 720p proxy, a 1080p camera and a 4K camera behave alike.

Pass-through with a recorded reason, never a failure: a piece outside the rush (as matte), a piece where the analyze
face track has no face at any sample (a screen-only piece, the camera pointed away), and a piece where the landmarker
finds no face on any frame. Frames without a face inside a retouched piece are copied unchanged. When no piece at all was
retouched, qa lists a notice (`skin: enabled but no piece was retouched (<reasons>)`) in `qa.json` `notices`.

For a single-camera talking head, when skin is the last enabled pixel-changing stage (bokeh off, or on without a matte), it writes the **mezzanine** through
`rushes.mezzanine.write_piece` / `skip_piece` / `write_manifest` (`work/mezz.json`); with bokeh on, bokeh reads
`work/skin/<piece>.mkv` and writes the mezzanine. Retouched pieces are cached per source range, keyed on the rush hash,
the range, the algorithm version, the strength, redness and beard keys, the models and the output format, so after an
edit only changed pieces are retouched again.

**Screen plus camera takes.** Skin writes camera pieces below `work/skin/cam/`. The full-frame `face` clips made by
[layout](layout.md), the rounded/circle/cut-out card made by [camoverlay](camoverlay.md), and its morph transitions all
read those pieces. The main screen remains unchanged. Bokeh may replace the camera source for full-frame face bodies,
but the card continues to use skin's piece, so a cut-out never grows a synthetic blurred background.

## Tools

| Tool | Licence | Role |
|---|---|---|
| MediaPipe face landmarker (`rushes models fetch mediapipe-face-landmarker`) | Apache-2.0 | Required: places the mask. Needs the `face` extra (`pip install 'rushes[face]'`). Not downloaded: every piece passes through with the fix (fetched first when `models.auto_fetch_core` is on). |
| MediaPipe selfie multiclass (`rushes models fetch mediapipe-selfie-multiclass`) | Apache-2.0 | Optional: face-skin and hair classes sharpen the mask; without it the oval and the hair guard bound it (`skin.json` says so). |
| NumPy, SciPy, Pillow | BSD, BSD, HPND | The filters. No OpenCV. |

Every open retouch model found is generative (GFPGAN, CodeFormer), so none is used.

## Profile keys it reads

| Key | Default | Meaning |
|---|---|---|
| `skin.enabled` | `false` | Run the stage. |
| `skin.rushes` | `"auto"` | Presenter role: the separate `cam` rush when present, otherwise `main`; `main` or `cam` pins it. |
| `skin.strength` | `0.5` | Blend of the retouch: 0 untouched, 0.5 faint, at most 0.8 (see Gates). |
| `skin.redness` | `0.7` | Share of a red spot's excess a* removed at full strength. |
| `skin.protect_beard` | `false` | Keep the jaw, chin and moustache region out of tone evening. |
| `stages.skip`, `bokeh.enabled` | | Whether skin writes the mezzanine. |
| `render.mezzanine` | `ffv1` | Codec of the pieces written. |
| `cache.range_max_gb` | `20` | Range cache cap. |

## Writes

- `work/skin/<piece>.mkv`: exactly the piece's frames at the output rate, the rush's size, pixel format family and colour
  tags (`work/skin/cam/<piece>.mkv` for a separate presenter camera).
- `work/skin.json` (`rushes.skin/1`): per piece the frames, rush range, frames with a face and four measurements in
  full-scale units (1/255 = one 8-bit level): `change_mean` (mean absolute change over skin, mask >= 0.5), `texture`
  (Laplacian variance of the luma in skin, retouched over source), `shimmer` (mean frame-to-frame change of the
  unrounded change layer over skin, motion-compensated: the previous frame's layer is warped onto this frame by the
  same landmark affine fit, so a retouch that simply moves with the face does not count), `shimmer_static` (the same
  difference at fixed image positions; informational, not gated) and `outside_changed` (samples of the written piece, decoded, that differ from
  the source decode outside the grown mask; `null` with a lossy mezzanine codec such as ProRes, which cannot be
  compared byte for byte); or `skipped` with the reason.
- With skin as the writer: `work/mezz/<piece>.mkv` and `work/mezz.json`.

## Gates (in qa)

`skin_change_mean` (<= 1.0/255), `skin_texture` (>= 0.98), `skin_shimmer` (<= 0.25/255), `skin_outside` (0 samples).
DESIGN 10.7 states the change limit at the default strength; the change grows linearly with the strength, so above
0.5 that limit scales by strength / 0.5. Texture, shimmer and outside are absolute at every strength.

`skin.strength` is capped at 0.8 because of the shimmer limit. On the NASA GISS interview (30 frames of speech with
head motion, face about 200 px wide), compensated shimmer is 0.138/255 at 0.5, 0.221/255 at 0.8, 0.249/255 at 0.9
(no margin) and 0.276/255 at 1.0. The fixed-position numbers are 0.198, 0.317, 0.357 and 0.396.

The `talking-head` and `screen-tutorial` built-ins use the subtler `0.35` strength and turn
`skin.protect_beard = true` on. `base` remains disabled and retains the neutral `0.5` value for derived profiles.

## Speed

The low-frequency correction field is computed at no more than 480 px of face width, then expanded and applied
through the original full-resolution mask; smaller faces keep the prior path. Its independent spatial work uses the
same ordered six-worker implementation as bokeh, with at most two pending full-resolution frames per worker.
Landmark tracking, mask history, change-layer carry, measurements, splice and encoding remain in frame order, so one
worker and six workers produce the same stored samples. `RUSHES_FRAME_THREADS` changes the worker count for both skin
and bokeh without changing cache keys or pixels.

Skin and bokeh remain separate cached stages. Bokeh needs its completed skin piece as a stable, hashed base and scans
it once to build the clean plate before its composite pass. A fused decode would either retain an unbounded piece of
4K frames, still need a second decode, or make bokeh own skin's output/cache and blur the review boundary; none is a
one-pass win that preserves the present stage contracts. Pieces still run one after another, and skin's outside check
decodes each written piece and its source range once more.
