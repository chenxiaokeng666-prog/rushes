# qa

**Layer:** gate

## What it does

Runs deterministic checks on the finished master. If any gate fails, the stage fails and the run stops: nothing is derived from a failing master. The run exits 1 with `kind: gate_failed`; `out/master.mp4` stays on disk for inspection and `rushes publish` refuses it. When the master passes and `render.keep_mezzanine` is false, `work/mezz/` and `work/render/` are deleted. It writes a JSON report and a contact sheet (a grid of frames) so a person or a model can glance at the whole video quickly.

## v0.1 status

**Full** for the gates below. On the roadmap: VMAF (encode quality against the mezzanine, needs an ffmpeg built with libvmaf) and a lip-sync check (audio onsets against mouth motion).

## Why this tool

Every gate is a measurement against a number, so the same master always gets the same verdict. Loudness and peak are measured on the delivered AAC track, not on the pre-encode mix.

| Gate | What it checks |
|---|---|
| `resolution` | Master size equals `render.width` x `render.height`. |
| `frame_count` | The master has exactly the EDL's frames (sum of `f1 - f0`, which is `round(runtime x fps)`); skipped when an intro or outro is joined. |
| `av_sync` | Video and audio durations differ by no more than `qa.av_sync_ms`. |
| `loudness` | Integrated loudness within `qa.loudness_tolerance` LU of `audio.target_lufs`. |
| `true_peak` | True peak at or below `qa.max_true_peak`. |
| `no_clipping` | No clipped samples. |
| `no_black` | No black run of `qa.max_black` seconds or more, except in the last 3 seconds. |
| `no_freeze` | No frozen picture for `qa.max_freeze` seconds (only when above 0). |
| `pauses` | No gap between words longer than `qa.max_pause`. |
| `platform_<name>` | Duration within the platform's limit, for platforms whose orientation matches the master. |
| `edl_valid` | The edit list has no validator rejections. |
| `scan_clean` | `scan` left nothing to review. |
| `captions` | Caption lint notes stay at or below max(2, one per 20 cues). |
| `lint` | No hard match from `lint.banned` in the caption text. Soft matches (`lint.soft`) are reported only. |
| `matte_stability` | Only when the matte stage matted pieces: each piece's matte flickers at most `qa.matte_stability` (share of pixels crossing alpha 0.5 per frame, static-camera frames). |
| `matte_empty` | Only when the matte stage matted pieces: the subject covers at least `qa.matte_min_area` of the frame where the face track has a face. |
| `skin_change_mean` | Only when the skin stage retouched pieces: mean change inside skin at most 1.0/255 per piece (the limit is stated at the default strength and scaled by strength / 0.5 above it). |
| `skin_texture` | Only when skin ran: Laplacian variance of the luma in skin at least 98 % of the source's (pores kept). |
| `skin_shimmer` | Only when skin ran: mean frame-to-frame change of the retouch layer in skin at most 0.25/255 at every strength, measured motion-compensated (the previous frame's layer warped by a landmark affine fit; the fixed-position number is reported as `shimmer_static`, not gated). |
| `skin_outside` | Only when skin ran: the written piece, decoded, is byte-identical to the source decode outside the mask grown by 1 px (whole chroma cells); not compared (null) with a lossy mezzanine codec. |
| `bokeh_halo` | Only when the bokeh stage blurred pieces: the composite's halo score (normalised luminance step across the alpha edge band, `picture.halo`) at most 0.05 above the source's on the same alpha. |
| `bokeh_plate_flicker` | Only when bokeh ran: the blurred background's mean frame difference on static-camera frames no higher than the source background's (+0.05/255). |
| `bokeh_halo_p90` | Only when bokeh ran: the 90th percentile of the per-pixel halo deviation at most 0.10 above the source's. |
| `bokeh_band_range` | Only when bokeh ran: on every frame, at most 1e-4 of the soft band's pixels (0.02 <= alpha < 1) outside the local range of subject and blurred-background luma by more than 0.05, or clipped. |
| `bokeh_subject` | Only when bokeh ran: no stored sample of an alpha-1 pixel differs from the base in the delivered piece (outside the face-sharpen ellipse when that is on); skipped for a ProRes mezzanine. |

Alternatives:

| Tool | Licence | Note |
|---|---|---|
| ffmpeg-quality-metrics and VMAF | MIT; BSD-2-Clause-Patent | Roadmap. Debian's ffmpeg has no libvmaf filter, so a different build is needed. |
| pyloudnorm | MIT | Loudness measurement alternative. |
| A custom lip-sync model | varies | Roadmap; research-grade models have unclear weight licences. |

## Profile keys it reads

`[qa]`, `audio.target_lufs`, `render.width`, `render.height`, `captions.max_chars`, `lint`, `platforms`.

| Key | Default | Meaning |
|---|---|---|
| `qa.loudness_tolerance` | `1.0` | Allowed distance from the target, in LU. |
| `qa.max_true_peak` | `-1.0` | True-peak limit in dBTP. |
| `qa.max_black` | `0.5` | Longest allowed black run, seconds. |
| `qa.max_freeze` | `0.0` | Longest allowed frozen run, seconds; 0 does not check. |
| `qa.av_sync_ms` | `100.0` | Maximum audio and video duration difference. |
| `qa.max_pause` | `1.2` | Longest pause left between words in the master. |
| `qa.contact_sheet` | `true` | Write `out/contact.jpg`. |
| `qa.warn_only` | `[]` | Gate names that warn instead of failing. |
| `qa.matte_stability` | `0.010` | matte_stability limit. |
| `qa.matte_min_area` | `0.02` | matte_empty limit. |
| `lint.banned` | `[]` | Regexes that must never appear in public text. |
| `lint.soft` | marketing-words regex | Regexes reported but not failed. |

## Inputs and outputs

- Input: `out/master.mp4`, `work/edl.json`, `work/scan.json`, `work/captions.json`, `work/words_out.json`.
- `out/qa.json`: `pass`, per-gate results, `failed`, `warned`, and details (resolution, durations, loudness figures, black runs, long pauses, caption lint notes).
- `out/contact.jpg`: contact sheet, one frame every few seconds.

`rushes publish` refuses to run unless `out/qa.json` says `pass`.

## GPU and hardware

CPU only. The checks use ffmpeg analysis filters and NumPy.

## How to drive it

```
rushes run <take> --profile talking-head --only qa
rushes run <take> --profile talking-head --set qa.max_freeze=2 --only qa
rushes run <take> --profile talking-head --set 'qa.warn_only=["pauses"]' --only qa
rushes run <take> --profile talking-head --set 'lint.banned=["\\bsecret project\\b"]' --only qa
```

Use `warn_only` sparingly, and only for gates you have looked at and accepted.

## How to update the tool

Registry ids: `ffmpeg-detectors`, `pyloudnorm`, `vmaf-ffmpeg-quality-metrics` (roadmap), `caption-metadata-lint` (built into Rushes).

```
rushes deps check ffmpeg-detectors vmaf-ffmpeg-quality-metrics
rushes deps bump vmaf-ffmpeg-quality-metrics
```
