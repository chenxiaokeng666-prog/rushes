# qa

**Layer:** gate

## What it does

Runs deterministic checks on the finished master. If any gate fails, the stage fails and the run stops: nothing is derived from a failing master. The run exits 1 with `kind: gate_failed`; `out/master.mp4` stays on disk for inspection and `rushes publish` refuses it. When the master passes and `render.keep_mezzanine` is false, `work/mezz/` and `work/render/` are deleted. It writes a JSON report and a contact sheet (a grid of frames) so a person or a model can glance at the whole video quickly.

The gates come in families, one function each in `rushes/stages/qa.py`, run in order from `GATE_FAMILIES`: master (size, frames, A/V), sound, picture detectors (black, freeze), edit and text, picture layers, notices, overlays, VMAF. A picture stage with its own gate function (`matte_gates`, `skin_gates`, `bokeh_gates`) is listed in `PICTURE_LAYER_GATES` and qa calls it on the stage's artifact when the stage ran; qa never re-implements those measurements. A stage that reports notices is listed in `NOTICE_SOURCES` (camoverlay: the camera mostly lost; skin and bokeh: on but no piece processed, so the master lacks the effect asked for); its notices go to `qa.json` `notices` and never fail the run.

**Failure semantics** (DESIGN 10.15): a failed gate ends the run with exit 1 and `error.kind = "gate_failed"`; a gate named in `qa.warn_only` is listed under `warned` instead. No stage retries itself to pass a gate. A check that cannot be measured on this machine is recorded in `info` as not available and is not a gate at all.

**VMAF is informational, not a gate.** With an ffmpeg built with libvmaf, qa scores each mezzanine piece against the same master frames (both at the master size) and records `info.vmaf` (`min`, `mean`, `pieces`, `threshold` = `qa.min_vmaf`, `below_threshold`, and the reason it is informational). The reference is the picture before the grade, overlays and captions, which the master carries, so a low score can mean those layers rather than encoding loss; the honest reference, the composed window before captions, is not kept. When the fit gives the master another shape than the mezzanine (pad, crop or blurred fill to another aspect ratio) the score would compare different pixels, so it is not measured (`info.vmaf` says why). Without libvmaf `info.vmaf` says "not available".

**Voice consistency is informational, not a gate.** `info.voice_dynamics.voice_lra` is p95-p10 of K-weighted
three-second timed-phrase windows; between-phrase pauses are excluded. `speech_p90_30s_lufs` lists that series' p90 in each
30-second wall-clock window containing speech, and `speech_p90_spread_db` is the spread between those window values.
Analysis frames are selected by overlap with timed phrases, including short and point-aligned words. With no word
timings, voice consistency is reported as not measured and a notice says that speech was not confirmed.

For a review pack an agent can read (a filmstrip and waveform at each cut, the gate table, the transcript with flags), run `rushes review <take>` afterwards: see [../review.md](../review.md).

## Status

**Full** for the gates below. VMAF runs only with an ffmpeg built with libvmaf. Lip sync is checked when the face-landmarker model and a full-frame presenter appearance of at least six seconds are available; otherwise the report records why it was not checked.

## Why this tool

Every gate is a measurement against a number, so the same master always gets the same verdict. Loudness and peak are measured on the delivered AAC track, not on the pre-encode mix.

| Gate | What it checks |
|---|---|
| `resolution` | Master size equals `render.width` x `render.height`. |
| `frame_count` | The master has exactly the EDL's frames (sum of `f1 - f0`, which is `round(runtime x fps)`); skipped when an intro or outro is joined. |
| `av_sync` | Video and audio durations differ by no more than `qa.av_sync_ms`. |
| `lip_sync` | On full-frame presenter appearances from `layout.json`, the median `jawOpen`/voice lag stays within 67 ms of the documented -133 ms natural mouth lead. A confident failure logs the suggested `rushes.<role>.video_delay_ms` override; QA never re-renders automatically. |
| `loudness` | Integrated loudness within `qa.loudness_tolerance` LU of `audio.target_lufs`. |
| `true_peak` | True peak at or below `qa.max_true_peak`. |
| `no_clipping` | No clipped samples. |
| `no_black` | No black run of `qa.max_black` seconds or more, except in the last 3 seconds. |
| `no_blank_frames` | No flat or near-uniform master frame; the report calls out hits within 0.5 s of a sting boundary. |
| `soft_insert_edges` | Every configured intro/outro edge is a measured gradual transition unless `render.bumper_transition_s = 0` explicitly requests hard cuts. |
| `no_freeze` | No frozen picture for `qa.max_freeze` seconds (only when above 0). |
| `pauses` | No gap between words longer than `qa.max_pause`. |
| `edges_clean` | The video neither starts in the first word nor ends on the last (words-engine edits). Start: the first piece begins at least 0.1 s before the voice's onset on the source envelope, at or after the scene start, the first 0.15 s of the finished voice (`work/voice_bus.wav`) are quiet, and the first 0.2 s have no black run of 0.1 s. End: the last kept word is a sentence end and ends at least 0.15 s before the source's end, the level falls under the floor + 6 dB inside the tail, the master runs at least `qa.min_tail_s` (0.3) past the word, and the last 0.1 s of the finished voice are quiet. Also: voice already sounding at the recording's first frame is only a notice and a review warning (`info.edges.start.unconfirmed_open`), never a failure: `keep` says the first word is whole, no voice follows the edit that the transcript and the removed speech do not account for (`complete_ok`), and the held lead-in frames the render joined (`master.json` `intro_frames`) are the ones the cut planned (`hold_ok`). A cut-off sentence kept on purpose (`edits.json` `keep`) is listed in `info.edges.override`, not failed. Details in `qa.json` `info.edges`. |
| `platform_<name>` | Duration within the platform's limit, for platforms whose orientation matches the master. |
| `edl_valid` | The edit list has no validator rejections. |
| `scan_clean` | `scan` left nothing to review. |
| `captions` | Caption lint notes stay at or below max(2, one per 20 cues). |
| `caption_timing` | Every cue in `captions.json` lasts `captions.min_duration`..`max_duration` (shorter only when the captions stage flagged it `short`, and never under 0.25 s except the one cue of an edit shorter than that), starts at least `captions.min_gap_frames` frames after the previous one, at most `captions.max_late` after its first word and before the edit's runtime, and reads at most `captions.max_cps` unless flagged `fast` (the speech outruns the limit). Flagged cues are listed under `info.caption_fast`, `caption_late` and `caption_short`; `info.caption_fast_share` is the share of fast cues and `caption_fast_count` their number (informational); fast cues also get a plain-language warning in `notices`, never a failure. `info.caption_rows` lists cues wrapped past `captions.lines` + 1 rows (`t0`, row count), with a `caption_rows` notice. |
| `captions_render` | Every emphasis cue's hold frame meets `qa.caption_min_contrast`; when RapidOCR or pytesseract is installed, OCR of the recorded card region must equal the normalized intended text. OCR alone is skipped with an info reason when the extra is absent. |
| `lint` | No hard match from `lint.banned` in the caption text. Soft matches (`lint.soft`) are reported only. |
| `matte_stability` | Only when the matte stage matted pieces: each piece's matte flickers at most `qa.matte_stability` (share of pixels crossing alpha 0.5 per frame, static-camera frames). |
| `matte_empty` | Only when the matte stage matted pieces: the subject covers at least `qa.matte_min_area` of the frame where the face track has a face. |
| `matte_refine_area` | Only when the matte stage refined pieces (`matte.refine`): the refinement lost at most 1 % of the coarse matte's subject inside its box (pixels that were at least 0.5 and fell below it, plus alpha lowered where the coarse matte was above 0.9). |
| `matte_refine_blocks` | Only when pieces were refined: the refinement added no block structure (blockiness, the gradient energy on 2/4/8/16 px tile borders against inside the tiles in the soft band, at most 1.5 over the coarse matte's own). |
| `skin_change_mean` | Only when the skin stage retouched pieces: mean change inside skin at most 1.0/255 per piece (the limit is stated at the default strength and scaled by strength / 0.5 above it). |
| `skin_texture` | Only when skin ran: Laplacian variance of the luma in skin at least 98 % of the source's (pores kept). |
| `skin_shimmer` | Only when skin ran: mean frame-to-frame change of the retouch layer in skin at most 0.25/255 at every strength, measured motion-compensated (the previous frame's layer warped by a landmark affine fit; the fixed-position number is reported as `shimmer_static`, not gated). |
| `skin_outside` | Only when skin ran: the written piece, decoded, is byte-identical to the source decode outside the mask grown by 1 px (whole chroma cells); not compared (null) with a lossy mezzanine codec. |
| `bokeh_halo` | Only when the bokeh stage blurred pieces: the composite's halo score (normalised luminance step across the alpha edge band, `picture.halo`) at most 0.05 above the source's on the same alpha. |
| `bokeh_plate_flicker` | Only when bokeh ran: the blurred background's mean frame difference on static-camera frames no higher than the source background's (+0.05/255). |
| `bokeh_halo_p90` | Only when bokeh ran: the 90th percentile of the per-pixel halo deviation at most 0.10 above the source's. |
| `bokeh_band_range` | Only when bokeh ran: on every frame, at most 1e-4 of the soft band's pixels (0.02 <= alpha < 1) outside the local range of subject and blurred-background luma by more than 0.05 plus one stored luma code of rounding uncertainty, or clipped. |
| `overlay_captions` | Only when overlays are registered and captions are burned: no caption cue box (`captions.json` placement) overlaps an overlay box while both are on screen. |
| `overlay_overlap` | Only with overlays: no two overlay boxes (camera picture-in-picture, graphics) overlap while both are on screen. A full-frame overlay is exempt from the overlay gates. |
| `overlay_safe` | Only with overlays: every overlay's visible part (its registered `content`, else its whole box; a camera card's shadow room may reach the frame edge) keeps `qa.overlay_margin` of the frame clear on each side and, on a vertical master, clear of each vertical platform's `safe_bottom_px` / `safe_right_px` band (stated at 1080x1920). A `cutout` camera stands on the bottom edge by design: its bottom keeps no margin (the platform band still applies). |
| `bokeh_subject` | Only when bokeh ran: no stored sample of an alpha-1 pixel differs from the base in the delivered piece (outside the face-sharpen ellipse when that is on); skipped for a ProRes mezzanine. |

Alternatives:

| Tool | Licence | Note |
|---|---|---|
| ffmpeg-quality-metrics and VMAF | MIT; BSD-2-Clause-Patent | qa calls ffmpeg's libvmaf filter directly when present. Debian's ffmpeg has no libvmaf filter, so a different build is needed. |
| pyloudnorm | MIT | Loudness measurement alternative. |
| MediaPipe face landmarker | Apache-2.0 | `rushes models fetch face-landmarker`; supplies the deterministic `jawOpen` signal. Missing weights skip the gate. |

## Profile keys it reads

`[qa]`, `audio.target_lufs`, `render.width`, `render.height`, `captions.max_chars`, `captions.min_duration`, `captions.max_duration`, `captions.max_cps`, `captions.min_gap_frames`, `captions.max_late`, `lint`, `platforms`.

| Key | Default | Meaning |
|---|---|---|
| `qa.loudness_tolerance` | `1.0` | Allowed distance from the target, in LU. |
| `qa.max_true_peak` | `-1.0` | True-peak limit in dBTP. |
| `qa.max_black` | `0.5` | Longest allowed black run, seconds. |
| `qa.max_freeze` | `0.0` | Longest allowed frozen run, seconds; 0 does not check. |
| `qa.av_sync_ms` | `100.0` | Maximum audio and video duration difference. |
| `qa.max_pause` | `1.2` | Longest pause left between words in the master. |
| `qa.caption_min_contrast` | `4.5` | Minimum measured emphasis-card text/plate contrast. |
| `qa.contact_sheet` | `true` | Write `out/contact.jpg`. |
| `qa.warn_only` | `["pause_floor"]` | Gate names that warn instead of failing. |
| `qa.matte_stability` | `0.010` | matte_stability limit. |
| `qa.matte_min_area` | `0.02` | matte_empty limit. |
| `qa.overlay_margin` | `0.02` | overlay_safe: share of the frame each overlay keeps clear on every side. |
| `qa.min_vmaf` | `90.0` | VMAF level under which `info.vmaf.below_threshold` is set (only with libvmaf; informational). |
| `lint.banned` | `[]` | Regexes that must never appear in public text. |
| `lint.soft` | marketing-words regex | Regexes reported but not failed. |

## Inputs and outputs

- Input: `out/master.mp4`, `work/edl.json`, `work/ingest.json`, `work/layout.json`, `work/scan.json`, `work/captions.json`, `work/words_out.json`, and
  `work/voice_bus.wav` for the informational voice measurements and tone gates.
- `out/qa.json`: `pass`, per-gate results, `failed`, `warned`, `notices`, and details (resolution, durations, loudness figures, informational voice LRA and per-30-second speech p90 spread, black runs, long pauses, caption lint notes, overlay collisions, VMAF or why it was not measured). `audio_offset` is measured after the intro when one is joined (`master.json` `intro_frames`); `info.audio_offset_ms.bumpers` then says the intro and outro audio themselves are not checked, and a master joined by a render that did not record `intro_frames` is not measured and gets a notice (`audio_offset: not checked (...)`).
- `out/qa.json` `engines`: one row per stage that ran and engine or external program it used: `stage`, `engine`, `family`, `backend` (for example `cpu`, `remote:cuda`, `encoder libx264`), `version`, `licence`, `isolation` (`inproc`, `subprocess`, `program`). Port engines (matte, face, depth, graphics) come from what `ctx.engines` recorded; external programs and ASR/cut engines get their licence from the component registry. Disabled stages list nothing.
- `out/qa.json` `plugins`: every out-of-process plugin engine used (opted in through `plugins.allow`) with its licence and terms.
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
