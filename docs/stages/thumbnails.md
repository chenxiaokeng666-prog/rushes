# thumbnails

**Layer:** derived

## What it does

Makes thumbnail candidates from real frames of the video. Each candidate uses a different template, gets a scorecard
that checks it at feed size, and the candidates are ranked: `out/thumbnail_1.jpg` is the best one. No face is ever
generated, restored, relit or upscaled (ADR 0010).

1. **Pick frames** (`rushes.thumbs.pick`). Frames come from the kept pieces only. With a face track from `analyze`,
   each face sample gets an eye-contact score measured against the take's **median** head pose. That handles a camera
   beside the screen, where "looking at the viewer" is the pose the speaker holds most, not yaw 0. The best samples by
   eye contact and face size are then ranked by sharpness and exposure, at least 2 s apart. A take with no face gets
   sharp, well-exposed frames instead.
2. **Skip redacted moments.** A frame whose time falls inside a window of `work/redact.json` (on-screen secrets the
   scan stage found) is never a candidate. If every frame is excluded, the candidates are text layouts on a plain
   surface, with the reason recorded.
3. **Cut out the subject** (`rushes.thumbs.cutout`). This runs the `matte` port on one still, using any matte engine
   (BiRefNet or MediaPipe on CPU is fine for one frame). The edge is pulled in slightly. Light fringes are cleaned only
   where the matte is translucent (hair against a bright wall); skin and opaque edges stay exactly as filmed. There is
   no grade, relight or retouch.
4. **Compose** (`rushes.thumbs.layout`). Rushes computes the geometry: where the frame, the scrim, the callout card,
   every word and the subject go. The template supplies the look. The frame is scaled to cover the canvas and zoomed
   toward the template's face size, but never past 1:1 source pixels. Text never covers a face. If the template's
   text box would, the headline moves to the largest band clear of the face, and its scrim moves with it.
   `text-behind` tucks the headline behind the top of the head (the subject layered over the text). It follows two
   occlusion rules: no letter more than 30 % hidden, and the first letter of a word never touched. When those rules
   cannot hold, it lays out flat. `screen-callout` magnifies the most detailed region of the frame that is clear of
   the speaker. The only path that enlarges a picture is `cutout.upscale` (Lanczos, no model), and it refuses any
   region with a face, or any region when no face detector can run. The card is dropped when nothing is detailed
   enough to call out.
5. **Render** through the `thumbnails` port (`thumbnails.engine`). Each engine draws the candidate and a mask pass
   (each letter in a code colour), which locates every glyph.
6. **Score** (`rushes.thumbs.score`, see below), rank (passing first, then score) and write the files.

A frame without a face, a missing face or matte engine, or a failed cut-out all give a **text layout** (`layout:
"text"`, `face_reason` says why), never a failure.

## Templates

Built in, under `rushes/data/templates/thumbnail/`:

| Template | Look |
|---|---|
| `thumbnail/split` | The speaker on one side, the headline on a dark scrim on the other. |
| `thumbnail/text-behind` | A large headline across the top with the speaker's head in front of it. |
| `thumbnail/screen-callout` | Headline on top, a magnified card of the busiest region (never a face), the speaker beside it. |

A template is `index.html` plus `params.json`. Its `kind` is `thumbnail`, and its `layout` block gives the face
target, text box, scrim, optional callout and depth. The template loads `fonts.css` (bundled OFL Inter, or the
brand's font), `vars.js` (the scene) and `rushes-thumb.js` (the still runtime that places the elements). The template
lint checks it like a graphics template: no `http(s)` or protocol-relative assets, local references only, fonts
loaded, text and accent contrast against the scrim at least 4.5. Stills have no motion, hold or exit wrapper, so the
motion rules do not apply. The candidate is 1280x720 (`thumbnails.width`/`height`).

## Engines

| Engine | Licence | Note |
|---|---|---|
| `thumbnails/hyperframes-still` | Apache-2.0 | The template HTML rendered by the pinned, telemetry-free HyperFrames (`rushes tools install hyperframes`) as a two-frame PNG sequence: frame 1 the candidate, frame 2 the mask pass. About 3 s a candidate. |
| `thumbnails/pillow` | HPND | The same scene drawn with Pillow (no browser). Always available; the fallback. |
| `thumbnails/playwright` | Apache-2.0 | Not implemented: HyperFrames' pinned headless Chrome already renders the same HTML offline with page network blocked. Selecting it reports `unavailable`. |

`auto` takes HyperFrames when it is installed, else Pillow. No generative, restoration, relighting or upscaling model
is registered, and a test checks this.

## Scorecard

Every candidate is scored at full size and at 320 px wide (the feed tile, saved as `work/thumbs/thumbnail_N_320.jpg`).

| Field | Meaning | Pass |
|---|---|---|
| `ocr_320` | Share of the headline's words that RapidOCR (the `ocr` extra; models ship in the wheel, no download) reads from the 320 px tile, enlarged 4x so OCR sees the detail a viewer sees. Without RapidOCR it falls back to glyph height at feed size (`ocr_engine` says which). | 1 |
| `contrast_min` | The worst WCAG contrast of a word's colour against the pixels **behind its glyphs**: the word box minus the glyphs and their anti-aliasing band, at the 80th percentile nearest the text. A light patch behind white letters fails even on a dark frame. | >= `thumbnails.min_contrast` |
| `words` | Words of the headline. | <= `thumbnails.max_words` |
| `face_h` | Face height / thumbnail height; `null` for a text layout. | inside `thumbnails.face_range` |
| `corner_clear` | No word reaches into the bottom-right corner (x >= 78 %, y >= 80 %), where platforms print the duration. | true |
| `greyscale_ok` | Every word keeps contrast >= 3 in the greyscale picture. | true |
| `clutter` | Share of strong-gradient pixels at 320 px. | <= 0.18 |
| `occlusion` | Most hidden letter, and most hidden first letter (text-behind). | <= 0.30, 0 |

`pass` is true when every check passes, and `fails` lists any that do not. `score` ranks the candidates:
2 x `ocr_320` + contrast/12 + face term - 4 x clutter + 1 for a pass.

## Profile keys it reads

`[thumbnails]`, `brand_values`, and the `matte` engine keys (`matte.engine`, `plugins.allow`, `hardware.accel`,
`hardware.remote*`) for the cut-out.

| Key | Default | Meaning |
|---|---|---|
| `thumbnails.count` | `3` | Number of candidates. 0 writes an empty list. |
| `thumbnails.width`, `height` | `1280`, `720` | Candidate size. |
| `thumbnails.text` | `"auto"` | A fixed string, `auto` (the model's thumbnail text from `package`, or a short title), or `""`. `edits.json` `thumbnail.text` wins. |
| `thumbnails.max_words` | `4` | Maximum words (extra words are dropped; the scorecard checks it). |
| `thumbnails.engine` | `"auto"` | `thumbnails/hyperframes-still`, `thumbnails/pillow`, or `auto`. |
| `thumbnails.templates` | the three built-ins | One template per candidate in turn. |
| `thumbnails.face_range` | `[0.20, 0.55]` | Face height share that passes. |
| `thumbnails.min_contrast` | `4.5` | Minimum contrast behind the glyphs. |
| `brand_values.font`, `font_dir`, `accent_color` | from the brand file | Font (both engines use the same file) and the accent of the last word. |

`edits.json` `thumbnail.frame` (take seconds) puts that frame first, unless it is redacted.

## Inputs and outputs

- Inputs: `work/edl.json`, `work/ingest.json`, `work/analysis.json`, `work/thumb_text.json`, `work/redact.json` (all
  optional except the first two), `out/meta.json`, `edits.json`, and the templates, runtime and fonts.
- `out/thumbnail_1.jpg`, `out/thumbnail_2.jpg`, ...: the candidates, best first.
- `out/thumbnails.json` (`rushes.thumbnails/2`): one card per candidate, best first. Each card holds the scorecard,
  plus `template`, `layout` (`subject` or `text`), `depth`, `engine`, `source_t` (rush time, `null` without a frame),
  `cutout` (engine, coverage, boxes), `face_reason`, `callout`, `word_boxes` and `feed`.
- `work/thumbs/`: each candidate's canvas files, frames, cut-outs and feed tiles.

`package` points `meta.json` at `out/thumbnail_1.jpg`, and `rushes publish` uploads it. Choosing and A/B testing on
the platform stay with you: look at the candidates and copy your pick over `thumbnail_1.jpg` if you prefer another.

## GPU and hardware

CPU. One matte inference and one face detection per picked frame (about 1-3 s on CPU with MediaPipe), one render per
candidate (about 3 s with HyperFrames, well under 1 s with Pillow), and OCR on 320 px tiles.

## How to drive it

```
rushes run <take> --profile talking-head --only thumbnails
rushes run <take> --profile talking-head --set thumbnails.count=6 --only thumbnails
rushes run <take> --profile talking-head --set thumbnails.text='Home server tour' --only thumbnails
rushes run <take> --profile talking-head --set thumbnails.engine=thumbnails/pillow --only thumbnails
rushes tools install hyperframes   # once, for the HTML engine
```

## Not yet

- The blendshapes of the design (smile, blink) are not in the analysis track; face size and sharpness stand in.
- Scoring at 168x94 and saliency (OpenCV spectral residual) are not implemented; 320x180 is the scored feed size.
- No contact sheet; the feed tiles in `work/thumbs/` serve instead.
