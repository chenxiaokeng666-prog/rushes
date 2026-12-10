# thumbnails

**Layer:** derived

## What it does

Makes thumbnail candidates from real frames of the video. Each candidate uses a different template, gets a scorecard
that checks it at feed size, and the candidates are ranked: `out/thumbnail_1.jpg` is the best one. For a screen-main
take with a camera rush, the presenter comes from the camera and the screen remains as dimmed context. No face is
ever generated, restored, relit or upscaled (ADR 0010).

1. **Pick frames** (`rushes.thumbs.pick`). Presenter frames come from the kept pieces only. With
   `thumbnails.presenter_source = "auto"`, a camera rush with an analyzed face is preferred when the main rush is a
   screen recording; `main` and `cam` select a role explicitly, with a safe fallback to main. With a face track from `analyze`,
   each face sample gets an eye-contact score measured against the take's **median** head pose. That handles a camera
   beside the screen, where "looking at the viewer" is the pose the speaker holds most, not yaw 0. The best sample of
   each stretch of the take is then decoded and checked for **eyes open and mouth at rest**, again relative to this
   take: MediaPipe Face Landmarker gives the eye aspect ratio (the smaller of the two eyes) and the inner-lip gap over
   the mouth width. Their medians and spreads come from a sparse sample of the take. A frame under 0.75 x the median
   eye opening (a blink or a squint) is rejected, the others are weighted by it; a mouth wider than median + 2 spreads
   (mid-word) is penalised, and below that a more closed mouth scores higher (a talker's usual mouth is mid-word);
   a smile adds a little. Each candidate first moves to the best of the frames 0.2 and 0.4 s either side. Pauses between words and the moment after a sentence end (from
   `work/words.json`) are preferred, since the mouth is at rest there. Picks are ranked with sharpness and exposure,
   at least 2 s apart, and each is refined to the best of the two source frames on either side by eye opening.
   Without MediaPipe a YuNet measure of eye openness stands in (the mouth is then not measured); with neither, only
   pose, pauses and sharpness count. A take with no face gets sharp, well-exposed frames, preferring pauses. When the
   presenter comes from the camera, a sharp, active main-rush frame supplies the screen context independently.
2. **Skip redacted moments.** A frame whose time falls inside a window of `work/redact.json` (on-screen secrets the
   scan stage found) is never a candidate. The windows are mapped from output time back through the cut, and they
   apply to every rush at that moment (deliberately over-excluding). If every frame is excluded, the candidates are text layouts on a plain
   surface, with the reason recorded.
3. **Cut out the subject** (`rushes.thumbs.cutout`). This runs the `matte` port on one still, using any matte engine
   (BiRefNet or MediaPipe on CPU is fine for one frame). With `matte.enabled = false` the cut-out stays on this
   machine (a remote worker is never asked); with matte on, `hardware.remote*` apply as for the matte stage. The edge
   is pulled in slightly. Light fringes are cleaned only
   where the matte is translucent (hair against a bright wall); skin and opaque edges stay exactly as filmed. There is
   no grade, relight or retouch.
4. **Compose** (`rushes.thumbs.layout`). Rushes computes the geometry: where the frame, the scrim, the callout card,
   every word and the subject go. The template supplies the look. The frame is scaled to cover the canvas and zoomed
   toward the template's face size. A camera presenter is mapped onto the canvas as the large subject while the
   dimmed screen frame stays behind it; split, text-behind and screen-callout use the same subject geometry and cut-out
   rules. **Enlargement:** the whole frame may be resampled (plain Lanczos, no model and no
   detail synthesis) up to 1.5x. ADR 0010 forbids generative or AI upscaling, not resampling. When covering the
   canvas would need more than 1.5x and the frame has a face, the candidate becomes a text layout on a plain surface
   with the reason recorded. Text never covers a face. If the template's text box would, the headline moves to the
   largest band clear of the face, and its scrim moves with it.
   `text-behind` tucks the headline behind the speaker (the subject layered over the text): its last line behind
   the crown of the head, or, when the crown has no room (a head near the top of the frame), in a band beside the
   face with its last letters behind the shoulder line. For each place in turn it searches the font size (from the fitted size down to half of it, or 8 % of the height), one or more
   lines, extra zoom toward the face (within 1.5x and the top of `face_range`, giving the head more room), and the
   height. A placement counts only when every letter is at most 30 % hidden, at least one letter is 5 % hidden or
   more (otherwise it is not behind anything), the first letter of every word is untouched, and no glyph lies on the
   face box: crown and shoulders only. The scrim and stroke stay, so the scorecard's OCR and contrast still apply.
   Of the picked frames, text-behind takes the one with the most headroom (the face lowest in the frame). When no
   placement holds, it lays out flat, and `depth_reason` says why.
   `screen-callout` magnifies the most detailed region of the frame that is clear of the speaker. Its crop is
   enlarged through `cutout.upscale` (Lanczos, no model), which refuses any region with a face, or any region when no face detector can run. The card is dropped when nothing is detailed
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

`auto` takes HyperFrames when it is installed, else Pillow. Playwright is not registered as an engine: HyperFrames'
pinned headless Chrome already renders the same HTML offline with page network blocked, so a second browser stack
would add nothing for stills. No generative, restoration, relighting or upscaling model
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
| `thumbnails.text` | `"auto"` | A fixed string, `auto` (the first text from `package`: the model's, else the title when short, else a short transcript phrase; never the neutral `Untitled video`), or `""`. `edits.json` `thumbnail.text` wins. `work/copy.json` `thumb_source` says which tier produced it. |
| `thumbnails.max_words` | `4` | Maximum words (extra words are dropped; the scorecard checks it). |
| `thumbnails.engine` | `"auto"` | `thumbnails/hyperframes-still`, `thumbnails/pillow`, or `auto`. |
| `thumbnails.templates` | the three built-ins | One template per candidate in turn. |
| `thumbnails.presenter_source` | `"auto"` | Presenter frame role: `auto` uses a face-bearing camera rush when main has no face; `main` or `cam` selects explicitly. |
| `thumbnails.face_range` | `[0.20, 0.55]` | Face height share that passes. |
| `thumbnails.min_contrast` | `4.5` | Minimum contrast behind the glyphs. |
| `brand_values.font`, `font_dir`, `accent_color` | from the brand file | Font (both engines use the same file) and the accent of the last word. |

`edits.json` `thumbnail.frame` (take seconds) puts that frame first, unless it is redacted.

## Inputs and outputs

- Inputs: `work/edl.json`, `work/ingest.json`, `work/analysis.json`, `work/thumb_text.json`, `work/redact.json`, `work/words.json` (all
  optional except the first two), `out/meta.json`, `edits.json`, the templates, runtime and bundled fonts, the brand
  font files (`brand_values.font_dir`), and `work/thumbs_matte.fp`: the fingerprint of the matte engine the cut-out
  uses (id, version, weights, backend class) and the concrete model behind `model = "auto"`, so a new matte engine or
  model re-runs the stage. With no face in the take no cut-out can run, and no matte engine is selected for the key.
- `out/thumbnail_1.jpg`, `out/thumbnail_2.jpg`, ...: the candidates, best first.
- `out/thumbnails.json` (`rushes.thumbnails/2`): one card per candidate, best first. Each card holds the scorecard,
  plus `template`, `layout` (`subject` or `text`), `depth` and `depth_reason`, `engine`, `source_t` (presenter-rush time, `null` without a frame),
  `context_t` (main-rush screen time), `subject_role` (`main` or `cam` for a subject layout),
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
rushes run <take> --profile talking-head --set thumbnails.presenter_source=cam --only thumbnails
rushes run <take> --profile talking-head --set thumbnails.engine=thumbnails/pillow --only thumbnails
rushes tools install hyperframes   # once, for the HTML engine
```

## Not yet

- Scoring at 168x94 and saliency (OpenCV spectral residual) are not implemented; 320x180 is the scored feed size.
- No contact sheet; the feed tiles in `work/thumbs/` serve instead.
