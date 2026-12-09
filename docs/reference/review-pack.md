# The review pack with decision ids (`rushes review-pack`)

`rushes review-pack <take> --profile <name> [--out RUN] [--dest DIR] [--json]` lists every reviewable decision of an
edit, each with an id that stays the same while the decision does. Feedback (a person's notes, an agent, the v0.3
feedback file) refers to decisions by these ids. The command reads only files the run already wrote and never runs a
stage. It needs `work/edl.json`: run at least `rushes run <take> --to cut` (or a draft) first.

It writes two files, by default to `<run>/work/draft/`, where the draft video goes:

| File | What |
|---|---|
| `review.json` | The pack (`rushes.review_pack/1`, schema in `src/rushes/data/schema/artifacts/review_pack.json`) |
| `review.md` | The same as tables, ids first, for reading next to the draft |

`--json` prints the pack in the v1 envelope, plus `path` and `summary` (the two files). Writing the same pack twice
gives identical bytes: there is no timestamp in it.

This is not the `rushes review` pack. That one ([review.md](../review.md)) is written to `out/review/` from a
finished master: filmstrips and waveforms at each cut, the gate table and a contact sheet. When it exists, this pack
links to it under `links.review`.

## Contents

Every entry has `id` and `n`. `n` is the entry's 1-based position (output order; source order for removed
sentences) for display only: never refer to an entry by `n`. Times are seconds. `src*` is take (source) time,
`out*` and `t*` are output time, and `f0`/`f1` are output frames at `out_fps`.

| Key | Entry | Fields |
|---|---|---|
| `cuts` | a kept piece of the EDL | `rush`, `src0`, `src1`, `out0`, `out1`, `f0`, `f1`, `frames`, `sids` (its sentences), `text` |
| `removed` | a sentence the edit cut | `sid`, `src0`, `src1`, `text` |
| `chapters` | a chapter | `t`, `title`, `sid` (the sentence it opens on) |
| `captions` | a caption cue | `t0`, `t1`, `text` (one line per row), `src` (its anchor word), `placement` (`baseline`, `style`, `box`) when placed |
| `graphics` | a graphics card | `kind`, `template`, `params`, `out0`, `out1`, `f0`, `f1`, `src`, `box`, `clip`, `ref` (the stage's own `gfx-NNN-kind` id) |
| `overlays` | an overlay of another stage (the camera card) | `kind`, `owner`, `out0`, `out1`, `src0`, `src1`, `box`, `ref` |

Top level: `id_scheme` (`rushes.decision-id/1`), `out_fps`, `runtime`, `source_duration`, `counts` per key,
`warnings`, `inputs` (the run files it read), `missing` (optional files that were absent and what that leaves out) and
`links` (`draft`: the draft video under `work/draft/` if there is one; `review`: `out/review/review.md`).

Caption cues are re-derived from `work/words_out.json` with the profile's `captions.max_chars` and `captions.lines`,
the same way the captions stage chunks them, so pass the profile the run used. If the cue count differs from
`captions.json`, there is a warning. Overlays of a stage that the profile switches off are left out, as the render
leaves them out. Graphics come from `work/graphics.json` (not from their overlay file), so each card is listed once
with its template and text.

## Decision ids

An id is `<kind>:<h>`, where `<h>` is the first 7 hex digits of SHA-256 over the canonical JSON of the decision's
anchor. Graphics and overlays carry their own kind: `graphic:link-card:3fa9c1e`, `overlay:camera:b4d67da`.

| Decision | Anchor |
|---|---|
| `cut:` | rush, source start and end in milliseconds |
| `removed:` | the sentence's source start and end |
| `chapter:` | the anchor sentence id and the title |
| `caption:` | the source word the cue starts on, and its words (case-folded, punctuation dropped) |
| `graphic:<kind>:` | kind, template, parameters, and the source word the card opens on (or just before) |
| `overlay:<kind>:` | owner, kind, source start and end, and the box (3 decimals) |

The rules that make ids stable:

- **Take time, never output time or position.** Cutting or lengthening one piece shifts the output time of everything
  after it. Every anchor is in take time or content, so only the decisions that actually changed get new ids. A
  changed piece gets a new `cut:` id. Its neighbours keep theirs, and so do the captions and cards in other pieces.
- **Snapped to words.** Captions and cards live in output time, which is rounded: to the millisecond for words and
  to the output frame grid for cards. Their start is mapped back to take time and snapped to the next source word
  start (within 5 ms for a caption, half a frame for a card), so rounding never moves an anchor. Without a
  transcript, the source time is used as it is.
- **Integer milliseconds with an off-centre edge.** Seconds become milliseconds with `floor(t * 1000 + 0.4863)`.
  Frame instants at 29.97 and 59.94 fps can land exactly on a half millisecond, where float noise could round either
  way. The rounding edge is moved away from them.
- **What is not in an id.** A card's duration follows `graphics.hold`, a caption's end follows its words, and a
  caption's placement follows faces and overlays. None of these is part of the id. Changing the text, the template,
  the anchor word or a piece's span is a different decision, so it gets a different id.
- **Collisions.** Two entries of one kind with the same anchor (a true duplicate, or a 28-bit hash clash) keep the
  first id. The later ones get `-2`, `-3` and so on, in output order.

A changed piece can still change entries next to it. A caption whose words are now cut, or that the new cut joins
or splits, is a new cue with a new id. A camera card over the changed piece changes extent, so it changes too.

Tests: `tests/test_review_pack.py` checks the rules with Hypothesis. A re-run gives identical ids. Trimming or
extending one piece changes only that `cut:` id and the entries inside it. Perturbing one caption, card, chapter or
overlay changes only its id, and ids are unique. On the sample take, a re-run without edits and one cut sentence in
`edits.json` are checked as well.

## Example

```json
{
 "schema": "rushes.review_pack/1",
 "id_scheme": "rushes.decision-id/1",
 "out_fps": 30.0,
 "runtime": 41.2,
 "counts": {"cuts": 8, "removed": 4, "chapters": 0, "captions": 31, "graphics": 1, "overlays": 0},
 "cuts": [{"id": "cut:a106f97", "n": 1, "rush": "main", "src0": 0.3, "src1": 8.6, "out0": 0.0, "out1": 8.3,
           "f0": 0, "f1": 249, "frames": 249, "sids": [0, 1], "text": "Welcome to this short sample take. ..."}],
 "captions": [{"id": "caption:169b1b7", "n": 1, "t0": 0.26, "t1": 2.25, "src": 0.56,
               "text": "Welcome to this short sample take."}],
 "graphics": [{"id": "graphic:lower-third:9c0fc93", "n": 1, "kind": "lower-third", "template": "lower-third/clean",
               "params": {"title": "...", "subtitle": "..."}, "out0": 0.0, "out1": 5.0, "f0": 0, "f1": 150,
               "src": 0.56, "box": {"x": 0.04, "y": 0.75, "w": 0.36, "h": 0.19}, "ref": "gfx-000-lower-third",
               "clip": "work/graphics/gfx-000-lower-third.mov"}]
}
```

(Shortened: `removed`, `chapters`, `overlays`, `warnings`, `inputs`, `missing` and `links` are always present.)
