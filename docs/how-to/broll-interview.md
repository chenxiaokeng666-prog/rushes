# Add B-roll to an interview

Goal: an interview (one speaker, full frame) where a short clip, such as a data animation or a screen recording,
covers the picture while the speaker talks about it. The voice goes on underneath, and the speaker shrinks into a
card in a corner over the clip.

## 1. Lay out the take

Put the interview and the B-roll in one folder. The interview carries the voice; the B-roll may be silent (a B-roll
with sound is muted).

```text
my-interview/
  cam.mp4              the interview (the A-roll)
  screen-map.mp4       the B-roll
```

## 2. Name the inserts in your profile

```toml
extends = "talking-head"

[ingest]
main = "cam*"            # the A-roll; B-roll files never count as main

[camoverlay]
enabled = true           # the speaker in a card over the B-roll
style = "rounded"        # or "cutout" with [matte] enabled = true

[broll.inserts.map]
file = "screen-map*"                       # glob in the take folder
phrases = ["the map", "temperature anomal"] # case-insensitive; the last word is a prefix
kind = "data"            # a chart or map to read: up at least min_read_s (8 s), eased in and out
cumulative = true        # it builds up over time: show its end (the latest data)
years = [1880, 2023]     # or let a year the speaker names pick the window
min_s = 4.0
max_s = 16.0
playback = "restart"     # or "continue"
overrun = "hold"         # or "slow" (stretch first), or "loop"
layout = "screen+cam"    # or "screen" for the B-roll alone
```

Each insert is a table under `broll.inserts`, keyed by its name. The section-level keys control spacing:
`broll.max_per_min`, `broll.min_gap_s` and `broll.transition_s` (the crossfade of footage inserts). Use
`kind = "footage"` for a clip that needs no reading time; it keeps the sentence and `min_s`. `examples/profiles/nasa-interview.toml`
is a complete example.

## 3. Run and check the spans

```bash
rushes run ./my-interview --profile my-interview
```

`work/broll.json` lists each span, with its output times and the reason it was placed. It also lists every candidate
that was dropped, and why (too short to read before a chapter, too close to the previous span, over the per-minute
cap). Each span's reason says how long it runs and which part of the clip it shows. A data span runs from the matched
word through the thought, at least 8 s. Moves never zoom under it, and the captions
and link cards stay on top.

## 4. Drop a span you do not want

Make the review pack, then reject the span by its id:

```bash
rushes review-pack ./my-interview --profile my-interview
# feedback.json: {"schema": "rushes.feedback/1", "decisions": [{"id": "broll:3fb758e821", "action": "reject"}]}
rushes feedback apply ./my-interview --profile my-interview
rushes run ./my-interview --profile my-interview
```

The veto lands in `edits.json` (`broll`). Only the broll stage and the stages after it re-run, and every other span
keeps its place and id.
