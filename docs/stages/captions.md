# captions

**Layer:** picture

## What it does

Maps the transcript words onto output time, groups them into readable caption chunks, and writes three things: a styled ASS file that `render` burns in, and SRT and VTT tracks for platforms that take separate captions. It also runs a lint pass (line length, lines per cue, reading speed) and reports the results for `qa`.

`captions.mode` selects `running` (that full-caption path, unchanged), `emphasis` (sparse spoken-word cards), or `off`.

## v0.1 status

**Full.** Chunking rules, ASS styling, SRT and VTT, the lint report and placement (below) are done.

## Emphasis mode

`captions.mode = "emphasis"` scores deterministic candidates from the edited `work/words_out.json`: every numeric
token with a neighbouring word (including `%` and `x` suffixes), number/unit pairs, superlatives, opinion/problem
markers, repeated content terms, the plan's topic keywords, and optional
`work/salience.json` terms with their reasons. It takes at most `captions.emphasis_max_per_min` (2 by default), keeps
starts at least `captions.emphasis_min_gap` (20 s) apart, and leaves out graphics cards and B-roll unless
`captions.emphasis_overlays` is true.

Before selection, ASR variants `24 -7`, `24-7`, `24 7` and `twenty four seven` become the timed quantity `24/7`, and
dangling punctuation is removed. Ordinary quantities such as `20 agents` stay intact; bare number fragments and text
with no real word or quantity are lint-dropped with a reason in `captions.json`.

Each selected card is an exact consecutive spoken echo (normally 2-3 words; canonical `24/7` may stand alone). It
starts on the first word, holds 1.0-2.8 s, and can reveal one word at a time with `captions.emphasis_build`. The look is
an opaque dark lower-third plate with fully opaque, 1080p-readable heavy Inter Bold (bundled under OFL-1.1; a configured
brand font still wins), fading only over 0.1 s at its edges, with exactly one keyword in
`brand_values.accent_color` (warm yellow `#FFD34D` when no brand accent is configured). Placement stays above the
running-caption baseline and out of the busy centre. No model is needed for selection; any future
model ranking or phrase proposal must pass the same exact-substring validator before it can affect a card.

Cards are caption review decisions with their deterministic reason. Rejecting a `caption:` decision writes the normal
caption `hide` edit and vetoes that card on the next run. Their time and box are also registered in
`work/overlays/captions.json` with `layer = "caption"`; this is metadata for review/coordination, not a second clip for
the renderer to composite. Emphasis cards use the normal placement candidates to stay clear of faces, floating
camera overlays and graphics; the chosen baseline drives both the ASS event and registered box.

`captions.mode = "off"` writes the empty burn-in ASS file but removes SRT/VTT tracks, including stale tracks from an
earlier mode, so publishing cannot mistake an empty caption track for an upload.

## Placement

With `captions.place = "auto"` each cue is placed on its own, in output time. Candidates are the default baseline (`captions.position`), then `captions.candidates` in order. The first candidate whose box is clear wins:

1. clear of every face box (the `analyze` face track, mapped to output time) and of every overlay box registered by other stages (`work/overlays/<stage>.json`: camera picture-in-picture, graphics) that is active during the cue;
2. not on busy UI: the share of strong-edge pixels of the base picture behind the box is at most `captions.busy`. The rule is for screen content, so it is skipped while a face is on screen. If every clear candidate is busy, the first clear one is used (faces and overlays matter more than a busy backdrop).

Over a B-roll span (`work/broll.json`) the B-roll is the content, so a cue that touches a span keeps the default baseline and never moves up over the picture, busy or not. If an overlay (the speaker's card) blocks the centred cue, the cue steps sideways clear of it, inside a 5% side margin. If no step clears it, it rewraps narrower onto one more row and steps again. If nothing clears it, it stays centred at the bottom with a warning. `placement.cues` marks such cues `over_broll`, with `cx` (the centre, share of the width) and `wrap` (the narrower line length) when they moved.

If no candidate is clear, the least-overlapping one is used and a warning is written to `work/captions.json` (`placement.warnings`) and shown by `qa`. When the mean luma behind the chosen box is above `captions.halo_above`, the cue gets the halo style: a wide, soft, dark glow instead of the plain outline (never a box). Captions stay the last burned layer. The default style (v0.3) is bold white text with a soft dark outline and a soft drop shadow, so it reads over bright windows without a box; `captions.box` adds a translucent box for busier footage. `captions.place = "off"` keeps every cue at `captions.position`.

The picture probe samples the main rush at 2 frames a second at 320 px wide, only at the cues' middle instants. Without a video main rush it is skipped (faces and overlays still apply).

## Why this tool

- **pysubs2** (MIT) writes ASS. **libass** (ISC) burns it through the ffmpeg `ass` filter, so there is no browser or extra renderer.
- The chunking rules are deterministic and tuned for speech:
  - phrases split at sentence punctuation and at natural pauses longer than `captions.pause_split` (0.5 s); a gap
    across a cut is the editor's, not a pause, and splits a phrase only when it is longer than 1.2 s (a silence left
    in the edit);
  - a line never exceeds `max_chars`;
  - a chunk never ends on a function word ("and", "the", "of"); the word moves to the next chunk;
  - tiny or function-word-only chunks join a neighbour;
  - a cue holds for a beat after its last word and never overlaps the next cue.
- Then the reading rules (Netflix / BBC subtitle practice) time every cue:
  - a cue lasts at least `captions.min_duration` (0.83 s) and at most `captions.max_duration` (7 s); a longer chunk is
    split after punctuation or at its widest pause;
  - consecutive cues are at least `captions.min_gap_frames` (2) output frames apart; a gap under 0.5 s closes to exactly
    that (chained cues). Cue times snap to the output frame grid, and the ASS event edges are written frame-exactly
    (a whole centisecond 2-12 ms before the frame time), so libass shows exactly the planned blank frames at any rate
    up to 60 fps (tested by rendering at 24, 29.97 and 60 fps);
  - reading speed is at most `captions.max_cps` (17 characters per second, spaces counted). A cue extends into the gap
    after it to meet its minimum and its reading speed; when the gap is too short it merges with the neighbour across
    the smaller pause, if the merged text still fits the line limit, the pause is under 1.2 s and no cut lies between
    them (a join between pieces is a hard edge, and a cue whose words straddle a cut never asks for a merge, so
    trimming a cut regroups only the cues at that cut; output word times are kept to the microsecond so a piece shifted
    by a frame decides every threshold the same way);
  - a cue never starts more than `captions.max_late` (0.25 s) after its first word. When a cue's minimum would push
    the next one later than that, it gives way instead: it ends early and is flagged `short` if that takes it under
    the minimum. So lateness never builds up over a run of short phrases or jump cuts;
  - every cue ends by the edit's runtime (cues near the end move earlier, keeping their gaps), so none is lost past
    the last frame;
  - when no rule can fit a cue, the speech itself is faster than the limit: the cue keeps its words and is flagged
    `fast` in `captions.json` (`late` when it starts more than a frame after its first word). qa lists flagged cues,
    warns about fast ones in plain words (`notices`, never a failure) and fails unflagged violations (`caption_timing`).
  - no cue is ever shown for less than 0.25 s, even one flagged `short` (only an edit shorter than that shows its cue
    for the whole edit). A phrase that starts too soon after the previous one to be shown on its own (within
    `min_gap_frames` + 0.25 s inside a piece; across a cut or at the end, only when it would otherwise flash or push
    the next cue too late) joins it, when the joined cue fits `lines` + 1 rows. Otherwise the two stay separate cues
    (the later one up to `captions.max_late` late), or the boundary between them moves to another word; a cue that
    then cannot hold its text at `max_cps` is flagged `fast`. The lateness cap is never broken;
  - no row is longer than `max_chars` unless it is a single word. A forced merge may wrap onto one more row than
    `lines` for that cue only; more rows only when no split can be shown at all (words a frame or two apart, too long
    to share a row).
- The `clean` style fades a cue in only at the start of a block of chained cues and out only at its end, so
  back-to-back cues cut cleanly instead of dipping.
- A word is captioned only when at least half of it lies inside kept pieces (its times are clipped to the kept part), so captions follow the cut and a mostly-cut word never leaks in. A word that starts a sentence after a cut gets a capital letter.
- The `highlight` style writes one ASS event per word state and marks the active word by colour only (`accent_color`),
  at the same weight: a bold active word is wider and would shift the centred line on every word.

Alternatives:

| Tool | Licence | Note |
|---|---|---|
| HyperFrames caption blocks | Apache-2.0 | Roadmap option for animated styles (needs Node). |
| pycaps | MIT | Early-stage; watch list. Install from git, not PyPI (the PyPI name is a different project). |
| Remotion captions | Source-available | Plugin only. |

## Profile keys it reads

`[captions]`, `brand_values`, `render.width`, `render.height`, `platforms`. Also reads `work/analysis.json`, `work/ingest.json`, the main rush and every stage's overlay file.

| Key | Default | Meaning |
|---|---|---|
| `captions.mode` | `"running"` | `running`: full readable captions; `emphasis`: sparse exact-word cards; `off`: no captions. |
| `captions.burn` | `true` | Burn captions into the master (read by `render`). |
| `captions.style` | `"clean"` | `clean`: the phrase appears. `highlight`: the active word is emphasised. |
| `captions.max_chars` | `32` | Maximum characters per caption line. |
| `captions.lines` | `1` | Lines per caption (1 or 2). |
| `captions.size` | `0.05` | Font size as a share of the frame height. |
| `captions.position` | `0.915` | Baseline of the last line as a share of the frame height from the top. |
| `captions.place` | `"auto"` | `auto`: faces, overlays and busy UI steer each cue; `off`: fixed at `position`. |
| `captions.candidates` | `[0.82, 0.7, 0.16]` | Alternative baselines tried after `position`, in order. |
| `captions.busy` | `0.06` | Share of strong-edge pixels behind the caption above which a spot is busy UI. |
| `captions.halo_above` | `150` | Mean background luma (0-255) above which the halo style is used. |
| `captions.outline` | `0.05` | Outline width as a share of the font size (softened by a small blur). |
| `captions.bold` | `true` | Bold captions (the whole line; the highlight style still changes colour only). |
| `captions.shadow` | `0.06` | Soft drop shadow depth as a share of the font size (0 = none). |
| `captions.box` | `0.0` | Opacity of a translucent dark box behind each line (0 = none; the halo is then not used). |
| `captions.srt` | `true` | Write `captions.srt`. |
| `captions.vtt` | `true` | Write `captions.vtt`. |
| `captions.max_cps` | `17.0` | Maximum reading speed in characters per second; enforced by extending and merging cues. |
| `captions.min_duration` | `0.83` | Shortest cue (s). |
| `captions.max_duration` | `7.0` | Longest cue (s). |
| `captions.min_gap_frames` | `2` | Smallest gap between consecutive cues, in output frames. |
| `captions.pause_split` | `0.5` | A pause longer than this (s) ends a caption phrase. |
| `captions.max_late` | `0.25` | Longest a cue may start after its first word (s). |
| `captions.emphasis_build` | `false` | Reveal an emphasis phrase one spoken word at a time. |
| `captions.emphasis_overlays` | `false` | Allow emphasis cards during graphics cards or B-roll. |
| `captions.emphasis_max_per_min` | `2.0` | Maximum emphasis cards per edited minute. |
| `captions.emphasis_min_gap` | `20.0` | Minimum seconds between emphasis-card starts. |
| `brand_values.*` | from the brand file | `font`, `font_dir`, `text_color`, `outline_color`, `accent_color` style the captions. |

For vertical frames, a platform profile's `safe_bottom_px` moves the caption position up so it stays clear of the app's interface.

## Inputs and outputs

- Input: `work/edl.json`, `work/words.json`, `work/analysis.json` (faces), `work/ingest.json`, `work/overlays/*.json`; emphasis mode also reads `work/plan.json` and optional `work/salience.json`.
- `work/words_out.json`: `{schema, words: [[start, end, text]]}` in output time.
- `work/captions.ass`: styled captions for burn-in.
- `out/captions.srt`, `out/captions.vtt`: caption tracks when the selected mode produces cues and the corresponding output is enabled; absent in `off` mode.
- `work/captions.json`: chunk count, lint notes, count of chunks ending on a function word, longest line, `cues` (output `t0`/`t1`, `text`, the first word's output start `word_t0`, source words `w0`/`w1`, `flags`; emphasis cues also carry exact `words` and `accent_i` for Shorts), `reading` (the rules used), `fast`, `late` and `short` counts, `placement` (mode, lifted and halo counts, warnings, each cue's baseline, style and box).
- `work/overlays/captions.json`: emphasis-card timing and boxes (`layer = "caption"`); absent in running/off mode.

## GPU and hardware

CPU only.

## How to drive it

```
rushes run <take> --profile talking-head --only captions
rushes run <take> --profile talking-head --set captions.max_chars=28 --set captions.lines=2 --only captions render
rushes run <take> --profile short-vertical --set captions.style=highlight --only captions
rushes run <take> --profile talking-head --set captions.mode=emphasis --set captions.emphasis_build=true --only captions render
rushes run <take> --profile talking-head --set captions.burn=false --only render
```

Fix a misheard word in every caption by adding it to `lint.proper` in the profile and re-running from `transcribe`.

## How to update the tool

Registry ids: `pysubs2-libass`, `pycaps` (watch), `hyperframes` (roadmap).

```
rushes deps check pysubs2-libass
rushes deps bump pysubs2-libass
```
