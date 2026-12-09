# captions

**Layer:** picture

## What it does

Maps the transcript words onto output time, groups them into readable caption chunks, and writes three things: a styled ASS file that `render` burns in, and SRT and VTT tracks for platforms that take separate captions. It also runs a lint pass (line length, lines per cue, reading speed) and reports the results for `qa`.

## v0.1 status

**Full.** Chunking rules, ASS styling, SRT and VTT, the lint report and placement (below) are done.

## Placement

With `captions.place = "auto"` each cue is placed on its own, in output time. Candidates are the default baseline (`captions.position`), then `captions.candidates` in order. The first candidate whose box is clear wins:

1. clear of every face box (the `analyze` face track, mapped to output time) and of every overlay box registered by other stages (`work/overlays/<stage>.json`: camera picture-in-picture, graphics) that is active during the cue;
2. not on busy UI: the share of strong-edge pixels of the base picture behind the box is at most `captions.busy`. The rule is for screen content, so it is skipped while a face is on screen. If every clear candidate is busy, the first clear one is used (faces and overlays matter more than a busy backdrop).

If no candidate is clear, the least-overlapping one is used and a warning is written to `work/captions.json` (`placement.warnings`) and shown by `qa`. When the mean luma behind the chosen box is above `captions.halo_above`, the cue gets the halo style: a wide, soft, dark glow instead of the plain outline (never a box). Captions stay the last burned layer. `captions.place = "off"` keeps every cue at `captions.position`.

The picture probe samples the main rush at 2 frames a second at 320 px wide, only at the cues' middle instants. Without a video main rush it is skipped (faces and overlays still apply).

## Why this tool

- **pysubs2** (MIT) writes ASS. **libass** (ISC) burns it through the ffmpeg `ass` filter, so there is no browser or extra renderer.
- The chunking rules are deterministic and tuned for speech:
  - phrases split at sentence punctuation and at natural pauses longer than 0.28 s;
  - a line never exceeds `max_chars`;
  - a chunk never ends on a function word ("and", "the", "of"); the word moves to the next chunk;
  - tiny or function-word-only chunks join a neighbour;
  - a cue holds for a beat after its last word and never overlaps the next cue.
- A word is captioned only when at least half of it lies inside kept pieces (its times are clipped to the kept part), so captions follow the cut and a mostly-cut word never leaks in. A word that starts a sentence after a cut gets a capital letter.
- The `highlight` style writes one ASS event per word state, which gives a stable per-word highlight for vertical video.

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
| `captions.burn` | `true` | Burn captions into the master (read by `render`). |
| `captions.style` | `"clean"` | `clean`: the phrase appears. `highlight`: the active word is emphasised. |
| `captions.max_chars` | `32` | Maximum characters per caption line. |
| `captions.lines` | `1` | Lines per caption (1 or 2). |
| `captions.size` | `0.045` | Font size as a share of the frame height. |
| `captions.position` | `0.915` | Baseline of the last line as a share of the frame height from the top. |
| `captions.place` | `"auto"` | `auto`: faces, overlays and busy UI steer each cue; `off`: fixed at `position`. |
| `captions.candidates` | `[0.82, 0.7, 0.16]` | Alternative baselines tried after `position`, in order. |
| `captions.busy` | `0.06` | Share of strong-edge pixels behind the caption above which a spot is busy UI. |
| `captions.halo_above` | `150` | Mean background luma (0-255) above which the halo style is used. |
| `captions.outline` | `0.035` | Outline width as a share of the font size. |
| `captions.srt` | `true` | Write `captions.srt`. |
| `captions.vtt` | `true` | Write `captions.vtt`. |
| `captions.max_cps` | `21.0` | Lint: maximum reading speed in characters per second. |
| `brand_values.*` | from the brand file | `font`, `font_dir`, `text_color`, `outline_color`, `accent_color` style the captions. |

For vertical frames, a platform profile's `safe_bottom_px` moves the caption position up so it stays clear of the app's interface.

## Inputs and outputs

- Input: `work/edl.json`, `work/words.json`, `work/analysis.json` (faces), `work/ingest.json`, `work/overlays/*.json`.
- `work/words_out.json`: `{schema, words: [[start, end, text]]}` in output time.
- `work/captions.ass`: styled captions for burn-in.
- `out/captions.srt`, `out/captions.vtt`: caption tracks.
- `work/captions.json`: chunk count, lint notes, count of chunks ending on a function word, longest line, `placement` (mode, lifted and halo counts, warnings, each cue's baseline, style and box).

## GPU and hardware

CPU only.

## How to drive it

```
rushes run <take> --profile talking-head --only captions
rushes run <take> --profile talking-head --set captions.max_chars=28 --set captions.lines=2 --only captions render
rushes run <take> --profile short-vertical --set captions.style=highlight --only captions
rushes run <take> --profile talking-head --set captions.burn=false --only render
```

Fix a misheard word in every caption by adding it to `lint.proper` in the profile and re-running from `transcribe`.

## How to update the tool

Registry ids: `pysubs2-libass`, `pycaps` (watch), `hyperframes` (roadmap).

```
rushes deps check pysubs2-libass
rushes deps bump pysubs2-libass
```
