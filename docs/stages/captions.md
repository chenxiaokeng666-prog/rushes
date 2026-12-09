# captions

**Layer:** picture

## What it does

Maps the transcript words onto output time, groups them into readable caption chunks, and writes three things: a styled ASS file that `render` burns in, and SRT and VTT tracks for platforms that take separate captions. It also runs a lint pass (line length, lines per cue, reading speed) and reports the results for `qa`.

## v0.1 status

**Full.** Chunking rules, ASS styling, SRT and VTT, and the lint report are done. Face-aware placement (moving captions away from a face or an important part of the frame) is on the roadmap.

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

`[captions]`, `brand_values`, `render.width`, `render.height`, `platforms`.

| Key | Default | Meaning |
|---|---|---|
| `captions.burn` | `true` | Burn captions into the master (read by `render`). |
| `captions.style` | `"clean"` | `clean`: the phrase appears. `highlight`: the active word is emphasised. |
| `captions.max_chars` | `32` | Maximum characters per caption line. |
| `captions.lines` | `1` | Lines per caption (1 or 2). |
| `captions.size` | `0.045` | Font size as a share of the frame height. |
| `captions.position` | `0.915` | Baseline of the last line as a share of the frame height from the top. |
| `captions.outline` | `0.035` | Outline width as a share of the font size. |
| `captions.srt` | `true` | Write `captions.srt`. |
| `captions.vtt` | `true` | Write `captions.vtt`. |
| `captions.max_cps` | `21.0` | Lint: maximum reading speed in characters per second. |
| `brand_values.*` | from the brand file | `font`, `font_dir`, `text_color`, `outline_color`, `accent_color` style the captions. |

For vertical frames, a platform profile's `safe_bottom_px` moves the caption position up so it stays clear of the app's interface.

## Inputs and outputs

- Input: `work/edl.json`, `work/words.json`.
- `work/words_out.json`: `{schema, words: [[start, end, text]]}` in output time.
- `work/captions.ass`: styled captions for burn-in.
- `out/captions.srt`, `out/captions.vtt`: caption tracks.
- `work/captions.json`: chunk count, lint notes, count of chunks ending on a function word, longest line.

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
