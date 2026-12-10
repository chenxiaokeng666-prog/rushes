# moves

**Layer:** picture (after bokeh, before camoverlay)

## What it does

Plans the camera moves a talking-head editor makes by hand, on the base picture only. Camoverlay, graphics and
captions are composited after it and never move.

- **Punch-in (hides jump cuts):** every boundary between two kept pieces is a jump cut. Inside a chapter, the framing
  alternates between wide (1.00x) and tight at every jump cut, starting wide; a chapter start resets to wide. The tight
  scale is the style's larger one when the piece opens on an emphasis word (a number, a superlative, a short list of
  intensifiers) or is a sentence start right after a cut retake, filler or false start; otherwise the smaller one.
  Two punch-ins in a row never share a scale. A cut is exempt (and recorded with its reason) at a chapter start, when
  either side has no face, or when there is no headroom for two distinct punch-in scales.
- **Slow push-in:** on a wide piece long enough for it, an eased (`ease-in-out`) push toward the face, ending on the
  piece's last frame, so it resets at the cut. Its end scale stays 0.04 below the next tight scale, so the cut after
  it still changes framing.
- **Ken Burns:** on screen pieces (the main rush has a face track but no face there), a slow centred push, capped where
  on-screen text would go soft: lossless only when the scan stage's OCR lines are under 18 output pixels tall,
  otherwise a conservative 1.04x for screens without OCR.
- **Framing:** the crop is centred on the piece's median face box from the analyze track with the eye line on the
  upper third, and clamped inside the picture, so a move is never off-frame. Without a face engine no move is placed
  and the reason is recorded.
- **Restraint:** push-ins and Ken Burns are accepted best first while every 60 s window holds at most
  `moves.max_per_min` of them. Punch-ins cover the cut, so the cut's own `cut.max_cuts_per_min` bounds them.

| `moves.style` | push-in | push length | punch-in scales | Ken Burns | max_per_min | max_upscale |
|---|---|---|---|---|---|---|
| `subtle` (default) | 1.03-1.05x | 6-12 s | 1.08x / 1.10x | 1.04x | 3 | 1.10 |
| `energetic` (short-vertical) | 1.05-1.08x | 4-8 s | 1.11x / 1.15x | 1.06x | 8 | 1.15 |
| `off` (gameplay) | - | - | - | - | - | - |

## Resolution headroom

Headroom is source pixels per output pixel through the picture fit: a 4K source on a 1080p master has 2x, so its
moves stay lossless. The effective upscale of a move is its scale divided by the headroom. `moves.max_upscale` is the
largest effective upscale a move may add past the source resolution (0 = the style's preset). With
`moves.over_headroom = "cap"` (default) the scale is capped at headroom x max_upscale; with `"warn"` the planned scale
is kept. qa reports any effective upscale above 1.0 with its value and fails above `max_upscale`.

## How render applies it

`rushes.render.camera`, shared with the zoom stage: per output frame, a crop rectangle (scale and centre, eased) as
one ffmpeg `perspective` filter with per-frame expressions (`eval=frame`, cubic), so the crop is sub-pixel accurate and
is resampled once. It runs at source resolution before the picture fit, whose lanczos scale is the only other resample
(none when the source is already the master size). `zoompan` and whole-pixel `crop` steps judder and are never used.
Window path: per base run after the picture plan; fast path: per piece run before the plan. With no move in a run the
filter graph is exactly what it was without the stage.

## Writes

- `work/moves.json` (`rushes.moves/1`): the style and its resolved limits, the headroom, every move (`id`, `kind`,
  `out0`/`out1`, `f0`/`f1`, `scale0`/`scale1`, `centre` start and end, `ease`, `reason`, `upscale`, its Take-time
  anchor) and every jump cut with its exemption. Moves may carry an explicit `path` of keyframes instead of an ease.

Each move is an R2 decision `move:<hash>` (kind, rush, Take time of its first frame) and is listed in the review pack.
The stage emits one `considering` (candidates, criteria, scores) and one `decided` (choice, reason, rejected options,
confidence, decision id) event per decision, including the moves it left out and why.

## Gates (qa)

- `moves_smooth`: per move the sampled scale and centre are monotonic, and the largest frame-to-frame second
  difference is at most half the largest first difference (a stepped, zoompan-like path fails).
- `moves_softness`: effective upscale at most `max_upscale`.
- `moves_jump_cuts`: every jump cut that is not exempt changes the scale by at least 0.04.

## How to drive it

```
rushes run <take> --profile talking-head
rushes run <take> --set moves.style=energetic --only moves render
rushes run <take> --set moves.style=off
rushes run <take> --set moves.over_headroom=warn --set moves.max_upscale=1.15
```
