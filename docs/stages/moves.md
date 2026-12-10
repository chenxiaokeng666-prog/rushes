# moves

**Layer:** picture (after bokeh, before camoverlay)

## What it does

Plans the camera moves a talking-head editor makes by hand, on the base picture only. Camoverlay, graphics and
captions are composited after it and never move.

**A move is intentional: driven by the content, and few. A first render had 70 moves in 8:47 and they read as noise.** Every move is
placed on something the speaker says, and its reason says what, in his words:

- **What is said** is `work/salience.json` (`rushes.salience/1`, written by plan): a score 0-1 and a reason
  (`key_point`, `emphasis`, `number`, `punchline`, `turn`) per kept sentence. A sentence needs `moves.min_salience`
  (subtle 0.5) to get a move; everything under it is left alone.
- **How it is said** (`rushes.picture.prosody`, cheap and CPU only: the cut stage's RMS envelope plus a short
  autocorrelation pitch estimate on `voice.wav`, a stage input, resampled to 16 kHz in blocks and processed in chunks; the
  autocorrelation is corrected for the analysis window's own decay and the shortest peak within 1 % of the best wins, so a loud second harmonic is not read as an octave error): a pause of 0.4 s or more before the sentence, a loudness peak and
  a pitch peak (each at least 0.75 standard deviations above the take's usual sentence). The strongest cue adds up to
  0.15 to the salience, and only when the salience is already 0.2 or more: delivery can tip a borderline point over the
  line, never make a flat sentence a point. The cues that did are named in the reason.

| Move | When | Reason shown in the review pack (examples) |
|---|---|---|
| **Punch-in** (cut-in) | a salient sentence starts within 2.5 s of a jump cut (a piece start): the framing tightens for that piece and the cut back to wide is covered by the same change | `punch-in on a key point: 'The key thing to take away...' (after a 0.9 s pause, pitch peak)` |
| **Push-in** | a face piece of at least 6 s with a salient sentence in it: an eased push toward the face that starts at least 1 s before the sentence and ends on the piece's last frame, so it resets at the cut | `push-in before the number '1.5 degrees'; 4% over 7.2 s toward the face` |
| **Ken Burns** | a screen piece (a face track with no face) of at least 6 s with a salient sentence in it: the push starts 1 s before the sentence (or before its part in this piece) and ends on the piece's last frame | `ken-burns on the screen during a turn in the argument: 'But it turns out that...'` |

Every move records its moment (`moment`: sentence id, score, salience reason, cues, text, delivery cues) in
`work/moves.json`.

### Screen reframing (hands-off default)

`screen.reframe = "auto"` is independent of decorative camera moves and remains active with `moves.style = "off"`.
On screen-layout pieces the stage samples the main screen rush once and writes the evidence to `work/screen.json`:
the median content rectangle across the samples, OCR availability and line heights, and the exact held/eased segments.
The main source file is a stage input, so a changed screen recording invalidates this analysis.

- With `screen.crop_chrome = true`, the shared thumbnail/screen detector removes stable browser tab, address and
  bookmark bars, window title bars, and bottom or side OS taskbars. Optional OCR recognises browser words and clocks;
  full-width/height separators plus band texture are the offline fallback. The crop fits the output aspect inside the
  detected content rectangle.
- The target combines cursor-like high-contrast detail, changed pixels between samples, OCR words matching transcript
  words within three seconds, and general UI/text density. A camera-overlay box is penalised, so meaningful UI is not
  placed under the presenter card.
- Body text is targeted at 1.2% or more of output height. A 4K screen with no OCR evidence starts at 1.6x; the absolute
  zoom is capped by `screen.max_zoom` (2.5x by default) and scaled down for sources below 4K. Framing holds for about
  four seconds, with a short eased pan to a stronger target; it never continuously wanders.

These absolute `screen-reframe` holds and pans replace the older decorative Ken Burns/cut-cover transform on the same
screen piece. They live in `work/moves.json`, so render still has one authoritative transform path and applies one
source-resolution perspective crop before the picture fit.

- **Punch-in scales and framing.** The scale is the style's larger one for a moment of 0.75 or more (or right after a
  cut retake, filler or false start), otherwise the smaller; two punch-ins in a row never share a scale. Two punch-ins
  are never neighbours (the cut after a punch-in is already covered by the return to wide). A chapter start resets to
  wide and is never punched. A push-in's end scale stays 0.04 below the next punch-in, so that cut still changes
  framing.
- **Jump cuts are covered by the quiet category, not by more moves.** Moves are rare on purpose, so the jump cuts
  between them are handled by **cut covers** (below). `moves_jump_cuts` only checks cuts with no exemption and no
  dissolve, so the gate stays honest: it still fails when a planned cover does not change the framing, and when a cut recorded as `no visible jump` carries a measured face jump (`cuts[].jump_px`) of 6 px or more. On a screen-main take, coverage does not require a face in the screen recording. Without `salience.json` no decorative move is placed but the covers still are.
- **Ken Burns text cap.** Capped where on-screen text would go soft. With OCR line heights (scan) under 18 output
  pixels the move stays lossless; without that evidence it is lossless only, up to the headroom: a 4K or 1440p screen
  on a 1080p master still moves, an equal-size screen gets no Ken Burns.
- **Framing:** the crop is centred on the piece's median face box from the analyze track with the eye line on the
  upper third, and clamped inside the picture, so a move is never off-frame. Through a move the crop centre follows the
  share of the crop-width change, so every frame's rectangle mixes the start and end ones: a face at the picture's
  edge is never cropped mid-push. Without a face engine no move is placed and the reason is recorded; without
  `work/salience.json` none is placed either (nothing says where a point is).

### Cut covers (the quiet category)

A jump cut is hidden the standard editing way, separately from the moves: never animated, no SFX, not counted in
`max_per_min` or `min_gap_s`. For each jump cut that no move already reframes, the planner compares the face box over
the second before the cut with the second after it (analyze track; eye line, horizontal centre and width, in pixels
at 1080p) and chooses:

| Face jump | Cover | Decision id and reason (examples) |
|---|---|---|
| under 6 px | none: the cut is invisible and stays as it is, with the reason in `cuts` | `no visible jump (the face moves 3 px at 1080p)` |
| 6-30 px | a **2-frame dissolve** (a morph cut): the last frame before and the first after the cut are mixed 2/3 + 1/3 and 1/3 + 2/3; no frame is added or lost, audio sync is untouched | `cover:...` `2-frame dissolve: the face jumps 11 px at the cut (1080p)` |
| 30 px and up | a **static reframe**: the piece after the cut is held at a fixed scale (subtle 1.07x, energetic 1.10x, within the headroom cap), centred on the face, then the next cut returns to wide, so framings alternate; no animation | `cover:...` `static reframe 1.07x: the face jumps 58 px at the cut (1080p)` |

A cut where a retake, filler or false start was cut is always covered (a dissolve at least, even when the face did not move), whatever `max_per_min` and `min_gap_s` say. A static reframe needs room: a piece that already has a move, a neighbour whose framing would then match, or a scale
cap under 1.04x fall back to a dissolve. Chapter starts and cuts hidden under the opaque part of a B-roll span get no
cover (a cover under a span's opaque part is dropped; a hidden cut is exempt as before). Covers are
decisions with ids `cover:<hash>`, listed in the review pack's moves section next to the moves; rejecting one writes
the usual `moves` veto (`kind` `cut-cover` or `dissolve`) and removes exactly that cover. Static covers sit in
`moves.json` `moves` (kind `cut-cover`, `ease` `hold`, so captions, graphics and the camera overlay keep clear of the
framed face like any move); dissolves are listed in `dissolves` and a `cuts` entry carries `cover: "dissolve"`.
Render applies the dissolves to the base picture in both the fast path and the window path. A covered cut that falls
on a window edge (an overlay edge, or the split at eight runs) is still drawn: each window reads the one neighbouring
frame, mixes it in and drops it, so the windows together equal one window. With no headroom for a punch-in the visible
jump cuts still get a dissolve (it needs no scale); qa fails a `cover: "dissolve"` cut with no record in `dissolves`
and a `no visible jump` cut with no measured `jump_px`. B-roll hides a cut only in a span's opaque frames
(`rushes.broll.opaque_frames`); a `screen+cam` span, whose presenter card shows the A-roll without the moves, hides no cut while `camoverlay.enabled` is on (that setting is part of the moves key). A covered cut inside such a card is tagged `cuts[].card`; camoverlay then mixes the 2-frame dissolve into the card's own pieces (the styled RGBA frames: picture, cut-out silhouette and shadow alike) (same frame count, `camoverlay.json` `dissolves`), and `moves_jump_cuts` counts the cut as covered only when that record exists.

With `moves.cover_screen_cuts = true` (the default), every visible cut between screen pieces gets deterministic
coverage even though the main rush has no face. The planner alternates wide screen framing with a subtle zoom toward
the known salient region (centred when none is known), capped by `moves.max_upscale`. When the camera overlay is
visible on both sides, its card also pulses 1.00 -> 1.06 -> 1.00 over about 0.3 s. If no safe framing change fits, the
base picture crossfades for `layout.transition_s`. These covers remain outside `max_per_min` and `min_gap_s`, and
`cuts[].coverage` records `cam-overlay-pop+screen-zoom`, `screen-zoom`, or `crossfade` for QA and review. This safety
switch remains active when `moves.style = "off"`; set `moves.cover_screen_cuts = false` to disable it explicitly.

### Density: why these defaults

Moves earn attention by being rare. The first version placed one at every other jump cut (70 in 8:47, about 8 a minute,
a move on most sentences, so none of them meant anything). A viewer reads a camera move as "this matters", which only
works if most seconds have none. The defaults:

| `moves.style` | max_per_min (any 60 s) | min_gap_s | min_salience | push-in | push length | punch-in scales | Ken Burns | max_upscale |
|---|---|---|---|---|---|---|---|---|
| `subtle` (default) | 3 | 12 | 0.5 | 1.03-1.05x | 6-12 s | 1.08x / 1.10x | 1.04x | 1.10 |
| `energetic` (short-vertical) | 6 | 6 | 0.4 | 1.05-1.08x | 4-8 s | 1.11x / 1.15x | 1.06x | 1.15 |

- `max_per_min` counts every move (it used to count push-ins and Ken Burns only) in any 60 s window; `min_gap_s` is the
  least time between two moves' starts. Three in a minute with 12 s between them is the most the style allows, about
  one move per 20 s at the busiest; the salience threshold keeps real talks far under that (a salience of 0.5 is a
  number, a turn, an emphasis or a signposted point, roughly one sentence in five).
- The best moments win the slots (score = salience plus delivery lift); a moment that lost to the cap, the gap or a
  neighbour is recorded as a skipped decision with the reason.
- Override with `--set moves.max_per_min=2`, `moves.min_gap_s=20`, `moves.min_salience=0.65` for fewer, or lower for more.

short-vertical crops to 1080x1920: a 16:9 1080p source has headroom 0.56 there (the fit already upscales it), so its
moves are capped at 0.56 x 1.15 = 0.64x, below 1: it gets no moves. A vertical (phone) or 4K source has the room.

## Resolution headroom

Headroom is source pixels per output pixel through the picture fit: a 4K source on a 1080p master has 2x, so its
moves stay lossless. The effective upscale of a move is its scale divided by the headroom. `moves.max_upscale` is the
largest effective upscale a move may add past the source resolution (0 = the style's preset). With
`moves.over_headroom = "cap"` (default) the scale is capped at headroom x max_upscale; with `"warn"` the planned scale
is kept. qa reports any effective upscale above 1.0 with its value and fails above `max_upscale`.

The headroom uses the decoded size of the main rush (rotated phone footage counts as rotated) and the master's frame:
the draft tier renders at 480p but plans against the master size (`moves.headroom_size`, set by the draft only), so a
draft shows exactly the moves the master will have.

## How render applies it

`rushes.render.camera`, shared with the zoom stage: per output frame, a crop rectangle (scale and centre, eased) as
one ffmpeg `perspective` filter with per-frame expressions (`eval=frame`, cubic), so the crop is sub-pixel accurate and
is resampled once. It runs at source resolution before the picture fit, whose lanczos scale is the only other resample
(none when the source is already the master size). `zoompan` and whole-pixel `crop` steps judder and are never used.
Both paths apply it after the picture plan and before the fit (window path: per base run; fast path: once on the
joined main picture, on output frames). The filter's timeline (`enable`) covers only the frames a move touches; every
other frame passes through untouched. With no move the filter graph is exactly what it was without the stage.
Shorts rebuild from the base pieces and carry no moves.

Placement follows the zoom: captions and graphics keep clear of the face where the moved frame shows it, and the
camera overlay scores every screen area a corner can show over the moves. These stages (and render) key on
`work/moves.json` only when a move is placed.

## Writes

- `work/screen.json` (`rushes.screen/1`): the cache-keyed sampled analysis, median source-pixel `content_rect`, OCR and
  estimated line-height evidence, warnings, and the screen segments mirrored into the authoritative moves artifact.
- `work/moves.json` (`rushes.moves/1`): the style and its resolved limits (`max_per_min`, `min_gap_s`, `min_salience`), the headroom, every move (`id`, `kind`,
  `out0`/`out1`, `f0`/`f1`, `scale0`/`scale1`, `centre` start and end, `ease`, `reason`, `moment`, `upscale`, its Take-time
  anchor) and every jump cut with its exemption and coverage choice. Screen cuts may also carry the requested camera
  overlay pop. Moves may carry an explicit `path` of keyframes instead of an ease.

Each move is an R2 decision `move:<hash>` (kind, rush, Take time of its first frame) and is listed in the review pack.
A `reject` of a `move:` id in `rushes feedback` writes an edits.json `moves` veto (`{kind, t, hide}`); the stage leaves
that move out and records "vetoed in review". Vetoes come off after planning: the alternation, push end scales,
per-minute slots and ids stay as if the move were placed, so rejecting one move removes exactly that id and changes
no other. A vetoed punch-in shows its piece wide, and the next piece stays wide too ("after a vetoed punch-in").
The veto lives in edits.json `moves`, which is left out of edits.json's key for every other stage (plan, cut, scan,
graphics, thumbnails, shorts, render): only the moves stage re-runs, through its own copy `work/edits_moves.json`,
and the stages after it see the change through `work/moves.json`.
The stage emits one `considering` (candidates, criteria, scores) and one `decided` (choice, reason, rejected options,
confidence, decision id) event per decision, including the moves it left out, the jump cuts it left uncovered, and
why.

## Gates (qa)

- `moves_smooth`: per move the sampled scale and centre are monotonic, and the largest frame-to-frame second
  difference is at most half the largest first difference (a stepped, zoompan-like path fails).
- `moves_softness`: effective upscale at most `max_upscale`.
- `moves_jump_cuts`: every jump cut that is not exempt has a verified framing change or crossfade; this includes
  visible cuts on screen-main takes.
- `screen_readable`: sampled rendered screen text is estimated at 1.2% or more of master height, from OCR boxes or an
  edge-component estimate. It warns by default, so uncertain/no-OCR evidence does not stop a hands-off run.
- `no_os_chrome`: sampled master frames on screen segments contain no detected browser/OS chrome. This is a failure;
  the default `screen.crop_chrome = true` means a hands-off rerun from moves performs the crop again.

## How to drive it

```
rushes run <take> --profile talking-head
rushes run <take> --set moves.style=energetic --only moves render
rushes run <take> --set moves.style=off
rushes run <take> --set moves.over_headroom=warn --set moves.max_upscale=1.15
rushes run <take> --set screen.reframe=off
```
