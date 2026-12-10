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
  autocorrelation pitch estimate on the voice track): a pause of 0.4 s or more before the sentence, a loudness peak and
  a pitch peak (each at least 0.75 standard deviations above the take's usual sentence). The strongest cue adds up to
  0.15 to the salience, and only when the salience is already 0.2 or more: delivery can tip a borderline point over the
  line, never make a flat sentence a point. The cues that did are named in the reason.

| Move | When | Reason shown in the review pack (examples) |
|---|---|---|
| **Punch-in** (cut-in) | a salient sentence starts within 2.5 s of a jump cut (a piece start): the framing tightens for that piece and the cut back to wide is covered by the same change | `punch-in on a key point: 'The key thing to take away...' (after a 0.9 s pause, pitch peak)` |
| **Push-in** | a face piece of at least 6 s with a salient sentence in it: an eased push toward the face that starts at least 1 s before the sentence and ends on the piece's last frame, so it resets at the cut | `push-in before the number '1.5 degrees'; 4% over 7.2 s toward the face` |
| **Ken Burns** | a screen piece (a face track with no face) of at least 6 s while a salient sentence is said | `ken-burns on the screen during a turn in the argument: 'But it turns out that...'` |
| **Cover** | a jump cut where a retake, filler or false start was cut, with nothing salient to land on: still covered, ranked after every real moment | `punch-in covering the jump cut where a retake was cut: '...'` |

Every move records its moment (`moment`: sentence id, score, salience reason, cues, text, delivery cues) in
`work/moves.json`.

- **Punch-in scales and framing.** The scale is the style's larger one for a moment of 0.75 or more (or right after a
  cut retake, filler or false start), otherwise the smaller; two punch-ins in a row never share a scale. Two punch-ins
  are never neighbours (the cut after a punch-in is already covered by the return to wide). A chapter start resets to
  wide and is never punched. A push-in's end scale stays 0.04 below the next punch-in, so that cut still changes
  framing.
- **Uncovered cuts are a design choice.** Most jump cuts have nothing salient to land on, and a cut that does not change
  the framing by 0.04 is recorded in `cuts` with the reason `no salient moment to cut in on` (or `chapter start`, `no
  face`, `no headroom`, `hidden under a B-roll span`, `vetoed in review`). `moves_jump_cuts` only checks cuts with no
  exemption, so the gate stays as it was: it still fails when a planned cover does not change the framing. Only the
  structural exemptions are also emitted as decisions.
- **Ken Burns text cap.** Capped where on-screen text would go soft. With OCR line heights (scan) under 18 output
  pixels the move stays lossless; without that evidence it is lossless only, up to the headroom: a 4K or 1440p screen
  on a 1080p master still moves, an equal-size screen gets no Ken Burns.
- **Framing:** the crop is centred on the piece's median face box from the analyze track with the eye line on the
  upper third, and clamped inside the picture, so a move is never off-frame. Through a move the crop centre follows the
  share of the crop-width change, so every frame's rectangle mixes the start and end ones: a face at the picture's
  edge is never cropped mid-push. Without a face engine no move is placed and the reason is recorded; without
  `work/salience.json` none is placed either (nothing says where a point is).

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

- `work/moves.json` (`rushes.moves/1`): the style and its resolved limits (`max_per_min`, `min_gap_s`, `min_salience`), the headroom, every move (`id`, `kind`,
  `out0`/`out1`, `f0`/`f1`, `scale0`/`scale1`, `centre` start and end, `ease`, `reason`, `moment`, `upscale`, its Take-time
  anchor) and every jump cut with its exemption. Moves may carry an explicit `path` of keyframes instead of an ease.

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
- `moves_jump_cuts`: every jump cut that is not exempt changes the scale by at least 0.04.

## How to drive it

```
rushes run <take> --profile talking-head
rushes run <take> --set moves.style=energetic --only moves render
rushes run <take> --set moves.style=off
rushes run <take> --set moves.over_headroom=warn --set moves.max_upscale=1.15
```
