# layout

Presenter appearances. In a screen recording with a webcam (an OBS take: the screen is `main`, the webcam `cam`), the
edit switches per sentence group between two layouts:

- **screen**: the screen, with the camera in the camoverlay card;
- **face**: the camera full frame, framed chest-up.

A reference explainer shows the presenter full frame only now and then: after the opening, for an opinion, at a
section edge, at the close and after a long stretch of screen. Those short beats keep an edit from feeling
machine-made. This stage decides them on whole sentences and renders them. ADR 0021 records the design.

Layer: picture. Runs after `broll` (beats never cover a B-roll span), before `audio`, `matte`, `skin`, `bokeh`,
`moves`, `camoverlay`, `graphics` and `captions`, which read its timeline.

## Inputs and outputs

| Reads | Writes |
|---|---|
| `work/ingest.json` (`cam`), `work/edl.json` (pieces, chapters), `work/words.json`, `work/sentences.json`, `work/analysis.json` (camera face track, screen activity), `work/salience.json` when present, `work/broll.json` (only when a span is placed), `work/edits_layout.json` (vetoes and pins), the camera rush | `work/layout.json` (`rushes.layout/1`), `work/layout/face-NNNN.mkv`, `work/overlays/layout.json` |

Profile keys: `layout.*` (see the profile reference), plus `render.width`, `render.height`, `camoverlay.enabled` and
`stages.skip` (who renders the transition).

Without a camera rush the stage writes an empty timeline with the reason (`needs a camera rush`): a talking-head take
is the face throughout. Off in `base` (`layout.enabled = false`), on in `screen-tutorial`.

## How beats are chosen

All of it is `rushes.layout.solve`: pure, deterministic, no model.

1. **Units.** Every kept sentence is a unit, from its first kept word to its last on the output. The boundary
   between two units is a cut join that lies between them (the switch hides the join), else the middle of the
   pause. Boundaries snap to output frames. A switch happens only at a boundary, so a beat starts and ends on a
   complete thought.
2. **Cues** (value per second of the unit; the reference's trigger scores divided by 4):

   | cue | weight | when |
   |---|---|---|
   | hook | +1.5 first sentence, +1.0 the rest of `hook_s` | only with `first_beat_s = 0` (the presenter opens the video) |
   | close | +1.0 the last sentence, +0.2 the rest of the last `outro_share` | |
   | section | +0.75 | the first sentence of a chapter, or the last one before it |
   | punchline / key point / turn / emphasis | +0.75 / +0.6 / +0.4 / +0.3, times the salience score | `work/salience.json` |
   | opinion | +0.5 | a phrase of `layout.opinion` ("I think", "to be honest", "in my case" ...) |
   | cta | +0.5 | a phrase of `layout.cta` |
   | address | +0.15 | a word of `layout.address` ("you"), not about the screen |
   | visual | -0.75 | a number, quotation marks, a phrase of `layout.visual`: the picture carries it |
   | demo | -0.6; -1.6 while the screen is busy | a phrase of `layout.demo` ("here", "click", "you can see" ...) |
   | busy | -0.3 | the screen's activity (analyze) above `layout.busy` |

   The phrase lists are whole words, case-insensitive, and are profile keys: a profile for another language brings
   its own.
3. **Not allowed** the face: a unit under a B-roll span, in a piece the camera rush does not cover, or where the
   camera's face track sees no face (sample by sample, so a presenter who leaves partway through a piece is caught), one that starts before `first_beat_s`, and one longer than `max_s`.
4. **Solve.** A dynamic programme over the boundaries, and over the face time used so far, proposes alternating face
   and screen segments. A face segment lasts `min_s` to `max_s`; a screen segment between two beats lasts at least
   `min_screen_s`. Within the exact-work budget, the final pick is ordered exactly: first
   the minimum achievable screen overrun in frames, using one rounded `max_screen_s` frame cap everywhere; then,
   among only those plans, an exact face-frame share inside `share +/- share_band` if one exists, otherwise the exact
   share nearest the band; then the largest integer cue score, with each unit's value quantized to exact thousandths
   before multiplication by its face frames; then the best spacing score. The spacing score includes minus
   `(spread * x^2 + x^4 / 4)`, where
   `x = gap / target_gap_s`, for each gap between two beats (beats spread evenly
   over the video), minus `2 x (beat / max_s)^2` for each beat (beats stay short), and a small pull towards `share`.
   `spread` is therefore a relative weight inside the spacing tie-break: no spacing gain can replace a cue. A cheap
   up-front estimate counts legal graph transitions across their possible face-frame states. Within its budget, an
   exact suffix DAG proves the first rank, exact backward-reachability bitsets restricted to that overrun prove the
   second, and a reachability-pruned lexicographic tuple search handles the cue and spacing ranks. Above the budget,
   only overrun and share remain exact. Cue and spacing selection is approximate: the best bucketed hint validated
   against those two exact ranks is used, or a validated reachable plan when no hint qualifies. Quantized share and
   quantized overrun never accept or reject a plan. So the result leaves the band only when no minimum-overrun
   whole-sentence plan fits it, however strong the cues elsewhere.
   With `close_beat`, the best allowed unit of the last `outro_share` is pinned first, so the close always has a
   beat. With `hook_s` above 0 and the face allowed on the first kept sentence (`first_beat_s = 0`, a face in the
   camera), that sentence is pinned as well: the face opens the video, ahead of every other rule; the beat holds the
   first sentence alone when the next one would pass `max_s`. Ties: the smaller face total, then fewer switches, then the earlier start.
5. **Reasons.** Each beat's reason is its strongest cue ("face for the hook", "face for an opinion: 'I think ...'",
   "face to close the section before 'Setup'", "face for the close"), else the screen stretch it breaks ("face after
   64 s of screen"), else "face to keep the presenter in view (layout.share)".

`mode = "face"` shows every allowed unit, `mode = "screen"` none (the stage still writes the timeline).

## Defaults

The `base` defaults are a measured reference explainer's pattern: 11 % of the runtime on the face (qa notice outside
+/- 3 points), beats of 3 to 7.5 s (median about 5.4 s), a typical gap of 30 s and never more than 67 s, no two beats
within 6 s, no beat before 45 s (the hook stays on the screen), one beat in the last 10 %, 0.25 s dissolves, chest-up
framing (the face about 28 % of the frame height). A creator's own channel usually wants more of the creator:
`screen-tutorial` sets `share = 0.33`, `first_beat_s = 0` (the presenter is the hook), `max_s = 20`, `target_gap_s = 20`, `max_screen_s = 40`, `spread = 10` (a third on the face, with stronger pressure against uneven gaps among equal-cue plans) and the morph.

## Rendering

Each beat is one lossless FFV1 clip of the camera rush, exactly the beat's frames at the output rate, cropped to
fill the frame round the median face (`layout.face_height`: the face box is that share of the crop's height, at most
2x into the camera), registered as a base-layer overlay (z 6: over the screen, under the camera card, graphics and
captions). The voice is the take's audio throughout.

Transitions:

- `transition = "crossfade"`: the beat fades in and out over `transition_s` (inside the beat).
- `transition = "morph"` with camoverlay on: camoverlay renders the first and last `transition_s` of the beat. The
  card it drew just before grows into the full frame (eased; its corners square off, ring and shadow fade), and
  shrinks back into the card after. Where no card shows (hidden over a busy corner, or the cut-out style), the face
  fades in instead. The beat's own clip then covers only the part in between (`body` in `layout.json`).

## What other stages do with it

- **camoverlay** draws no card inside a beat; a card next to a morph ends (or starts) without its pop.
- **moves** places no move on the screen under a beat (its opaque part). Punch-ins on the face itself are the moves
  planner's to add: `layout.json` `timeline` and `appearances` are the interface.
- **captions** treat the screen as hidden inside a beat and keep clear of the camera face, mapped through the beat's
  crop.
- **bokeh** and **matte** work on `main` only; a blurred background on the full-frame face would need a matte of the
  camera rush (not done yet).
- **qa** lists `layout.json` `warnings` as notices: the share outside its band, a screen stretch over `max_screen_s`
  that no allowed sentence could break, no beat in the close, and no beat at all while `share` is above 0 (the
  sentences each rule ruled out, e.g. "under a B-roll span: 12", or "no kept sentence" when there is no transcript).
  Each names the beat ids to move or drop.

## Review

Every beat is a `layout:<hash>` decision (over the take time of its first word) in the review pack's `layout`
section, with its reason and cues. Feedback:

- `reject`: edits.json `layout` `{t, hide: true}`; the beat stays on the screen. Vetoes come off after the solve, so
  every other beat keeps its place and id.
- `change` with `move: {out0, out1}` (output seconds): the veto plus a pin `{t0, t1, layout: "face"}` in take time;
  the sentences starting there must show the face and the rest is solved around them. A pin with
  `layout: "screen"` keeps sentences on the screen. Pins no plan can hold are dropped with a note.

The vetoes and pins reach only this stage (`work/edits_layout.json`), so they re-run layout and what follows it.
