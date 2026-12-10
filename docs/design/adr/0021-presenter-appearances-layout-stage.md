# 0021: Presenter appearances are a `layout` stage that solves face spans on whole sentences

## Status
Proposed (v0.3, task LAY).

## Date
2026-12-09

## Context
A screen recording with a webcam can show the presenter two ways: the screen with a small camera card, or the camera
full frame. A reference explainer switches to the full-frame face only at meaningful moments (the hook, opinions,
section starts, the close, after long screen stretches). The switch must never cut a sentence, must keep a target
share of the runtime, must stay on the screen while the presenter demonstrates something, and every appearance must
be a review decision a person can veto or move. Later picture stages (camoverlay, moves, captions, bokeh) need to
know which layout is on screen when.

## Decision
- A new deterministic stage `layout`, in the picture layer right after `broll`. It reads the cut, the sentences, the
  plan chapters, `work/salience.json` when present, the analyze screen activity and the camera face track, and writes
  `work/layout.json` (`rushes.layout/1`): a back-to-back timeline of `face` / `screen` segments plus one record per
  appearance (id, reason, cues).
- The choice is a dynamic programme over sentence boundaries and the face time used so far, picked in order: the
  least screen over `max_screen_s`, then inside `layout.share +/- share_band`, then the cue value. So it lands in the
  band whenever a whole-sentence plan does (a Lagrangian price per face second, bisected, was tried first: it skipped
  legal in-band plans when the share jumped; a finite out-of-band penalty let strong cues win over the band); min / max appearance length, a minimum screen gap and a soft maximum screen
  stretch are constraints. Documented tie-breaks make it reproducible. No model is needed; a model's salience only
  enters through `salience.json` (ADR 0002).
- Face spans are the camera rush rendered full frame and registered as base-layer overlays, the inverse of a B-roll;
  the stages that already respect B-roll's opaque parts treat a face span the same way.
- camoverlay owns the morph between its card and the full-frame face, because only it knows the card's corner and
  size; the layout stage's own crossfade is the fallback.
- Review: each appearance is a `layout:<hash>` decision. A veto is applied after the solve (other ids stay); a move
  is a veto plus a pin that enters the solve.

## Alternatives considered
- **Switch the base picture in render** (a second base source per piece): touches the window compositor and every
  mezzanine stage, and moves/bokeh would apply to the wrong picture.
- **Greedy picks by cue strength**: simpler, but cannot hold the share target and the maximum screen stretch together
  without ad hoc repair passes.
- **Let the planner (`plan`) decide**: `plan` runs before the cut; appearances live on the output timeline and must
  respect B-roll spans and cut joins.

## Consequences
- One more stage, a no-op when off (base) or without a camera rush. Talking-head profiles leave it off.
- `work/layout.json` is a small public interface: moves (punch-ins on the face), captions and bokeh can follow it
  without knowing the solver.
- The base defaults are a measured reference explainer's pattern (11 % share, short beats, none in the hook, one at
  the close); a creator's profile sets its own share and opening. All are profile keys, safe to set from the GUI.
