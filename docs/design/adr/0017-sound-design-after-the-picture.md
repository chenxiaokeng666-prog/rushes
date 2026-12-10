# 0017: The music and ambience beds are mixed in the audio stage; SFX in a post-graphics `sfx` pass

## Status
Proposed (v0.3, soundscape track SC1-SC5).

## Date
2026-12-09

## Context
Sound effects belong on picture events: graphic entrances, screen transitions, punch-ins. Those events are planned
by `moves`, `camoverlay` and `graphics`, which run after `audio`. The draft tier (R1) shares the stages up to `audio`,
so `audio` cannot move after the picture layers without making every draft wait for them. The master's loudness is
solved and true-peak limited in `audio` (`chain.finish`).

## Decision
- Music and ambience beds are mixed in `audio`, through a `beds` hook in `chain.finish`, before the loudness solve and
  the limiter. The draft hears them, and the master's level is solved with them in.
- SFX are mixed by a new `sfx` stage between `captions` and `render`. It reads the events that exist by then, adds
  the sounds centred and quiet (16 dB under the voice by default), re-applies the master true-peak limiter and writes
  `work/mix_sfx.wav`. `work/sfx.json` names the audio the render muxes. With nothing placed, that is `work/mix.wav`
  itself, so "off" is bit-identical by construction.
- Sound choices are profile keys (`sound.*`) that only `audio` and `sfx` read, so swapping a track re-runs audio, sfx,
  render and what follows the master, never a picture stage. edits.json is an input of plan, so choices there would
  re-run the whole edit.

## Alternatives considered
- **Move `audio` after `graphics`**: breaks the draft tier's shared stages, and every draft would wait for the picture
  stages.
- **Mix SFX in the render's ffmpeg graph**: puts level and limiter work into the delivery encode, and leaves no
  record for qa or the review pack.
- **Compute event times in `audio` from the same planners**: a card the graphics stage could not place would still get
  a sound.

## Consequences
- One more stage, which costs nothing when off. The render takes `work/sfx.json` as an input.
- Shorts keep `work/mix.wav` (no SFX).
- The pause-floor gate measures the voice's own floor when beds are on, because the beds fill the pauses by design.
