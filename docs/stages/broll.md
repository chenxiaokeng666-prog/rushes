# broll

Lays short B-roll clips (a screen recording, a data animation) over the A-roll picture while the speaker talks about
them. The voice goes on: the A-roll's audio is the master throughout, and a B-roll's own sound is never mixed.

Layer: picture. Runs after `picture`, before `audio`, `matte`, `skin`, `bokeh`, `moves` and `camoverlay`.

## Why a stage of its own, here

- **Not part of `plan`.** `plan` runs before the cut and works on source sentences. B-roll spans live on the output
  timeline of the finished cut, and they must never start next to a cut join.
- **Not part of render.** Each span is a review decision (`broll:<hash>`) that a reviewer can veto. Moves, bokeh and
  camoverlay must know the spans before they run: moves places nothing under a span, bokeh skips hidden pieces, and
  camoverlay draws the speaker over the span.
- **After `picture`.** The stage needs the cut (`edl.json`), the transcript (`words.json`, `sentences.json`) and the
  picture fit.

## Inputs and outputs

| Reads | Writes |
|---|---|
| `work/ingest.json` (`broll`: each insert's file, probed), `work/edl.json`, `work/words.json`, `work/sentences.json`, the B-roll files, `work/edits_broll.json` (vetoes) | `work/broll.json` (`rushes.broll/1`), `work/broll/span-NNNN.mkv`, `work/overlays/broll.json` |

Profile keys: `broll.*` (see the profile reference), plus `render.width`, `render.height` and `picture.fit`.

The take folder holds the A-roll and the B-roll files. Ingest keeps every file that matches a `broll.inserts` glob out
of the main and camera picks, so the A-roll is `main`. `ingest.main = "cam*"` names it explicitly. Each insert's file
goes into `ingest.json` with its duration, rate, frames, size and `has_audio`. A B-roll without audio is fine; one
with audio is muted (`muted = true`).

## Placement (`rushes.broll.plan`, deterministic)

1. **Match.** A phrase matches a run of kept words, ignoring case. Every word of the phrase but the last must equal
   its word; the last must be a prefix of its word (`"temperature anomal"` matches "temperature anomalies").
2. **Span.** A span starts `broll.lead_s` before the first matched word and runs to the end of that word's sentence
   (its last kept word). It is then clamped to the insert's `[min_s, max_s]`, to the chapter it starts in (an EDL
   chapter boundary) and to the runtime. If its start falls within `broll.join_guard_s` (0.3 s) of a cut join, it
   moves to just after the join. The edges snap to output frames. A span that ends up shorter than `min_s` is dropped
   with its reason.

   A **data** insert (`kind = "data"`, the default: a chart or a map that viewers read) must stay up long enough to
   read. It runs on through the following sentences until it has been up `min_read_s` (8 s by default), ending on a
   sentence end. It then runs on through every further sentence that speaks one of its phrases again (the same
   thought), while it stays within the clip's length and `max_s`. A data span that still cannot stay up
   `min_read_s` (a chapter, such as a question card, or the video ends first) is left out: a visual too quick to read
   is worse than none. `kind = "footage"` keeps the sentence rule and `min_s`. The span's `length` says which rule set
   its end.
3. **Merge.** Spans of one insert that overlap, or sit within `broll.merge_gap_s` of each other, become one span (at
   most `max_s` long; a data span at most the clip's length or `min_read_s`, whichever is longer). A later mention
   extends the span to the end of its own sentence.
4. **Spacing.** Spans are kept in time order. A span is kept only if it starts at least `broll.min_gap_s` after the
   previous kept span ends, and while fewer than `broll.max_per_min` spans start in the 60 s before it.
5. **Vetoes.** Review vetoes (edits.json `broll`) come off last, so rejecting one span removes exactly that id; every
   other span keeps its place and id.

6. **Window.** Each kept span picks the part of the clip that matches what is said, in this order:
   - `at_s`: a clip-time hint in the insert; the window starts there.
   - `years = [first, last]`: the years the clip runs through (the GISTEMP map: `[1880, 2023]`). The latest year or
     decade spoken in the span ("2023", "the 1950s") sets where the window ends (`clip_f1`); with two years spoken
     ("from 1880 to 1950"), the earlier one is where it starts at the latest. An early year bounds the window: the
     clip plays up to it and then holds (or slows), never past it. Only a bare four-digit word counts ("2,000" and
     "2.5" do not).
   - `window = "end"`, or `"auto"` with `cumulative = true` (an animation that builds up, such as a map of warming
     over time): the window ends at the clip's end, where the data is latest.
   - Otherwise the clip plays from its `playback` position.

   A window shorter than the span holds its last frame (`overrun = "hold"`), slows down to fill the span
   (`"slow"`, never below half speed, then holds) or loops (`"loop"`). The span records `window`
   (`mode`, `clip_f0`, `speed`, `reason`), and its reason ends with the window choice.

Ids are R2 decision ids, `broll:<hash>`, hashed over the insert name and the take time of the anchor word (key
`[insert, ms]`). The length and window choices never change the id, so a veto still finds its span after either
changes. For every candidate, kept or dropped, the stage emits a `considering` / `decided` event pair with
the reason.

## Picture

For each span the stage writes one lossless FFV1 clip with exactly the span's frames at the output rate, fitted to the
master frame with `picture.fit`:

- `playback = "restart"` plays the clip from its start each time; `"continue"` resumes where the insert's last span
  stopped (and starts over once the clip is used up).
- `overrun = "hold"` freezes the clip's last frame when the span outlasts it; `"slow"` stretches the window first
  (down to half speed); `"loop"` starts the clip again with a crossfade (`broll.transition_s`, at most a third of the
  clip).

Each clip is registered as a **base-layer overlay** (`layer = "base"`, the full frame, z 5). The render composites it
like any overlay (the window path), with an alpha crossfade at both ends (at most a third of the span). A data insert
eases in and out over 1 s (`transition_s` per insert; a smoothstep curve, `fade.ease = "smooth"` in the overlay
manifest, drawn as six linear alpha pieces). Footage uses `broll.transition_s` (0.4 s), linear. It sits under the camera card (z 10), the graphics and the captions. Captions, graphics placement and qa's
overlay gates ignore base-layer overlays, so they do not keep clear of the whole frame.

What happens to the A-roll frames under a span. The opaque part is the same frames everywhere
(`rushes.broll.opaque_frames`): from two frames after the first frame at or after `out0 + fade` (ffmpeg's fade
ramp can lag that long) through the last frame at or before `out1 - fade`. A test measures the rendered alpha at
23.976, 29.97 and 59.94 fps.

- **moves:** a span hides the A-roll only in its opaque part, inside the crossfades. A move that lies wholly in that
  part (with the frame after it) is left out; every move that shows, even partly, stays as planned, so it still covers
  its cut. A jump cut is exempt only when the frames on both sides of it are opaque and no kept punch-in covers it.
  A cut at a span's edge, or in a crossfade, is on screen and is covered as usual. Every other move keeps its id.
- **bokeh:** passes a piece through untouched when the opaque part of a span hides it whole. The crossfades show the
  A-roll, so a piece that shows in a crossfade keeps its blur, and the blur never changes mid-fade.
- **camoverlay** (`layout = "screen+cam"`, in a take without a camera rush): the overlay source for the span is the
  A-roll itself. It draws the span's frames of every piece the span crosses, in the camoverlay card; the cut-out reads
  each piece's matte from the right frame. The corner is scored on the span's B-roll clip, with the same
  busy/calm rules the camera overlay uses. A span without a face in the A-roll gets no card. With
  `layout = "screen"`, the B-roll plays alone. A take that has a camera rush keeps the camera card as before.
- **captions** do not avoid the A-roll face in the opaque part of a span (it is off screen there), but still avoid it
  in the crossfades. A cue that touches a span keeps the bottom baseline (`captions.position`): the B-roll is the
  content, so a cue never moves up over it, even when the picture is busy. If the speaker's card, or the A-roll face
  still showing through a crossfade, blocks the centred cue, the cue steps sideways clear of it (inside a 5% side
  margin); if no step clears it, it rewraps narrower onto one more row and steps again. If only the face cannot be
  cleared, the cue keeps clear of the card (a qa gate) with a warning. Only when nothing clears the card does it stay
  centred at the bottom, with a warning.
- **thumbnails** never pick from B-roll frames. They use the analyzed camera presenter automatically for a
  screen-main take and the main-rush presenter otherwise.
- **shorts** cut from the master and may include B-roll spans.

## Review

`rushes review-pack` lists each span under `broll`, with its id, insert, layout, output times, the take time of the
anchor word (`src`) and the reason. A feedback `reject` writes edits.json `broll: [{insert, t, hide}]`. The broll
stage reads it through `work/edits_broll.json`: the veto re-runs the broll stage and the stages after it, and no
other stage that reads edits.json.

## Cache

With broll off (or no inserts), ingest's key leaves out the broll keys, and no stage keys on `work/broll.json`
(moves, bokeh, camoverlay) or on a broll overlay file (render, captions, graphics). Existing takes keep their keys.
