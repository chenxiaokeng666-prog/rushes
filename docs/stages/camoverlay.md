# camoverlay

**Layer:** picture (after skin, before captions)

## What it does

Places the camera over the primary rush (the screen recording) in a bottom corner, for screen formats. On in the
`screen-tutorial` profile, off elsewhere. When it is on, `picture.layout = "pip"` becomes `single`: this stage places
the camera instead.

- **Camera**: the take's camera rush (`ingest.cam`). A take without one is skipped with the reason `needs a camera
  rush`: the screen is never drawn over itself. When skin has a retouched camera piece, the rounded, circle or cut-out
  card and its morph read that piece; bokeh is reserved for the full-frame face body and never enters the card.
- **Framing**: one static crop round the median face box over every visible overlay span of the analyze face track (a camera framing, not a tracker,
  so it never wobbles), sized relative to the face: the face is `face_share` (default 50 %) of the height of a 16:9
  rounded frame, 42 % of a circle; the cut-out takes a wide crop from above the head down to the bottom of the picture. Without a face track
  (analyze skipped, no face engine) the whole picture is used.
- **Corner**: with the default `consistent = true`, `corner = "auto"` chooses the duration-weighted calmer bottom
  corner once over the whole take. Each sentence group's two bottom corners are scored on the screen under them (edge density plus 4 x frame
  difference, 4 samples a second, 480 px wide, mapped through `picture.fit`). All groups are scored in one decode of
  the screen, which stops after the last kept piece; a screen that cannot be read is recorded in `score_error` and
  every corner counts as calm. Short-lived screen changes never move or hide the card. Only continuous obstruction
  for at least 20 seconds (or the larger `min_dwell`) may move it, between sentence groups, through a recorded cubic
  eased transition. With `consistent = false`, the legacy per-group yaw, busyness, dwell and `hide_busy` decisions
  remain available. An explicit
  `bottom-left`, `bottom-right`, `top-left` or `top-right` pins the card: busyness neither moves nor hides it. `left`
  and `right` are aliases for the corresponding bottom corner.
- **Size**: the rounded and cut-out overlays are `size` of the frame width across; the circle is 0.7 x that, about the
  same area as the rounded frame.
- **Styles**: `rounded` (default; an analytic anti-aliased rounded rectangle with a faint 1.5 px inset ring at 1080p
  and a two-layer soft shadow), `circle`, and `cutout` (the person without the room, from the matte stage's alpha,
  standing on the bottom edge). Under consistent geometry, one missing visible matte makes the whole take use the
  same rounded fallback rather than changing shape or size between groups. `keep_foreground = "auto"` unions the
  matte stage's cached stationary attached-object mask (for example a desk microphone) into the cut-out alpha. The
  camera picture is only cropped and scaled; a face is never generated or altered (ADR 0010).
- **Animation**: every appearance pops in and out over `morph_s` (box styles grow from 92 % and fade; the cut-out rises from
  and sinks below the bottom edge). A deliberate consistent-placement change travels between corners with cubic
  easing and no scale pulse. Screen cuts change only the screen reframe in `moves.json`; they never resize the camera.
  The full-frame morph between the face and the corner needs face pieces in the edit, which come
  with multicam.

Skipped with a reason, never drawn as an empty frame: pieces the camera rush does not cover, and pieces where the face
track shows no face (the screen only, a camera turned away). With the stage on, `picture.layout = "pip"` is off, so a
camera that is skipped is not shown at all: when fewer than half the pieces show it, `work/camoverlay.json` carries a
`warning` and qa lists it under `notices` in `out/qa.json` (a notice, never a failed gate).

**Cost.** Box styles are cheap: the shape, ring and shadow are made once per span and reused while it is fully shown.
The cut-out reads the matte for every frame and recomputes its shadow every frame (about 0.03 s a frame at 1080p and
roughly four times that at 4K, on top of the matte stage itself, which is the heavy part: see [matte](matte.md)).
Clips are not range-cached; they are rendered again whenever the stage re-runs.

## Profile keys it reads

| Key | Default | Meaning |
|---|---|---|
| `camoverlay.enabled` | `false` | Run the stage (`true` in `screen-tutorial`). |
| `camoverlay.consistent` | `true` | Choose one take-wide crop, size and corner; only sustained obstruction may create a recorded eased relocation. |
| `camoverlay.style` | `"rounded"` | `rounded`, `circle` or `cutout` (needs `matte.enabled`). |
| `camoverlay.corner` | `"auto"` | `auto`, an explicit corner, or `left` / `right` (bottom aliases). Explicit values pin placement regardless of busyness. |
| `camoverlay.size` | `0.22` | Overlay width as a share of the frame width. |
| `camoverlay.margin` | `0.025` | Gap to the frame edges as a share of the frame width. |
| `camoverlay.face_share` | `0.5` | Face height as a share of the rounded frame's height. |
| `camoverlay.busy` | `0.05` | Corner score above which the corner under the overlay is busy (range 0..5: edge density + 4 x frame difference). Used only by `auto`. |
| `camoverlay.calm_ratio` | `0.5` | The other corner must score below this share (0..1) of the busy one. Used only by `auto`; it is a ratio, not a pinning control. |
| `camoverlay.min_dwell` | `4.0` | Seconds in a corner before a move (`consistent = true` enforces at least 20 seconds). |
| `camoverlay.hide_busy` | `0.25` | With `consistent = false`, both corners above this duck the overlay out for that group. |
| `camoverlay.morph_s` | `0.35` | Seconds of the pop in and out. |
| `camoverlay.shadow` | `true` | Soft drop shadow. |
| `camoverlay.keep_foreground` | `"auto"` | For cut-outs, keep and temporally clamp a cached static mask of attached foreground objects; `off` leaves the matte unchanged. |
| `render.width`, `render.height` | `1920`, `1080` | The overlay is drawn at the master's size. |
| `picture.fit` | `"pad"` | How the screen sits in the frame (for corner scoring). |

## Writes

- `work/camoverlay/cam-NNNN.mov`: one alpha clip per span (consecutive sentence groups on one corner in one style):
  ProRes 4444 with a 16-bit alpha plane, BT.709 tagged, exactly the span's frames at the output rate, the size of its
  box.
- `work/overlays/camoverlay.json`: each clip registered with `overlays.register` (kind `camera`, `z = 10`, box = the
  overlay plus room for its shadow, in output time). The render composites it in its window; graphics and captions ask
  `overlays.boxes_between` and keep clear of it. Cleared when the stage starts.
- `work/camoverlay.json` (`rushes.camoverlay/1`): per piece (drawn with its style, or skipped with a reason), per
  sentence group (times, corner scores, corner and placement reason), the framing crops, the overlays, and when they apply `warning`
  (camera mostly lost), `score_error` (screen unreadable), deliberate `geometry_changes`, and cut-out
  `alpha_stability`. Its inputs are keyed on `matte.json`, which changes
  whenever the matte stage's alpha files can.

QA adds `overlay_geometry_stable` (one size and position except recorded eased changes) and, for a foreground-clamped
cut-out, `overlay_alpha_stable` (static-region frame-to-frame alpha change at most 0.002).

## How to drive it

```
rushes run <take> --profile screen-tutorial
rushes run <take> --profile screen-tutorial --set camoverlay.style=circle --only camoverlay render
rushes run <take> --profile screen-tutorial --set camoverlay.corner=bottom-left --only camoverlay render
rushes run <take> --profile screen-tutorial --set matte.enabled=true --set camoverlay.style=cutout
rushes run <take> --profile screen-tutorial --set camoverlay.consistent=false --set camoverlay.min_dwell=8 --set camoverlay.hide_busy=0.4
```

## Why this way

- ffmpeg composites the clips in the render window pass; the browser is not used for the camera (DESIGN 6, round 2,
  question 8: 4x slower than real time at 4K on CPU).
- The corner choice is deterministic and tested as properties (Hypothesis): consistent mode ignores short salience
  and records every rare eased move; legacy mode never moves within `min_dwell` or mid-sentence.
- The synthetic golden still `tests/golden/camoverlay_rounded.png` guards the look (SSIM >= 0.99).
