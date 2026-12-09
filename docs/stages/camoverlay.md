# camoverlay

**Layer:** picture (after skin, before captions)

## What it does

Places the camera over the primary rush (the screen recording) in a bottom corner, for screen formats. On in the
`screen-tutorial` profile, off elsewhere. When it is on, `picture.layout = "pip"` becomes `single`: this stage places
the camera instead.

- **Camera**: the take's camera rush (`ingest.cam`), else the main rush (a single-camera take). In a single-camera take,
  a piece the skin stage retouched is read from `work/skin/<piece>.mkv`, so the overlay shows the same face as the rest
  of the edit; `pieces[*].source` in `work/camoverlay.json` records `skin` or `rush`.
- **Framing**: a static crop round the median face box of the analyze face track (a camera framing, not a tracker,
  so it never wobbles), sized relative to the face: the face is 40 % of the height of a 16:9 rounded frame, 42 % of a
  circle; the cut-out takes a wide crop from above the head down to the bottom of the picture. Without a face track
  (analyze skipped, no face engine) the whole picture is used.
- **Corner**: kept pieces are joined into sentence groups (a new group starts where a piece shares no sentence with
  the one before). Each group's two bottom corners are scored on the screen under them (edge density plus 4 x frame
  difference, 4 samples a second on a 480 px decode, mapped through `picture.fit`). The overlay starts bottom-right,
  or on the calmer side when bottom-right is busy, and moves only between sentence groups, never mid-sentence: when
  its corner scores above `busy`, the other scores below `calm_ratio` of it, and at least `min_dwell` seconds have
  passed since it was placed. A group where both corners score above `hide_busy` shows no overlay.
- **Styles**: `rounded` (default; an analytic anti-aliased rounded rectangle with a faint 1.5 px inset ring at 1080p
  and a two-layer soft shadow), `circle`, and `cutout` (the person without the room, from the matte stage's alpha,
  standing on the bottom edge). A sentence group with a piece that has no matte is drawn `rounded`, with the reason in
  `pieces[*].fallback`. The camera picture is only cropped and scaled; a face is never generated or altered (ADR 0010).
- **Animation**: every span pops in and out over `morph_s` (box styles grow from 92 % and fade; the cut-out rises from
  and sinks below the bottom edge). A corner change is a pop out at the end of one sentence group and a pop in at the
  start of the next. The full-frame morph between the face and the corner needs face pieces in the edit, which come
  with multicam.

Skipped with a reason, never drawn as an empty frame: pieces the camera rush does not cover, and pieces where the face
track shows no face (the screen only, a camera turned away).

## Profile keys it reads

| Key | Default | Meaning |
|---|---|---|
| `camoverlay.enabled` | `false` | Run the stage (`true` in `screen-tutorial`). |
| `camoverlay.style` | `"rounded"` | `rounded`, `circle` or `cutout` (needs `matte.enabled`). |
| `camoverlay.size` | `0.22` | Overlay width as a share of the frame width. |
| `camoverlay.margin` | `0.025` | Gap to the frame edges as a share of the frame width. |
| `camoverlay.busy` | `0.05` | Corner score above which the corner under the overlay is busy. |
| `camoverlay.calm_ratio` | `0.5` | The other corner must score below this share of the busy one. |
| `camoverlay.min_dwell` | `4.0` | Seconds in a corner before a move. |
| `camoverlay.hide_busy` | `0.25` | Both corners above this: the overlay ducks out for that group. |
| `camoverlay.morph_s` | `0.35` | Seconds of the pop in and out. |
| `camoverlay.shadow` | `true` | Soft drop shadow. |
| `render.width`, `render.height` | `1920`, `1080` | The overlay is drawn at the master's size. |
| `picture.fit` | `"pad"` | How the screen sits in the frame (for corner scoring). |

## Writes

- `work/camoverlay/cam-NNNN.mov`: one alpha clip per span (consecutive sentence groups on one corner in one style):
  ProRes 4444 with a 16-bit alpha plane, BT.709 tagged, exactly the span's frames at the output rate, the size of its
  box.
- `work/overlays/camoverlay.json`: each clip registered with `overlays.register` (kind `camera`, `z = 10`, box = the
  overlay plus room for its shadow, in output time). The render composites it in its window; graphics and captions ask
  `overlays.boxes_between` and keep clear of it. Cleared when the stage starts.
- `work/camoverlay.json` (`rushes.camoverlay/1`): per piece (drawn with its source and style, or skipped with a
  reason), per sentence group (times, corner scores, corner), the framing crops and the overlays.

## How to drive it

```
rushes run <take> --profile screen-tutorial
rushes run <take> --profile screen-tutorial --set camoverlay.style=circle --only camoverlay render
rushes run <take> --profile screen-tutorial --set matte.enabled=true --set camoverlay.style=cutout
rushes run <take> --profile screen-tutorial --set camoverlay.min_dwell=8 --set camoverlay.hide_busy=0.4
```

## Why this way

- ffmpeg composites the clips in the render window pass; the browser is not used for the camera (DESIGN 6, round 2,
  question 8: 4x slower than real time at 4K on CPU).
- The corner choice is deterministic and tested as properties (Hypothesis): no move within `min_dwell`, never
  mid-sentence, hidden exactly when both corners are busy.
- The synthetic golden still `tests/golden/camoverlay_rounded.png` guards the look (SSIM >= 0.99).
