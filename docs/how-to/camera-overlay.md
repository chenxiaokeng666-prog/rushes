# Put your camera over a screen recording

Goal: a screen tutorial with your face in a bottom corner that keeps out of the way of the action on screen, never
covers the captions or a lower third, and never shows an empty frame.

## 1. Lay out the take

Two files in one folder: the screen recording and the camera. In the `screen-tutorial` profile the camera file is any
file whose name matches `*cam*` (`ingest.cam`); the other video is the screen (`ingest.main`). A separate audio
recorder is optional (`ingest.audio`).

```text
my-tutorial/
  screen.mp4
  cam.mp4
```

The files do not need to start together: ingest finds the offset by cross-correlating their audio (`ingest.sync`).

## 2. Run with the screen-tutorial profile

```bash
pip install "rushes[face]" && rushes models fetch yunet     # face track for the framing and the skip rule
rushes run ./my-tutorial --profile screen-tutorial
```

`screen-tutorial` has `camoverlay.enabled = true`. With the default `camoverlay.corner = "auto"`, each sentence
group's head yaw picks its side so you face into the frame. A deadband keeps small pose changes from making the card
jitter, and a group with no pose keeps the previous side. Screen edges and motion break a frontal gaze tie. Gaze- and
busyness-driven moves happen only between sentences and not more often than every `camoverlay.min_dwell` seconds.
When both bottom corners are busy the automatic overlay ducks out for that group.

To pin it, set `camoverlay.corner` to `bottom-left`, `bottom-right`, `top-left` or `top-right`; screen busyness then
never moves or hides it. `left` and `right` are shorter aliases for the bottom corners. In a coming release, the web
UI's drag-to-place control will write `camoverlay.corner`; for now, set the key directly.

## 3. Choose a look

| `camoverlay.style` | Look | Needs |
|---|---|---|
| `rounded` (default) | 16:9 rounded rectangle, head and shoulders, soft shadow | nothing more |
| `circle` | circle, a bit tighter on the face | nothing more |
| `cutout` | you without your room, standing on the bottom edge | `matte.enabled = true` (and its extra and model, see [background blur](background-blur.md)) |

```bash
rushes run ./my-tutorial --profile screen-tutorial --set camoverlay.style=circle --only camoverlay render
```

`camoverlay.size` (share of the frame width, default 0.22), `margin`, `face_share` (how much of the frame height the
face fills), `shadow` and `morph_s` (the pop in and out) are in the [stage page](../stages/camoverlay.md).

## How it stays out of the way

Every stage that draws over the picture registers its boxes in output time (`work/overlays/*.json`). Graphics place
their cards clear of the camera box and of faces; captions pick a baseline clear of every registered box while it is
on screen. Then qa checks the master: `overlay_captions` (no burned caption over an overlay while both show),
`overlay_overlap` (no two overlays over each other) and `overlay_safe` (the visible card inside the title-safe margin
and the platform's UI bands; its soft shadow may run to the edge). A failure there fails the run. The `cutout` style
stands the person on the bottom edge on purpose, so `overlay_safe` lets a cut-out camera's bottom reach the frame edge;
its other edges keep the margin, and on a vertical master it still keeps clear of the platform's bottom UI band.

## When the camera is not shown

The camera is skipped, with the reason recorded in `work/camoverlay.json`, for pieces the camera file does not cover
and pieces where no face is found (you looked away, stepped out). A take without a camera file skips the stage: the
screen is never drawn over itself. When fewer than half the pieces show the camera, qa lists a notice.

The camera picture is only cropped and scaled, never retouched or blurred: skin and bokeh work on the main rush, which
here is the screen.

Reference: [stages/camoverlay.md](../stages/camoverlay.md), [stages/captions.md](../stages/captions.md),
[stages/qa.md](../stages/qa.md).
