# Mattes: how Rushes separates a person from the room

A **matte** (or alpha) says, for every pixel of every frame, how much of it is the person: 1 inside, 0 in the room
behind, values in between at soft edges such as hair. Background blur, skin evening, the cut-out camera overlay and
thumbnail cut-outs all depend on it, and a bad matte shows in all of them at once: a glow round the head, a hand that
vanishes, an edge that crawls from frame to frame. This page explains the choices behind the matte stage and its gates.

## Video is not a stack of photos

Single-image segmentation models (BiRefNet, MediaPipe's selfie segmenter) are trained on photos. Run one per frame and
each answer is good on its own, but the edge moves by a pixel or two between frames for no reason in the picture:
on video that reads as shimmer, and once the background is blurred, as a crawling outline. Rushes keeps the strong
per-image models and adds the time dimension itself, deterministically:

1. **Inference at low resolution** (about 1024 px wide; the model's own input size) is where nearly all the cost is.
2. **Edge-aware upsampling**: a guided filter against the full-resolution luma moves the edge onto the real picture
   edge, but only inside the low-resolution matte's own 3x3 band, so dark hair cannot smear into a dark wall.
3. **Motion-adaptive temporal filter** (`matte.params.temporal`, default 0.6): where the picture is still, alpha is
   averaged over frames; where it moves, alpha follows at once. A still speaker gets a steady edge without lag on a
   moving hand.
4. **A 0.8 px feather** (at 1920 px) so the edge is never a hard step.

The pieces of the edit are matted on the camera rush at the output frame rate, padded by half a second so the temporal
filter is warm at the first frame, and cached per range (see [caching](caching.md)).

## Two engines, one contract

| | BiRefNet | MediaPipe selfie |
|---|---|---|
| Licence | MIT code and weights | Apache-2.0 |
| Edges | tight, good hair | softer, wider fringe |
| Cost at 1080p | about 6.5 s a frame on CPU (`general-lite`); about 2 frames a second on a discrete GPU (`portrait`) | about 0.25 s a frame on CPU |
| Use | the default; full takes on a GPU or a remote worker | long takes on CPU, previews, a small corner overlay |

BiRefNet comes in three sizes. Which one fits depends on memory, so `model = "auto"` decides per backend from the
GPU's **total** memory (not free memory, so the choice does not change from run to run): CPU or under 10 GB
`general-lite`, 10 GB or more `portrait`, 24 GB or more `hr-matting`. On a remote worker the worker's reported GPU
memory decides. The run records the choice and the reason, and the cache key names the model.

Rushes never uses rembg's default model (non-commercial weights) and never generates, restores or relights any part of
a person (ADR 0010): a matte only decides where the person is.

## How a matte is judged

Two numbers come out of every matte, and both are computed by code on the frames, not by eye:

- **Stability**: the share of pixels whose alpha crosses 0.5 between two consecutive frames, over pairs where the
  picture itself barely changes (no scene cut, low activity). On a seated speaker a good matte flips well under 0.1 %
  of pixels a frame; the `matte_stability` gate allows 1 %. Frames with real motion are left out, since there the edge
  should move.
- **Halo**: in a thin band around the edge, how far the alpha's blend of the local inside and outside colours is from
  the picture the camera actually recorded. 0 means the matte reproduces the source edge exactly; a matte that reaches
  into the bright window behind someone scores higher. It compares engines on one clip and is the basis of bokeh's
  halo gates (the blurred composite may not be worse than the source's own blend). It is an average over the whole
  edge, so a wide fringe on one part of the outline moves it less than a still makes you expect.

The [matting benchmark](matting-benchmark.md) runs both measurements, plus speed and peak memory, for every engine
and backend on the public-domain benchmark clip. A piece without a face (a screen-only stretch) is skipped with a
reason rather than given an empty subject; the `matte_empty` gate catches a matte that lost the person anyway.

## What a matte cannot do (yet)

- **Moving cameras**: stability is only measured on still shots; a handheld camera gets the same filtering, but the
  gate cannot vouch for it.
- **Moving objects the person holds**: segmentation models decide what counts as "person"; a moving mug may still go
  either way. Cut-out overlays preserve stationary attached objects such as a desk microphone with
  `camoverlay.keep_foreground = "auto"`; bokeh's depth mode (`depth.engine = "depth/vda-small"`) keeps near objects
  sharp regardless.
- **Video-native matting** (models that track the person through the clip, such as MatAnyone 2) would remove the need
  for the temporal filter. Its code and weights are non-commercial, so it ships only as an opt-in plugin
  (`plugins/rushes-matanyone2`, `plugins.allow = ["matte/matanyone2"]`); the benchmark page has its row.

Reference: [stages/matte.md](../stages/matte.md); task-oriented: [how-to/background-blur.md](../how-to/background-blur.md).
