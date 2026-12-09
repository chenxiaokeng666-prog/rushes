# 0010: Thumbnails from real frames, real cut-outs and HTML templates, checked by a feed-size scorecard; no generated faces

## Status
Proposed.

## Date
2026-12-09

## Context
Most open thumbnail tools and agent skills wrap generative image models, which invent or alter faces (a consent and
likeness risk for any creator) and are not reproducible. Relighting models (IC-Light) regenerate the subject's pixels.
No credible open click-through predictor exists (the best known, TubeCLIP, is CC BY-NC). The predecessor pipeline showed
that a deterministic scorecard (OCR at feed size, contrast behind glyphs, clutter, face share, timestamp corner clear)
catches unreadable designs.

## Decision
- **Pick** expressive, sharp, eyes-open real frames from the **Take** (face landmarks and blendshapes from MediaPipe,
  Apache-2.0; sharpness by Laplacian variance; pose calibrated relative to the take's median, not fixed constants).
- **Cut out** with the `matte` port on a still (BiRefNet portrait or HR-matting, explicit model), then edge choke,
  decontamination of light fringes only where the matte is translucent, optional rim light from the alpha.
- **Compose** with Rushes HTML templates rendered by the `thumbnail_render` port (ADR 0008): background, text, subject
  layer on top so text can sit behind the subject; per-letter occlusion limits (no letter more than 30 % hidden, the
  first letter never touched).
- **Score** every candidate at 1280x720, 320x180 and 168x94: every word OCR-readable at 320x180, WCAG contrast >= 4.5
  measured against the pixels behind the glyphs, <= `thumbnails.max_words` words (default 4), face height 20-55 % of the
  frame when a face is used, bottom-right timestamp corner clear, readable in greyscale, edge-density clutter under a
  threshold. Saliency is optional: OpenCV spectral residual in core; DeepGaze IIE only as a plugin (no licence found).
- **Never** generate, restore, relight or upscale a face. Real-ESRGAN may upscale screenshots and backgrounds only.
- Output: ranked candidates from different templates, a `thumbnails.json` scorecard, and a contact image. Choosing and
  A/B testing on the platform stay human.

## Alternatives considered
- **Generative thumbnails** (diffusion, image APIs): rejected for likeness, consent and reproducibility.
- **A learned CTR model**: none credible and permissively licensed. Rejected; the scorecard is honest about what it
  measures.
- **PIL compositing** (v0.1): kept as the no-browser fallback for plain frame + text.

## Consequences
- The scorecard is a deep module with a small interface (image + spec -> scores), tested with synthetic images.
- Thumbnail quality depends on good source frames; docs say how to record a few expressive takes.
