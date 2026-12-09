"""Thumbnails from real frames (DESIGN 10.17, ADR 0010).

- `pick`: which frames of the take (eye contact relative to the take's median pose, face size, sharpness).
- `cutout`: the subject of one frame as RGBA through the ``matte`` port (one still), choked and decontaminated at
  translucent edges only; `cutout.upscale` is the only resize-up path and refuses any picture with a face.
- `layout`: the geometry of a template (where the frame, the panel, the callout card, the text and the subject go),
  shared by every ``thumbnails`` render engine, plus the text-behind-subject occlusion rules.
- `score`: the feed-size scorecard.

Faces are never generated, restored, relit or upscaled (ADR 0010).
"""
