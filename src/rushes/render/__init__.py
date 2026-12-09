"""Render: the master from the kept pieces (ADR 0006, DESIGN 10.15).

Two paths, both frame-exact (a piece of ``f1 - f0`` frames is cut by frame index on the CFR-conformed stream):

- **fast path** (``fastpath``): no mezzanine stage and no overlays; the v0.1 single ffmpeg pass.
- **window path** (``windows`` + ``compose``): per-piece mezzanine (or source) reads with the picture plan, the output
  split into windows wherever the set of active overlays changes, each window composited with only its own overlays
  (PTS-shifted to the window start) and captions burned last, written as lossless FFV1, stream-copied together with
  explicit durations, then encoded once for delivery with the audio muxed in.
"""

from __future__ import annotations
