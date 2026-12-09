# Roadmap

The detailed design and the phased plan (v0.2 visual quality, v0.3 formats, v0.4 publishing and analytics, v1.0
launch) are in [docs/design/DESIGN.md](docs/design/DESIGN.md) and [docs/design/PLAN.md](docs/design/PLAN.md). This page
is the short summary.

v0.1 runs end to end on CPU. Stages marked **simple** work today with a basic implementation; the stronger pick from
the component registry is next.

## v0.2

- picture: background blur with a BiRefNet matte (via rembg, explicit MIT model, never the non-commercial default) plus
  a temporal alpha filter; deterministic skin evening (frequency separation, no generative models).
- screen recordings: auto-zoom from speech + OCR targets, spring camera with dead zone; optional cursor/click log.
- shorts: subject-tracking reframe (MediaPipe / RF-DETR Apache sizes, One-Euro smoothing).
- thumbnails: subject cut-out and HTML templates rendered headless; feed-size OCR in the scorecard.
- motion graphics: HyperFrames overlay layers (lower thirds, link cards, end cards) rendered as alpha and composited by ffmpeg.
- scan: Presidio PII on transcript and OCR text.
- ingest: multi-device drift check (audalign).
- transcribe: WhisperX alignment, Parakeet via onnx-asr for fast CPU ASR.

## Later

- podcast: diarization (pyannote) and a speaker-driven camera switcher.
- gameplay: game/voice separation and a highlight scorer.
- music video: beat tracking (beat_this) and cut-to-beat.
- QA: VMAF against the mezzanine, lip-sync offset check.
- publish: TikTok, Instagram, LinkedIn, Vimeo publishers (draft/private by default).
- analytics: retention-to-edit learner that tunes profile defaults from real audience data.
