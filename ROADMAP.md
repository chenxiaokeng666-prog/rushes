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

## v0.3

- formats: podcast (diarization, speaker-driven camera switch), gameplay, vertical-first shorts, screen zoom, vlog
  stabilisation (details in PLAN.md).
- review loop: a minutes-fast low-res draft after the first pass, a review pack with decision ids, structured
  feedback (approve/reject/notes) that re-runs only the affected stages, and staged sign-off (cut -> look -> package)
  before the expensive final render; CLI/JSON first, optional local review page. Design note:
  [docs/design/review-loop.md](docs/design/review-loop.md).
- desktop app (exploration): a spike on a UI version of Rushes, built on the review loop: live progress, a draft
  player with decisions, before/after per stage, profile edits with instant draft feedback, and the user's own agent
  session (Claude Code first, provider-neutral) running inside it as one pane of glass. Local web UI plus Tauri is the
  leading shape; the engine stays headless and the CLI can do everything the UI does. Design note:
  [docs/design/desktop-app.md](docs/design/desktop-app.md).

## Needs the maintainer

- PyPI account owning `rushes` with 2FA and a trusted publisher (open decision 5): needed before the first PyPI release.
- A dedicated test YouTube channel and OAuth client for publishing integration tests (open decision 6): needed for v0.4.

## Later

- podcast: diarization (pyannote) and a speaker-driven camera switcher.
- gameplay: game/voice separation and a highlight scorer.
- music video: beat tracking (beat_this) and cut-to-beat.
- QA: VMAF against the mezzanine, lip-sync offset check.
- publish: TikTok, Instagram, LinkedIn, Vimeo publishers (draft/private by default).
- analytics: retention-to-edit learner that tunes profile defaults from real audience data.
