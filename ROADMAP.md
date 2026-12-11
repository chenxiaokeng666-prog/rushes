# Roadmap

The detailed design and the phased plan (v0.2 visual quality, v0.3 formats, v0.4 publishing and analytics, v1.0
launch) are in [docs/design/DESIGN.md](docs/design/DESIGN.md) and [docs/design/PLAN.md](docs/design/PLAN.md). This page
is the short summary.

Rushes is pre-alpha. Every 0.x minor release may break the CLI, profiles or output layout. 1.0 comes only once the
pipeline is stable and proven on real videos; there is no date for it.

The plan with every task and its acceptance test is [docs/design/PLAN.md](docs/design/PLAN.md); this page tracks
what has shipped and what is next. Released versions and their changes: [CHANGELOG.md](CHANGELOG.md).

## v0.1 (shipped)

The whole pipeline end to end on CPU: ingest, transcribe, retakes, plan, cut, safety scan, picture, audio, captions,
render, qa, package, thumbnails, shorts, and private-by-default YouTube publishing. Stages marked **simple** in the
README and the stage pages work with a basic implementation.

## v0.2: foundations and visual quality (shipped)

- Foundations: the versioned JSON envelope and `rushes contract`, engine ports with backend probing and CPU fallback,
  per-piece range cache, hardware plan in `rushes doctor`, model store with hashes, pinned Node tools, remote GPU
  workers over the LAN, `rushes bench`, `rushes review`.
- Picture: BiRefNet and MediaPipe mattes with a temporal filter, skin evening (never generative), background blur
  with an optional depth model, camera overlay for screen formats, HyperFrames motion graphics, captions placed clear
  of faces and overlays, on-screen secret redaction, thumbnail cut-outs with feed-size scorecards.
- Sound: the voice chain (de-plosive, expander, de-esser, compression, loudness) with crest, limiter and A/V offset
  gates.

Not in v0.2, moved on: auto-zoom for screen recordings (v0.3 T9), subject-tracking reframe for shorts (v0.3 T8),
Presidio PII (v0.3 T13), audalign drift (v0.3 T0), WhisperX alignment (v0.3 T1), the MatAnyone 2 plugin (decided: ships
as a separate opt-in package after 0.2.0), `profile_version` and migrations (with the first key rename).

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
- QA: VMAF against the composed picture (today informational, against the mezzanine), lip-sync offset check.
- publish: TikTok, Instagram, LinkedIn, Vimeo publishers (draft/private by default).
- analytics: retention-to-edit learner that tunes profile defaults from real audience data.
