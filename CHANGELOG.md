# Changelog

All notable changes are listed here. The format follows Keep a Changelog; versions follow SemVer.

## [Unreleased]

- Cache: stage keys now cover imported `rushes.*` modules, engine and tool fingerprints; rushes are hashed in full (memoised in `_rushes/hashes.json`); writes are atomic; a run holds `.lock` (second run exits 5, `locked`); older run folders re-run every stage with a note.
- Engines: typed ports per stage family with one manifest shape, in-process / subprocess (JSON lines on stdio) / fake adapters, a licence gate (non-permissive engines only out of process and only when named in the new `plugins.allow` key), backend probing with recorded CPU fallback on `unavailable`/`oom`, `<family>.params.*` merged into the profile schema (checked against the selected engine's own schema; plugin families may add `engine`/`params` sections), every engine a stage used recorded in `state.json`, and `engine_contract` for engine authors.
- CLI: every `--json` output is one versioned envelope (`rushes_json: 1`; v0.1 shapes under `data`), closed error kinds with an actionable `fix`, fixed exit codes (publish refused is now 4, missing ffmpeg 127, profile errors 2), and `rushes contract --json`.
- Tooling: dev tools moved to a `dev` dependency group (with Hypothesis and ty), `ruff format`, prek hooks, Dependabot, CI actions pinned to commit SHAs with least-privilege permissions.
- Docs: design document, phased plan to v1.0, glossary and 16 architecture decision records in `docs/design/`.

## [0.1.0] - unreleased

First public preview.

- CLI: `run`, `status`, `stages`, `profile list|show|explain|diff|validate|new|schema`, `doctor`, `deps check|bump|docs`,
  `publish`.
- Profiles: one TOML file per video type with `extends`, brand files, platform and hardware layers, JSON-schema
  validation with did-you-mean, provenance (`explain`), per-stage cache keyed on the profile keys each stage reads.
- Built-in profiles: talking-head, screen-tutorial, vlog, short-vertical, podcast-2cam (stub), gameplay (stub).
- Stages: ingest, transcribe, retakes, plan, cut, scan, picture, audio, captions, render, qa, package, thumbnails, shorts.
- Hardware: CPU baseline; NVIDIA, AMD, Intel and Apple encoders probed live with automatic CPU fallback.
- YouTube publisher: private by default, privacy always explicit and read back, public needs `--confirm-public`.
- Component registry (88 entries) with an update tracker and a nightly bump-and-test workflow.
- Vendored agent skills: auto-editor, HyperFrames (core), video-use rules + timeline view, packaging doctrine.
- CC0 sample take and an end-to-end test.
