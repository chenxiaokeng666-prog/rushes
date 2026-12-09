# Changelog

All notable changes are listed here. The format follows Keep a Changelog; versions follow SemVer.

## [Unreleased]

- Hardware: memory-aware workers (`workers_for` = clamp(floor(max_memory_gb / mem_gb), 1, cpu_count); new profile key `hardware.max_memory_gb`, 0 = 60 % of RAM), `ort_session` (ONNX Runtime with the CPU memory arena disabled, backends mapped to execution providers, unavailable ones dropped, CPU last), and `rushes doctor` prints a per-stage plan (engine, backend, workers) with warnings such as matte/birefnet on CPU and "implemented, untested" for GPU paths no runner has confirmed (`--json`: `data.stage_plan`, warnings in the envelope).
- Range cache: `unit = "range"` engines (matte, depth, ...) are run per piece through a content-addressed cache in the user cache folder (`range/<engine>/<key>`), keyed by full rush hash, source frame range, engine fingerprint for the backend class actually used, params and padding; requests are padded by the engine's `overlap_s` and results trimmed to exactly `f1 - f0` frames, so editing one sentence re-runs only the changed piece; new profile key `cache.range_max_gb` (default 20) caps it, least-recently-used first by a recorded last-use time; `rushes cache info|gc [--max-gb N]` (JSON envelope under `--json`); engine scratch folders are removed after a fallback and after a range result is stored.
- Artifacts: every JSON a run writes carries `"schema": "rushes.<name>/<n>"` and has a JSON Schema in `data/schema/artifacts/`; `rushes.artifacts.write_artifact`/`read_artifact` stamp, validate (`RUSHES_VALIDATE_ARTIFACTS=1`, on in CI), write atomically and migrate; list-shaped artifacts (words, sentences, flags, shorts, thumbnails...) are stored as `{schema, <key>: payload}`; old run folders without `schema` are read as is; `edits.json` v1 is migrated to the v2 shape on read and never rewritten; `state.json` schema is now `rushes.state/2`.
- Timeline: new `rushes.timeline` (frame-exact `Piece`s with output-rate frame indices `f0`/`f1` that always sum to the runtime, take/output time mapping, words kept when at least half inside a kept piece, so a straddling word is no longer dropped and a mostly-cut word never leaks into captions); `edl.json` is `rushes.edl/2` with `rush`, `f0`, `f1` per piece and `out_fps` (v0.1 fields kept) and a JSON Schema; ingest flags variable-frame-rate sources with a warning (conformed to CFR at the average rate at first decode).
- Cache: stage keys now cover imported `rushes.*` modules, engine and tool fingerprints; rushes are hashed in full (memoised in `_rushes/hashes.json`); writes are atomic; a run holds `.lock` (second run exits 5, `locked`); older run folders re-run every stage with a note.
- Engines: typed ports per stage family with one manifest shape, in-process / subprocess (JSON lines on stdio) / fake adapters, a licence gate (non-permissive engines only out of process and only when named in the new `plugins.allow` key), backend probing with recorded CPU fallback on `unavailable`/`oom`, `<family>.params.*` merged into the profile schema (checked against the selected engine's own schema; plugin families may add `engine`/`params` sections), every engine a stage used recorded in `state.json`, and `engine_contract` for engine authors.
- CLI: every `--json` output is one versioned envelope (`rushes_json: 1`; v0.1 shapes under `data`), closed error kinds with an actionable `fix`, fixed exit codes (publish refused is now 4, missing ffmpeg 127, profile errors 2), and `rushes contract --json`.
- Tooling: dev tools moved to a `dev` dependency group (with Hypothesis and ty), `ruff format`, prek hooks, Dependabot, CI actions pinned to commit SHAs with least-privilege permissions.
- Render: the master is cut by frame index on a stream conformed to the exact output rate (`media.cfr_filter` is now rational, e.g. `fps=30000/1001`), so it has exactly `sum(f1 - f0) = round(runtime x fps)` frames (the time-based select lost frames at 29.97 fps: 870 of 874 on the sample take re-timed to 29.97), checked by render and by a new `frame_count` QA gate; new window path (`rushes.render`): when a mezzanine stage is enabled (the last enabled of `pipeline.MEZZANINE_STAGES` writes `work/mezz/<piece>.mkv`) or overlays are registered in `work/overlays.json`, the output is split into windows where the active overlay set changes, overlays are PTS-shifted to their start, captions burned last, windows written as lossless FFV1 and stream-copied together with explicit durations, then encoded once for delivery (GPU encoder with CPU fallback); new profile keys `render.mezzanine` (`ffv1` | `prores`) and `render.keep_mezzanine`; shorts cut by frame index too; cut drops pieces with zero output frames; `rushes publish` refuses a failed master with `gate_failed` (exit 1).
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
