# 0004: Engines behind one port per stage family, with a JSON-over-stdio plugin protocol

## Status
Proposed.

## Date
2026-12-09

## Context
In v0.1 a **Stage** picks its tool with an `engine` enum and an if/else in the stage module. v0.2 adds families with
several real engines on different licences and hardware (matte: BiRefNet in process, SAM 3 + MatAnyone 2 out of
process; transcribe: whisper.cpp binary, faster-whisper library, sidecar). The interface was designed three ways in
parallel (codebase-design "design it twice"): (A) a minimal single `Engine` protocol with `Job`/`Result` JSON,
(B) a fully data-driven capability/artifact-type registry, (C) typed ports per family with in-process, subprocess and
fake adapters.

## Decision
A hybrid of A and C:
- **One port per stage family** (`matte`, `transcribe`, `depth`, `graphics`, `thumbnail_render`, ...): a frozen typed
  request, a typed result, and `run(req, ctx) -> result`. Stages call only `engines.select(family, profile)` and
  `run_cached(req)`. Families are rare; engines are common, so the engine author's case is the easy one: a decorator on
  a function plus a params schema.
- **One manifest shape** for every engine: `id`, `family`, `version`, `licence` (SPDX), `isolation`
  (`inproc` | `subprocess`), `backends` (preference order), `params_schema` (JSON Schema, merged into the profile
  schema under `<family>.params.*`), `weights` (hashed), `unit` (`whole` | `range`) and `overlap_s` for range engines
  that need temporal context.
- **Adapters:** in-process (permissive licences only; the loader refuses `inproc` for any non-permissive SPDX id),
  subprocess (an executable named `rushes-engine-<id>` speaking newline-delimited JSON on stdio: `manifest`, `probe`,
  `run`, `progress`, `result`; bulk data passed as file paths in a scratch folder; protocol versioned), and a CLI shim
  (argv template + output parser, for bare binaries such as whisper.cpp). A container is just a subprocess shim.
- **Fakes and a contract suite:** every family ships a deterministic fake engine and `rushes.testing.engine_contract`,
  which every adapter (and third-party engines) must pass on CPU without weights.
- **Errors** are typed: `unavailable` (try next backend, then next engine, CPU last), `oom` (retry once with a smaller
  range or backend), `bad_input` and `failed` (stage fails, no silent fallback), `protocol` (treated as failed).
- Discovery: Python entry points `rushes.engines`, plus `rushes-engine-*` on PATH, plus `~/.config/rushes/engines/`.
- A multi-model pipeline (SAM 3 mask -> MatAnyone 2) is one composite engine; ports do not chain engines.

## Alternatives considered
- **(B) capability registry**: maximal flexibility, but stringly typed, open-ended range stitching and ordering by
  constraint; depth drops where flexibility peaks. Rejected for core; its JSON-manifest-file discovery is kept.
- **Keep if/else in stage modules**: fine for two engines, but cannot enforce licence isolation or cache engine
  versions. Rejected.
- **pydantic models for params**: nice ergonomics, but v0.1 already has a JSON-Schema single source of truth and a
  lighter dependency set. Rejected; params are JSON Schema dicts.

## Consequences
- Simple stages (cut, qa) stay plain `@stage` functions; only engine-bearing stages use ports.
- Range engines must declare `overlap_s`; the core pads and trims, which leaks a little temporal detail into the port
  (accepted).
- Third parties can ship engines as PyPI packages, npm packages or containers without core changes.
