# 0003: Apache-2.0 core; copyleft, source-available and non-commercial parts only as out-of-process plugins

## Status
Accepted (v0.1), made enforceable by ADR 0004.

## Date
2026-12-09

## Context
The quality leaders in several stages are academic or copyleft releases: MatAnyone 2 (S-Lab 1.0, non-commercial),
CrisperWhisper weights (non-commercial), RVM (GPL-3.0), Video Depth Anything Base/Large (CC-BY-NC), DeepGaze (no licence
found), Gyroflow (GPL-3.0). Rushes must be safe for anyone, including commercial creators, to install and use by
default, and the maintainer asked for a permissive project with non-permissive parts only as flagged opt-ins.

## Decision
- Rushes is Apache-2.0 (patent grant; the open-sourcing skill's permissive default).
- Every **Component** has a **Licence tier** in `components/registry.yaml`: core, plugin, reference, exclude.
- Core dependencies are MIT/BSD/Apache/ISC/Unlicense/CC0/HPND/OFL (fonts). LGPL/GPL *programs* such as FFmpeg may be
  called as separate executables, never linked or imported.
- Plugin-tier code and weights are never vendored, never downloaded by core, never a default, and run **out of
  process** behind the engine protocol (ADR 0004). A profile must name them in `plugins.allow = [...]`; the run's
  **Decision** files and `out/qa.json` record every plugin used and its licence, so a creator sees "this master used a
  non-commercial model" before publishing.
- Model weights are judged separately from code (a MIT repository with NC weights is NC).
- Vendored agent skills keep their own LICENSE and UPSTREAM.md. CC-BY-SA text (e.g. some installed skills) is not
  copied into the repository; only cited.

## Alternatives considered
- **GPL core** (would allow RVM, VidStab in-process): shrinks who can embed Rushes; rejected.
- **Permissive-only, no plugins**: forces visibly worse quality on users who are fine with NC terms (hobbyists);
  rejected.
- **In-process optional imports of GPL libraries**: legally murky for a permissive distribution; rejected.

## Consequences
- A subprocess boundary costs some speed (frames pass as files). Accepted.
- The registry is load-bearing and checked in CI (a core-tier component with a plugin-tier licence fails).
