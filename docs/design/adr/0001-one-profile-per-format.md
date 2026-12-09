# 0001: One profile file per format, layered, with the schema in code and a version number

## Status
Accepted (v0.1), amended by this record with `profile_version` and migrations.

## Date
2026-12-09

## Context
Creators make several **Formats** (talking head, tutorial, podcast, short) and polish each over months. Agents need one
place to change a **Format** without touching code. The maintainer's requirement: "very clear profiles... iterate on
and polish a very specific, singular file that's for that type of video." Formats share most defaults and a creator's
**Brand** is shared across all of them.

## Decision
- One TOML **Profile** per **Format**. Effective values come from the **Profile stack**: **Base profile** -> **Extends**
  chain -> the **Profile** -> **Brand** (only `brand_values.*`) -> hardware **Preset** -> `--set` **Overrides**.
  Platform specs are data read by gates, not part of the stack.
- Merge rule: tables merge per key; arrays and scalars replace. (A child that sets `retakes.filler_words` replaces the
  whole list; `profile explain` shows that.)
- `src/rushes/schema.py` is the single source of truth for keys; the JSON Schema and `docs/profile-reference.md` are
  generated from it and a test fails when they drift.
- New (planned, not implemented in v0.2; it lands with the first key rename): every profile file may carry
  `profile_version = N` (absent = 1). The loader migrates older files in memory with
  ordered, tested migration functions and warns; `rushes profile migrate <name>` rewrites the file and appends a
  `changelog` line. Keys are only added in minor releases; a rename ships as a migration plus one release of
  deprecation warnings (api-and-interface-design: prefer addition over modification; Hyrum's law).
- TOML stays the format (comments, human-editable, stdlib `tomllib` reader).

## Alternatives considered
- **YAML profiles**: more familiar to some, but implicit typing ("no" -> false) and indentation errors hurt agents and
  people editing by hand. Rejected.
- **Python profiles** (code as config): maximal power, but agents would edit code, which breaks "change data, never
  code", and validation and `explain` become impossible. Rejected.
- **One file per stage** (captions.toml, audio.toml ...): smaller files, but a **Format** would be spread over many
  files, which defeats the point. Rejected.
- **Deep-merging arrays**: surprising when a child wants fewer items. Rejected for replace-with-explain.

## Consequences
- `profile explain` and `profile diff` are first-class commands, not debugging aids.
- A profile written for Rushes 0.x keeps loading in 1.x through migrations; breaking renames are expensive and rare.
- Engine parameters join the same schema (ADR 0004), so plugin keys are validated and documented like core keys.
