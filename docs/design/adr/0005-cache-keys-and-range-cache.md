# 0005: Cache keys include engine fingerprints and full source hashes; heavy picture work is cached per piece

## Status
Proposed. Amends the v0.1 cache described in `docs/architecture.md`. Extended by the take-level stage store
([0020](0020-stage-graph-and-placement.md), addendum).

## Date
2026-12-09

## Context
v0.1 keys a **Stage** on its own module source plus `util.py`, the profile values it declared, and a fingerprint of its
input files made of size plus the first and last MiB. Three gaps appear once picture engines arrive:
1. Code a stage imports (shared helpers, an engine adapter) and external tool versions (ffmpeg, model weights) are not
   in the key, so an engine upgrade can silently reuse stale output.
2. Size plus head/tail can miss a same-size re-export of a **Rush** edited in the middle.
3. A matte or bokeh pass costs minutes per minute of 4K footage. Changing one cut in the **Edits file** would redo the
   whole pass, although only one **Piece** changed.

## Decision
- **Stage key** = hash of: stage name and `version`; the source of the stage module *and every `rushes.*` module it
  imports* (computed once per process from the import graph); the resolved **Engine** manifest id, version and weights
  hash (ADR 0004); the external tool fingerprint the engine reports (for example `ffmpeg -version` first line); the
  profile subset it declared; the input fingerprints.
- **Input fingerprint**: Rushes in the **Take** are hashed in full once with BLAKE2b (stdlib) and memoised in
  `<run folder>/../hashes.json` by (path, size, mtime_ns, inode); intermediate artifacts keep the cheap
  size + head/tail fingerprint because Rushes wrote them and they change only through a stage.
  Amended (v0.2 fix wave): an artifact is keyed by its producer's recorded stage key (`state.json` `files`: stage,
  key, size and mtime), which catches a same-size rewrite in the middle of a large file; a file changed since its
  producer wrote it falls back to the size + head/tail key.
- **Range cache** for `unit = "range"` engines: results are stored content-addressed under
  `~/.cache/rushes/range/<engine>/<key>.<ext>`, keyed by (rush hash, start frame, end frame, engine fingerprint,
  params). The stage asks for the **Pieces** of the **Edit decision list** (plus `overlap_s` handles) and only missing
  ranges run. `rushes cache gc --max-gb N` prunes least-recently-used entries; the default cap is 20 GB.
- Outputs are written to a temporary name and renamed into place, so a crash never leaves a file that looks complete.
- A run holds a lock file in the **Run folder**; a second run on the same folder exits with a clear error.

## Alternatives considered
- **Hash only declared files and trust stage authors to bump `version`**: simplest, but relies on discipline; the v0.1
  experience (and Hyrum's law) says it will be forgotten. Rejected.
- **Content-addressed store for every artifact** (Bazel style): elegant, but large media duplicates fast and the
  **Run folder** stops being browsable. Rejected for all but range engines.
- **mtime-only freshness** (the private predecessor's `cam_src()` rule): cheap but fooled by copies and clock skew.
  Rejected.

## Consequences
- First run on a large **Take** pays one full read for hashing (about disk speed; seconds per GB).
- Editing a cut re-mattes only new ranges; editing a caption key never touches picture engines.
- Property-based tests own the cache invariants (same inputs -> same key; any declared input change -> new key).
