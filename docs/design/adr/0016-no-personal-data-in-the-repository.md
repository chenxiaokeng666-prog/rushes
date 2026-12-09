# 0016: Nothing personal in the repository; private use lives in a separate overlay

## Status
Accepted (v0.1).

## Date
2026-12-09

## Context
Rushes grew out of one creator's private pipeline and is meant to be general and public. The maintainer's requirement:
nothing in the repository refers to any individual (no names, channels, sites, faces, voices, fonts, hostnames, paths,
calibration numbers tuned to one person). Ported code carries tuned constants (a beard prior, pose and iris constants,
an EQ curve, a grade string), private fonts and paths.

## Decision
- Repository content is neutral. A person's profiles, **Brand**, fonts, word lists and calibration live in their own
  private folder that uses Rushes through `--profile-path` / `RUSHES_PROFILE_PATH` and `brand = "..."`.
- Every ported algorithm is generalised before it lands: person-tuned constants become profile keys with neutral
  defaults or are computed from the **Take** (relative to its own median), and the source comment says so.
- `scripts/scrub_check.sh` runs in CI and pre-commit; private patterns can be added locally through
  `$RUSHES_SCRUB_EXTRA` without committing them. Media in the repository is CC0 or public domain with a MANIFEST.md,
  and media metadata tags are checked.
- Demos use public-domain footage or footage of no identifiable person.

## Alternatives considered
- **Ship the original creator's profile as an example**: concrete, but violates the requirement and ages badly.
  Rejected.

## Consequences
- Some defaults are less tuned than the private originals; the matte and audio benchmark reports document how to tune.
