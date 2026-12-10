# 0018: Reproducible examples fetched by hash, compared by tolerance, and a showcase built from stage outputs

## Status
Proposed

## Date
2026-12-09

## Context
The README shows one example video, an interview edited from about ten minutes of free public raw footage with a
screen B-roll. A video that only says "Rushes made this" proves little. Readers should be able to re-make each example on
their own machine and see why every edit happened. Three constraints shape this:

- Raw footage is large (gigabytes per example) and must never be committed to git (ADR 0016, repository size).
- Licences differ per source: public domain, CC BY, CC BY-SA. Attribution must travel with the example.
- Rushes output is not bit-exact across machines: encoders, CPU vs GPU engines, model versions and an optional local
  LLM tier all vary. A byte compare would fail for every user.

A "before/after" reel is also the clearest way to show what each stage does. Cut by hand, it would be a one-off that
users cannot make of their own take.

## Decision
- **One folder per example**, `examples/<slug>/`:
  - `profile.toml`, commented: the profile the example was made with;
  - `media.toml`: each raw file's official URL, an optional mirror (a release asset of this repository), its size and
    its sha256;
  - `SOURCE.md`: licence, attribution line, source URL and hashes;
  - `expected/`: the outputs to compare against, all small text files: `edits.json`, the decision log (A2/A6 events,
    reasons included), chapters and a `qa.json` summary;
  - `README.md`: the exact commands, plus a readable account of every cut, move, caption and audio step and why,
    generated from the decision log and then lightly edited.
- **Fetch by hash:** `rushes examples fetch <slug>` downloads to the user's cache, never into the repository. It tries
  the official URL first, then the mirror, and verifies size and sha256 before an atomic rename. A hash mismatch is an
  error, never a warning. `rushes examples list` shows the examples with their licences.
- **Compare by tolerance:** `rushes examples check <slug> <run>` (also offered by `rushes doctor` when a run folder of
  a known example is given) compares a user's run with `expected/` using tolerances, not bytes:
  - cut boundaries within 2 frames;
  - kept-word overlap of at least 98 %;
  - every qa gate passing;
  - loudness within 0.5 LU;
  - same decision ids for deterministic stages.

  Text from a model tier (titles, chapter names) is reported, never failed. The result is a per-stage table: match,
  close (with the delta) or differs (with the likely cause, such as engine or model version).
- **Showcase from stage outputs:** `rushes showcase <run>` builds a 60-90 s build-up reel from the run's artefacts,
  never from hand edits:
  - It starts on the raw take (unedited picture and sound), then adds one layer at a time: cuts and fillers removed,
    audio mastered, captions, zooms and punch-ins, matte/blur or cut-out, graphics, soundscape, and finally the
    finished master.
  - Each step gets a small label and a short transition.
  - Each layer is a re-render of the same short windows with the stages up to that layer switched on. It uses the
    normal render path with stage toggles, so the range cache (ADR 0005) serves most of the work.
  - Window choice is deterministic: the windows where each layer changes the most, such as dense cuts, a move or a
    caption-heavy stretch.
  - Showcase works on any user's take, examples included.
- **Publishing** goes through `rushes publish` (ADR 0013): private or unlisted by default, and only after the maintainer
  has reviewed the full edit and the reel. The README embeds the published videos with the attribution line from
  `SOURCE.md`.
- **CI** never downloads the real media. It runs fetch against a local fake server (good hash, bad hash, mirror
  fallback), `check` against recorded runs, and `showcase` on the synthetic sample take.

## Alternatives considered
- **Commit the media with Git LFS:** simple for users, but it bloats clones and runs into LFS bandwidth limits.
  Rejected.
- **Byte-exact expected outputs:** fail on every machine but the one that made them. Rejected.
- **Hand-cut before/after videos:** prettier once, but not reproducible, and users cannot make their own. Rejected.
- **Only link to the source footage:** no hash, so the example silently changes when the source does. Rejected.

## Consequences
- Each example needs a licence check and attribution before it ships. The mirror is used only where the licence allows
  redistribution.
- `expected/` must be regenerated when a deliberate behaviour change moves the outputs. The regeneration is reviewed
  like a golden-file update (ADR 0015).
- The decision log becomes user-facing documentation, so reasons must stay readable.
- Showcase depends on stage toggles that render consistently. Any stage that cannot be switched off independently is
  shown merged with its neighbour, and the label says so.
