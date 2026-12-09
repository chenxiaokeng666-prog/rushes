# 0015: One component registry; nightly bump PRs gated on golden takes, with a cooldown and a licence re-check

## Status
Accepted (v0.1), extended.

## Date
2026-12-09

## Context
Rushes stands on about 90 third-party **Components** that release often (HyperFrames about 3.5 releases a day on 0.x,
auto-editor rewritten in Nim, yt-dlp weekly). The maintainer wants "easy updates to each tool's latest release". Fresh
releases are occasionally hijacked; licences change on version bumps (Remotion 5.0); the v0.1 nightly job only
re-installs Python packages, so a bumped binary or npm pin is not actually exercised.

## Decision
- `components/registry.yaml` is the single list: id, stage, licence, **Licence tier**, flags, **Pin**, update source,
  install, hardware, used_by, fallback. Docs are generated from it.
- The nightly job: check every source (git tags without API quota, PyPI, npm, Debian), bump only components that are
  `auto_bump: true` **and** whose new release is at least 7 days old (cooldown), re-read the LICENSE file at the new tag
  and refuse the bump if it changed, install the bumped component *of every kind* in the CI image (pip, npm into the
  pinned folder, release binaries), run the **Golden takes** through every gate plus pixel and audio comparisons
  against recorded results, then open one PR per component (or one grouped PR for patch releases) with the release
  notes link and the comparison summary.
- Components with `auto_bump: false` (plugins, models, anything behind gated downloads) get an issue, not a PR.
- `rushes deps check` gives users the same report locally.
- A registry test fails CI if a core-tier component carries a plugin-tier licence flag, or a stage default names a
  plugin-tier component.

## Alternatives considered
- **Dependabot/Renovate alone**: handles Python and Actions, not binaries, models or registry docs. Used alongside, not
  instead.
- **Unpinned latest**: what the skills of several agent editors do; rejected as supply-chain exposure.

## Consequences
- The bot opens PRs as the GitHub Actions bot with no AI attribution; a maintainer reviews and merges.
- Golden takes must be small enough for free CI (under 2 minutes end to end on CPU).
