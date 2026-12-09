# analytics

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## YouTube Analytics API + Reporting API (via google-api-python-client) + analytix

- **Tier:** core
- **Licence:** BSD-3-Clause (analytix)
- **Pinned:** `analytix 5.5.1`  **Update source:** `pypi:analytix`
- **Repo:** https://github.com/parafoxia/analytix  **Home:** https://developers.google.com/youtube/analytics
- **Install:** `pip install analytix sqlite-utils`
- **Used by:** analytics  **Formats:** all  **Hardware:** cpu
- **Fallback:** raw google-api-python-client reports.query

Retention curve = elapsedVideoTimeRatio x audienceWatchRatio/relativeRetentionPerformance (one video per call). Impressions + CTR only in Reporting API channel_reach_* reports (video_thumbnail_impressions_ctr). 48-72 h delay.

## Retention-to-transcript learner (home)

- **Tier:** core
- **Licence:** Apache-2.0 (part of Rushes, roadmap)
- **Pinned:** `n/a`  **Update source:** `none:rushes`
- **Repo:** (to build) rushes/learn
- **Install:** `part of Rushes`
- **Used by:** analytics, plan  **Formats:** all  **Hardware:** cpu
- **Fallback:** manual review

TRUE GAP. Map curve drops to output-time words via the EDL, tag the edit decision at that point (cut type, view, overlay, pause length), and accumulate per-profile stats that tune plan/cut defaults. No open project does this.

