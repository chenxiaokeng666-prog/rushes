# multicam

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## Speaker-driven camera switcher (home)

- **Tier:** core
- **Licence:** Apache-2.0 (part of Rushes, roadmap)
- **Pinned:** `n/a`  **Update source:** `none:rushes`
- **Repo:** (to build) rushes/multicam
- **Install:** `part of Rushes`
- **Used by:** multicam  **Formats:** podcast  **Hardware:** cpu
- **Fallback:** active-speaker models LR-ASD / Light-ASD / TalkNet-ASD (MIT code, weights unlicensed, research-grade) as optional

TRUE GAP. AutoPod/Descript are paid; podcli is AGPL; podomatic is a README. Diarization segments + min shot length + reaction/wide-shot rules -> EDL/OTIO.

