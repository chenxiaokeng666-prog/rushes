# music-sync

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## beat_this (CPJKU)

- **Tier:** core
- **Licence:** MIT (code and weights)
- **Pinned:** `1.1.0`  **Update source:** `pypi:beat-this`
- **Repo:** https://github.com/CPJKU/beat_this  **Home:** https://github.com/CPJKU/beat_this
- **Install:** `pip install beat-this`
- **Used by:** music-sync, motion  **Formats:** music-video, vlog, vertical, gameplay  **Hardware:** cpu, cuda, apple
- **Fallback:** librosa (ISC, 1.0.1) beat_track / onset_detect

Best open beat/downbeat tracker. madmom (models NC, last release 2018) and essentia (AGPL) excluded from core.

