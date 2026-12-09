# ingest

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## ffprobe start_time offsets + ffmpeg axcorrelate

- **Tier:** core
- **Licence:** LGPL/GPL (subprocess)
- **Pinned:** `7.1.6`  **Update source:** `debian:ffmpeg`
- **Repo:** https://git.ffmpeg.org/ffmpeg.git  **Home:** https://ffmpeg.org/ffmpeg-filters.html#axcorrelate
- **Install:** `apt install ffmpeg`
- **Used by:** ingest  **Formats:** all  **Hardware:** cpu
- **Fallback:** audalign

Same-clock OBS files need no correlation; separate devices do.

## audalign

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `1.3.2`  **Update source:** `pypi:audalign`
- **Repo:** https://github.com/benfmiller/audalign  **Home:** https://github.com/benfmiller/audalign
- **Install:** `pip install audalign`
- **Used by:** ingest  **Formats:** podcast, vlog, talking-head, music-video  **Hardware:** cpu
- **Fallback:** syncstart (MIT, PyPI syncstart 1.1.1, CLI `syncstart a b -q`)

First release 2021, 30 releases, last 2026-11-11. ad.align / fine_align / target_align (Python API, no CLI). Handles clap or correlation and drift.

