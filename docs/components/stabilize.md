# stabilize

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## vid.stab (ffmpeg vidstab filters)

- **Tier:** core (flags: gpl)
- **Licence:** GPL-2+ (inside GPL ffmpeg builds; called as subprocess)
- **Pinned:** `v1.1.2 (via ffmpeg)`  **Update source:** `debian:libvidstab1.1`
- **Repo:** https://github.com/georgmartius/vid.stab  **Home:** https://github.com/georgmartius/vid.stab
- **Install:** `apt install ffmpeg`
- **Used by:** stabilize  **Formats:** vlog, music-video  **Hardware:** cpu
- **Fallback:** ffmpeg deshake; Gyroflow plugin for gyro data

Two-pass vidstabdetect/vidstabtransform. Used through the ffmpeg binary, so the core stays permissive.

