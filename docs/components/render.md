# render

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## Hardware encoder auto-select (ffmpeg)

- **Tier:** core
- **Licence:** LGPL/GPL (subprocess)
- **Pinned:** `7.1.6`  **Update source:** `debian:ffmpeg`
- **Repo:** https://git.ffmpeg.org/ffmpeg.git  **Home:** https://support.google.com/youtube/answer/1722171
- **Install:** `apt install ffmpeg mesa-va-drivers`
- **Used by:** render  **Formats:** all  **Hardware:** vaapi, cuda, qsv, apple, cpu
- **Fallback:** libx264 / libsvtav1 on CPU

Profiles: amd-linux = hevc_vaapi/av1_vaapi (e.g. Radeon 780M/890M list AV1 EncSlice); nvidia = *_nvenc; intel = *_qsv; apple = *_videotoolbox; cpu = libx264/libsvtav1. Upload masters at high bitrate (YouTube 4K30 SDR 35-45 Mbps H.264 reference; HEVC/AV1 accepted).

## SVT-AV1

- **Tier:** core
- **Licence:** BSD-3-Clause-Clear + AOM patent licence
- **Pinned:** `Debian 2.3.0 (upstream v4.3.0)`  **Update source:** `gitlab:AOMediaCodec/SVT-AV1`
- **Repo:** https://gitlab.com/AOMediaCodec/SVT-AV1  **Home:** https://gitlab.com/AOMediaCodec/SVT-AV1
- **Install:** `apt install libsvtav1enc2 (via ffmpeg libsvtav1)`
- **Used by:** render  **Formats:** all  **Hardware:** cpu
- **Fallback:** libx264

CPU-only profile's quality encoder.

