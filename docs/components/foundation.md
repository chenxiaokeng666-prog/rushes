# foundation

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## FFmpeg

- **Tier:** core (flags: gpl)
- **Licence:** LGPL-2.1+ (GPL-2+ when built with x264/x265, as Debian does)
- **Pinned:** `7.1.6 (Debian 13 7:7.1.6-0+deb13u1)`  **Update source:** `debian:ffmpeg`
- **Repo:** https://git.ffmpeg.org/ffmpeg.git  **Home:** https://ffmpeg.org
- **Install:** `apt install ffmpeg   # or a static build with libvmaf when VMAF is wanted`
- **Used by:** ingest, cut, picture, captions, audio, render, qa, shorts  **Formats:** all  **Hardware:** cpu, vaapi, cuda, qsv, apple, vulkan
- **Fallback:** GStreamer 1.26 (gstreamer1.0-plugins-bad va elements)

Call as an external binary only (never link), which keeps the core permissive whatever the build. No libvmaf filter in the Debian build.

## typed-ffmpeg

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `v4.6.2`  **Update source:** `pypi:typed-ffmpeg`
- **Repo:** https://github.com/lucemia/typed-ffmpeg  **Home:** https://livefiredev.github.io/typed-ffmpeg/
- **Install:** `pip install typed-ffmpeg`
- **Used by:** render, picture, audio  **Formats:** all  **Hardware:** cpu, vaapi, cuda, qsv, apple
- **Fallback:** plain subprocess strings

Type-checked filter graphs; ffmpeg-python is stale. Last commit 2026-12-03.

## OpenTimelineIO

- **Tier:** core
- **Licence:** Apache-2.0
- **Pinned:** `v0.18.1`  **Update source:** `pypi:opentimelineio`
- **Repo:** https://github.com/AcademySoftwareFoundation/OpenTimelineIO  **Home:** https://opentimeline.io
- **Install:** `pip install opentimelineio`
- **Used by:** plan, export  **Formats:** all  **Hardware:** cpu
- **Fallback:** FCPXML via auto-editor export

ASWF project. The edit decision list exported as OTIO lets a human open any auto-edit in Resolve/Kdenlive/Premiere.

