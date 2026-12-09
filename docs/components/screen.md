# screen

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## Screen-Studio-Effects (zoom spring + cursor interpolation math)

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `HEAD 2026-03-14 (no releases)`  **Update source:** `github-commits:pythonlearner1025/Screen-Studio-Effects`
- **Repo:** https://github.com/pythonlearner1025/Screen-Studio-Effects  **Home:** https://github.com/pythonlearner1025/Screen-Studio-Effects
- **Install:** `vendor the TS/Rust math with notice`
- **Used by:** screen  **Formats:** screen-tutorial, product-demo, gameplay  **Hardware:** cpu
- **Fallback:** Cap zoom_spring.rs as reference only (AGPL)

Tiny project; vendor, don't depend. Constants ported from Cap.

## OpenScreen (maintained fork)

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `track HEAD (siddharthvaddem/openscreen v1.5.0 is archived)`  **Update source:** `github:getopenscreen/openscreen`
- **Repo:** https://github.com/getopenscreen/openscreen  **Home:** https://github.com/getopenscreen/openscreen
- **Install:** `npm / release binary`
- **Used by:** capture  **Formats:** screen-tutorial, product-demo  **Hardware:** cpu
- **Fallback:** OBS + the Rushes input logger

Headless `openscreen export x.openscreen -o out.mp4 --json`. Linux records cursor position only, no clicks. Importing an arbitrary existing recording is not documented.

## Cap

- **Tier:** reference (flags: agpl)
- **Licence:** AGPL-3.0 (cap-camera* and scap-* crates MIT)
- **Pinned:** `cap-v0.6.3`  **Update source:** `github:CapSoftware/Cap`
- **Repo:** https://github.com/CapSoftware/Cap  **Home:** https://cap.so
- **Install:** `n/a`
- **Used by:** screen  **Formats:** screen-tutorial, product-demo  **Hardware:** cpu
- **Fallback:** n/a

Mature (2023, 194 authors) Screen-Studio-style recorder; GUI app, not headless for existing footage. Read crates/rendering/src/zoom_spring.rs for the algorithm, never copy. Recordly (AGPL) and Screenity (GPL, Chrome extension) same verdict.

## Input event logger (home)

- **Tier:** core
- **Licence:** Apache-2.0 (part of Rushes, roadmap)
- **Pinned:** `n/a`  **Update source:** `none:rushes`
- **Repo:** (to build) rushes/inputlog
- **Install:** `part of Rushes (pynput on Windows/macOS, python-evdev / libinput on Linux)`
- **Used by:** capture, screen  **Formats:** screen-tutorial, product-demo, gameplay  **Hardware:** cpu
- **Fallback:** OCR + frame-difference activity (rushes analysis)

TRUE GAP. No mature tool takes cursor/click logs + an existing video and emits a zoom path. Writes JSONL {t, x, y, button} against the recorder's start time.

