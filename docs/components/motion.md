# motion

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## HyperFrames

- **Tier:** core (flags: node22, telemetry)
- **Licence:** Apache-2.0
- **Pinned:** `v0.10.25`  **Update source:** `npm:hyperframes`
- **Repo:** https://github.com/heygen-com/hyperframes  **Home:** https://hyperframes.heygen.com
- **Install:** `npm i -D hyperframes   (Node >= 22.19)`
- **Used by:** motion, captions, thumbnail, intro  **Formats:** all  **Hardware:** cpu
- **Fallback:** Remotion (plugin), ffmpeg drawtext/overlay

HTML/CSS/GSAP seeked in headless Chrome + ffmpeg. ~450 blocks; Apache skills. Corporate open-core (HeyGen); media-use skill has PostHog telemetry and provider hooks: disable. Needs Node >= 22.19 (check with rushes doctor). Not yet benchmarked inside Rushes.

## Node.js (a private runtime for HyperFrames)

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `v22.23.5`  **Update source:** `manual:nodejs/node (the 22.x LTS line; https://nodejs.org/dist/index.json)`
- **Repo:** https://github.com/nodejs/node  **Home:** https://nodejs.org
- **Install:** `rushes tools install hyperframes --yes   (fetches the pinned build below only when no Node >= 22.19 is found)`
- **Used by:** motion, captions, thumbnail  **Formats:** all  **Hardware:** cpu
- **Fallback:** the system Node when it is 22.19 or newer; RUSHES_NODE names any other

HyperFrames needs Node >= 22.19 and Debian 13 ships Node 20, so `rushes tools install hyperframes` offers this pinned build, verified against the sha256 above and unpacked into the user data folder (~/.local/share/rushes/node/<version>). RUSHES_NODE always wins; then the node recorded at install, this private build, node on PATH.

## Remotion

- **Tier:** plugin (flags: source-available)
- **Licence:** Remotion License (source-available; free for individuals / companies <= 3 people; 5.0 counts contractors)
- **Pinned:** `4.0.549 (pin 4.x)`  **Update source:** `npm:remotion`
- **Repo:** https://github.com/remotion-dev/remotion  **Home:** https://www.remotion.dev
- **Install:** `optional plugin; npm i remotion @remotion/cli @remotion/captions`
- **Used by:** motion, captions, thumbnail  **Formats:** all  **Hardware:** cpu
- **Fallback:** HyperFrames

Largest ecosystem (Elements, remocn MIT, @remotion/captions MIT, official skills). Not OSI-open, so never a core dep of a public MIT project.

## Revideo

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `v0.11.0`  **Update source:** `npm:@revideo/core`
- **Repo:** https://github.com/midrender/revideo  **Home:** https://re.video
- **Install:** `n/a (watch)`
- **Used by:** motion  **Formats:** all  **Hardware:** cpu
- **Fallback:** n/a

Last commit 2026-07-15; slower than HyperFrames. Watch list only. Motion Canvas (MIT, 3.17.2 from 2024) editor-first.

## Manim Community

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `0.22.1`  **Update source:** `pypi:manim`
- **Repo:** https://github.com/ManimCommunity/manim  **Home:** https://www.manim.community
- **Install:** `pip install manim`
- **Used by:** motion  **Formats:** explainer  **Hardware:** cpu
- **Fallback:** HyperFrames charts

Diagrams/maths animation for explainers; `manim render -qk scene.py Scene`.

## MLT / melt (Kdenlive engine)

- **Tier:** plugin (flags: gpl)
- **Licence:** LGPL-2.1 (framework); some modules GPL
- **Pinned:** `v7.42.0`  **Update source:** `github:mltframework/mlt`
- **Repo:** https://github.com/mltframework/mlt  **Home:** https://www.mltframework.org
- **Install:** `apt install melt`
- **Used by:** export  **Formats:** all  **Hardware:** cpu
- **Fallback:** OTIO export

The only full AND mature open NLE engine (since 2003). Optional backend: write .kdenlive/MLT XML so a human can open the auto-edit in Kdenlive; auto-editor already exports Kdenlive.

## dotlottie-web / lottie-web

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `0.83.2`  **Update source:** `npm:@lottiefiles/dotlottie-web`
- **Repo:** https://github.com/LottieFiles/dotlottie-web  **Home:** https://lottiefiles.com
- **Install:** `npm (inside a HyperFrames composition)`
- **Used by:** motion  **Formats:** all  **Hardware:** cpu
- **Fallback:** HyperFrames' Lottie-to-MP4 tool

Use only Lottie animations whose licence allows commercial use (LottieFiles "Simple License" per file).

