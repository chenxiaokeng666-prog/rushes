# thumbnail

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## Playwright (HTML/CSS template render)

- **Tier:** core
- **Licence:** Apache-2.0
- **Pinned:** `v1.65.2`  **Update source:** `npm:playwright`
- **Repo:** https://github.com/microsoft/playwright  **Home:** https://playwright.dev
- **Install:** `npm i playwright && npx playwright install chromium`
- **Used by:** thumbnail  **Formats:** all  **Hardware:** cpu
- **Fallback:** Satori (MPL-2.0, 0.64.3) / Takumi (MIT/Apache) for fixed templates without a browser; HyperFrames still frame

Real-photo cut-out (BiRefNet) + one focal object + <=4 words; layouts live in the user's profile.

## DeepGaze IIE (saliency)

- **Tier:** plugin (flags: no-licence)
- **Licence:** none found in repo (no LICENSE file at HEAD 2026-08-25)
- **Pinned:** `v1.2.0`  **Update source:** `github:matthias-k/DeepGaze`
- **Repo:** https://github.com/matthias-k/DeepGaze  **Home:** https://github.com/matthias-k/DeepGaze
- **Install:** `optional plugin, user-installed`
- **Used by:** thumbnail-qa  **Formats:** all  **Hardware:** cpu, cuda
- **Fallback:** OpenCV spectral-residual saliency (Apache-2.0, opencv-contrib)

State of the art on MIT300 but unlicensed: plugin only until the authors add a licence.

## Thumbnail scorecard (home)

- **Tier:** core
- **Licence:** Apache-2.0 (part of Rushes)
- **Pinned:** `built-in (v0.1)`  **Update source:** `none:rushes`
- **Repo:** (to build) rushes/thumbscore
- **Install:** `part of Rushes`
- **Used by:** thumbnail-qa  **Formats:** all  **Hardware:** cpu
- **Fallback:** none

TRUE GAP. No credible open CTR predictor exists (TubeCLIP is CC BY-NC). Deterministic: render at 320x180 and 168x94, OCR every word, WCAG contrast, face area 20-35 %, <=5 words, timestamp-corner clear, saliency on the focal object. Outcome signal = YouTube Test & Compare (Studio only, no API).

## Real-ESRGAN-ncnn-vulkan

- **Tier:** core
- **Licence:** MIT (ncnn port); BSD-3 (Real-ESRGAN)
- **Pinned:** `v0.2.0 (old, stable)`  **Update source:** `github:xinntao/Real-ESRGAN-ncnn-vulkan`
- **Repo:** https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan  **Home:** https://github.com/xinntao/Real-ESRGAN
- **Install:** `release binary`
- **Used by:** thumbnail  **Formats:** all  **Hardware:** vulkan, cpu
- **Fallback:** Lanczos

For screenshots and backgrounds only, never faces (invents skin texture). Stale but works on any Vulkan GPU.

