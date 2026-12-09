# framework

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## Scarlet

- **Tier:** reference (flags: telemetry)
- **Licence:** MIT
- **Pinned:** `v0.1.1237`  **Update source:** `github:Forward-Future/scarlet`
- **Repo:** https://github.com/Forward-Future/scarlet  **Home:** https://github.com/Forward-Future/scarlet
- **Install:** `n/a (bake-off candidate in a localhost-only container, SCARLET_TELEMETRY_ENABLED=false)`
- **Used by:**   **Formats:** talking-head, screen-tutorial, podcast, vlog  **Hardware:** cpu
- **Fallback:** n/a

Closest whole-framework fit (talking-head + frame-screen skills, local Whisper) but first commit 2026-11-13.

## OpenMontage

- **Tier:** exclude (flags: agpl)
- **Licence:** AGPL-3.0
- **Pinned:** `HEAD (no releases)`  **Update source:** `github-commits:OpenMontageInc/OpenMontage`
- **Repo:** https://github.com/OpenMontageInc/OpenMontage
- **Install:** `n/a`
- **Used by:**   **Formats:** all  **Hardware:** cpu
- **Fallback:** n/a

Malware typosquats, 150-advisory audit open, talking-head pipeline beta, hands-on result weak (handson_openmontage.md).

## davinci-resolve-mcp

- **Tier:** plugin
- **Licence:** MIT (Resolve itself proprietary, Studio-only scripting)
- **Pinned:** `v5.14.30`  **Update source:** `github:samuelgursky/davinci-resolve-mcp`
- **Repo:** https://github.com/samuelgursky/davinci-resolve-mcp
- **Install:** `optional finishing plugin on a PC with Resolve Studio`
- **Used by:** export  **Formats:** all  **Hardware:** cuda, apple
- **Fallback:** OTIO / MLT export

Authors .drt timelines offline; hero-video finishing path only.

