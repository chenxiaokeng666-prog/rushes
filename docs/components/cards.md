# cards

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## Playwright (external page capture)

- **Tier:** core
- **Licence:** Apache-2.0
- **Pinned:** `v1.65.2`  **Update source:** `pypi:playwright`
- **Repo:** https://github.com/microsoft/playwright  **Home:** https://playwright.dev
- **Install:** `pip install 'rushes[cards]' && playwright install chromium`
- **Used by:** cards  **Formats:** all  **Hardware:** cpu
- **Fallback:** skip source cards with a warning notice and the exact install command

Fresh credential-free browser context per capture; 4K device scale, dark mode, timeout; cached by URL and date.

