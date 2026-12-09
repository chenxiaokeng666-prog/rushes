# package

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## YouTube search-suggest keyword probe

- **Tier:** core
- **Licence:** n/a (unofficial endpoint)
- **Pinned:** `n/a`  **Update source:** `manual:suggestqueries`
- **Repo:**   **Home:** https://suggestqueries.google.com/complete/search?client=firefox&ds=yt&q=TERM
- **Install:** `none (HTTP GET)`
- **Used by:** package  **Formats:** all  **Hardware:** cpu
- **Fallback:** none (pytrends is archived since 2025-04: do not use)

Undocumented; may change. Use for keyword presence in the first 40 title characters, not as truth.

## Chapter + copy generator (home)

- **Tier:** core
- **Licence:** Apache-2.0 (part of Rushes)
- **Pinned:** `built-in (v0.1)`  **Update source:** `none:rushes`
- **Repo:** this repository (rushes package)
- **Install:** `part of Rushes`
- **Used by:** package  **Formats:** all  **Hardware:** cpu
- **Fallback:** none mature (chapter tools found are browser extensions)

TRUE GAP (thin). Local LLM first, Claude fallback; 5 scored title variants; best-practice text from the yt-* skills.

