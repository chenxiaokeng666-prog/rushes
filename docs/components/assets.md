# assets

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## DVC (large-asset versioning)

- **Tier:** core
- **Licence:** Apache-2.0
- **Pinned:** `3.67.1`  **Update source:** `pypi:dvc`
- **Repo:** https://github.com/iterative/dvc  **Home:** https://dvc.org
- **Install:** `pip install dvc`
- **Used by:** assets  **Formats:** all  **Hardware:** cpu
- **Fallback:** git-lfs

Brand kit = git folder (brand.json tokens, fonts manifest with URL+sha256, LUTs, intro/outro, sfx manifest with licence per file); DVC only when binaries get big. Skip a DAM.

