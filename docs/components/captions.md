# captions

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## pysubs2 + libass

- **Tier:** core
- **Licence:** MIT (pysubs2); ISC (libass)
- **Pinned:** `pysubs2 1.9.1; libass 0.17.5 (Debian 0.17.3)`  **Update source:** `pypi:pysubs2`
- **Repo:** https://github.com/tkarabela/pysubs2  **Home:** https://pysubs2.readthedocs.io
- **Install:** `pip install pysubs2; apt install libass9`
- **Used by:** captions  **Formats:** all  **Hardware:** cpu
- **Fallback:** HyperFrames captions blocks / @remotion/captions

Burn ASS with ffmpeg ass=; always also export SRT/VTT for platform caption tracks. Per-word highlight = one Dialogue per word-state, \kt needs libass >= 0.17.0.

## pycaps

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `v0.3.0 (git only; PyPI "pycaps" is an unrelated project)`  **Update source:** `github:francozanardi/pycaps`
- **Repo:** https://github.com/francozanardi/pycaps  **Home:** https://github.com/francozanardi/pycaps
- **Install:** `pip install git+https://github.com/francozanardi/pycaps@v0.3.0`
- **Used by:** captions  **Formats:** vertical, all  **Hardware:** cpu
- **Fallback:** pysubs2 + libass

Self-described very alpha, 208 commits; good template idea. Watch list.

