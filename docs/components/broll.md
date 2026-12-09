# broll

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## PySceneDetect

- **Tier:** core
- **Licence:** BSD-3-Clause
- **Pinned:** `0.7.4`  **Update source:** `pypi:scenedetect`
- **Repo:** https://github.com/Breakthrough/PySceneDetect  **Home:** https://www.scenedetect.com
- **Install:** `pip install scenedetect[opencv]`
- **Used by:** broll, music-sync, shorts, gameplay  **Formats:** vlog, music-video, gameplay, vertical  **Hardware:** cpu
- **Fallback:** ffmpeg select='gt(scene,0.3)'

Mature (since 2014). `scenedetect -i in.mp4 detect-adaptive list-scenes`.

## open_clip + SigLIP 2 (local footage retrieval)

- **Tier:** core (flags: weights-separate)
- **Licence:** MIT (open_clip); SigLIP 2 weights Apache-2.0
- **Pinned:** `open_clip_torch 4.2.2; transformers 5.27.0`  **Update source:** `pypi:open_clip_torch`
- **Repo:** https://github.com/mlfoundations/open_clip  **Home:** https://huggingface.co/google/siglip2-base-patch16-224
- **Install:** `pip install open_clip_torch sqlite-vec`
- **Used by:** broll  **Formats:** vlog, explainer, product-demo  **Hardware:** cpu, cuda, rocm, apple
- **Fallback:** transcript keyword match against filenames/tags

Embed sampled frames of the user's own library, match transcript phrases. Stock APIs (Pexels 200/h, Pixabay 100/min) allow per-project lookup only; never ship a pre-indexed stock library.

