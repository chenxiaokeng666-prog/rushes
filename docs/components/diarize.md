# diarize

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## pyannote.audio

- **Tier:** core (flags: weights-separate, attribution)
- **Licence:** MIT (code); community-1 weights CC-BY-4.0, gated (accept terms + HF token)
- **Pinned:** `4.2.0`  **Update source:** `pypi:pyannote.audio`
- **Repo:** https://github.com/pyannote/pyannote-audio  **Home:** https://huggingface.co/pyannote/speaker-diarization-community-1
- **Install:** `pip install pyannote.audio; user accepts the HF terms once (documented setup step)`
- **Used by:** diarize, multicam  **Formats:** podcast, vlog, talking-head  **Hardware:** cpu, cuda, rocm, apple
- **Fallback:** NeMo Sortformer 4spk-v2 (Apache code, CC-BY-4.0 weights, CUDA-first); DiariZen weights are NC (plugin only)

Precision-2 is a paid hosted API: never default.

