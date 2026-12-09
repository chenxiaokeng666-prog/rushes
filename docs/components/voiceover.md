# voiceover

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## Kokoro-82M (optional TTS)

- **Tier:** core
- **Licence:** Apache-2.0 (code and weights)
- **Pinned:** `kokoro 0.9.4`  **Update source:** `pypi:kokoro`
- **Repo:** https://github.com/hexgrad/kokoro  **Home:** https://huggingface.co/hexgrad/Kokoro-82M
- **Install:** `pip install kokoro`
- **Used by:** voiceover  **Formats:** explainer, product-demo  **Hardware:** cpu, cuda, apple
- **Fallback:** Piper (GPL-3, plugin); F5-TTS weights NC (plugin); Chatterbox retired Aug 2026

Stock voices only. Voice cloning = opt-in plugin with a recorded consent record and watermark; never third parties.

