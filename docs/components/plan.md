# plan

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## Local LLM via llama.cpp server (OpenAI-compatible)

- **Tier:** core (flags: weights-separate)
- **Licence:** MIT (runtime); model weights per model (Qwen3 Apache-2.0)
- **Pinned:** `track (tags bNNNN, daily)`  **Update source:** `github:ggml-org/llama.cpp`
- **Repo:** https://github.com/ggml-org/llama.cpp  **Home:** https://github.com/ggml-org/llama.cpp
- **Install:** `build with -DGGML_VULKAN=1 / HIP / CUDA / Metal`
- **Used by:** cut, plan, package, shorts, analytics  **Formats:** all  **Hardware:** cpu, vulkan, rocm, cuda, apple
- **Fallback:** any OpenAI-compatible endpoint (Ollama, vLLM) or Claude

Rushes calls one OpenAI-compatible endpoint; the user picks local or cloud. Validation of every model output is code.

## video-use packed transcript + hard rules

- **Tier:** core (flags: cloud-key)
- **Licence:** MIT
- **Pinned:** `43cfc56 (no releases; last commit 2026-10-08)`  **Update source:** `github-commits:browser-use/video-use`
- **Repo:** https://github.com/browser-use/video-use  **Home:** https://github.com/browser-use/video-use
- **Install:** `vendor helpers/timeline_view.py and the rules text with notice`
- **Used by:** plan, qa  **Formats:** all  **Hardware:** cpu
- **Fallback:** none

Only 23 commits; transcribe.py hard-requires ElevenLabs, so do not adopt the tool, only the MIT rules and timeline_view.

