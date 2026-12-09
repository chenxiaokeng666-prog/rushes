# shorts

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## OpenShorts (core)

- **Tier:** plugin (flags: cloud-key)
- **Licence:** MIT core; cloud/ source-available commercial
- **Pinned:** `HEAD 2026-12-06 (no releases)`  **Update source:** `github-commits:mutonby/openshorts`
- **Repo:** https://github.com/mutonby/openshorts  **Home:** https://github.com/mutonby/openshorts
- **Install:** `optional plugin; Docker CPU image, LLM_BASE_URL -> local endpoint, ports on 127.0.0.1`
- **Used by:** shorts  **Formats:** vertical, screen-tutorial, talking-head, podcast  **Hardware:** cpu, cuda
- **Fallback:** AutoClip (MIT, v1.7.1, fully local, no screencast layout)

Only open tool with a SCREENCAST layout. Layout auto-pick/silent clips still want Gemini; no tagged releases. Plugin until it tags releases.

## AutoClip

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `v1.7.1`  **Update source:** `github:Zhouxiaoka/autoclip`
- **Repo:** https://github.com/Zhouxiaoka/autoclip  **Home:** https://github.com/Zhouxiaoka/autoclip
- **Install:** `CLI `autoclip produce ... --json`, MCP `uvx autoclip-mcp`; Docker API on 127.0.0.1`
- **Used by:** shorts  **Formats:** vertical, podcast, talking-head, vlog  **Hardware:** cpu, cuda
- **Fallback:** home Shorts finder (rushes shorts stage)

Since 2025-08, 29 authors, 45 tags, local Ollama/LM Studio + Whisper/SenseVoice. Not PyPI "autoclip" (unrelated).

