# repurpose

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## listmonk (newsletter)

- **Tier:** plugin (flags: agpl)
- **Licence:** AGPL-3.0
- **Pinned:** `v6.x stable (v7.0.0-beta.3 2026-12-05)`  **Update source:** `github:knadh/listmonk`
- **Repo:** https://github.com/knadh/listmonk  **Home:** https://listmonk.app
- **Install:** `optional plugin; REST API; campaigns created as drafts only`
- **Used by:** repurpose  **Formats:** all  **Hardware:** cpu
- **Fallback:** markdown drafts folder (transcript -> newsletter/blog/social drafts via the local LLM + kl-repurpose-video doctrine)

Nothing is sent without the owner's approval; Rushes only writes drafts.

