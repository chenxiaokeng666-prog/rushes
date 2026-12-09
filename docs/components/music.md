# music

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## YouTube Audio Library

- **Tier:** reference (flags: attribution)
- **Licence:** YouTube Audio Library terms (some tracks CC BY)
- **Pinned:** `n/a`  **Update source:** `manual:youtube-audio-library`
- **Repo:**   **Home:** https://studio.youtube.com (Audio Library); terms https://support.google.com/youtube/answer/3376882
- **Install:** `manual download into the user's asset library; record track ID + licence in the per-video music manifest`
- **Used by:** music  **Formats:** all  **Hardware:** cpu
- **Fallback:** Incompetech (CC BY 4.0, attribution, Content ID claims possible)

The only source YouTube says won't be Content-ID claimed. No API; never redistributed by Rushes. Pixabay Music, Musopen recordings and Incompetech carry content-id-risk; FMA only per-track CC BY/CC0; BBC RemArc excluded (NC).

## ACE-Step 1.5 (local music generation)

- **Tier:** plugin (flags: weights-separate)
- **Licence:** Apache-2.0 (repo; page also says MIT - check LICENSE); training data undisclosed
- **Pinned:** `v1.5 (2026-01-28)`  **Update source:** `github:ace-step/ACE-Step-1.5`
- **Repo:** https://github.com/ace-step/ACE-Step-1.5  **Home:** https://github.com/ace-step/ACE-Step-1.5
- **Install:** `optional plugin`
- **Used by:** music  **Formats:** all  **Hardware:** cuda, rocm, apple, cpu
- **Fallback:** library music

Only commercially plausible local generator (MusicGen and YuE weights are NC). Provenance unproven: optional.

