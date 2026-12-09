# gameplay

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## Highlight scorer (home)

- **Tier:** core
- **Licence:** Apache-2.0 (part of Rushes, roadmap)
- **Pinned:** `n/a`  **Update source:** `none:rushes`
- **Repo:** (to build) rushes/highlights
- **Install:** `part of Rushes`
- **Used by:** gameplay, shorts  **Formats:** gameplay  **Hardware:** cpu
- **Fallback:** none mature (stream-clipper, Auto-clipper, ClipCutter are small and unlicensed; HotClip AGPL)

TRUE GAP. Signals: ebur128 loudness spikes, librosa onset/RMS, VAD-excited speech, chat-rate spikes (if a chat log is given), kill-feed OCR (RapidOCR), PySceneDetect cuts. Deterministic score -> clip windows.

