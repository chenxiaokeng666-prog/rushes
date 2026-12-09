# Upstream

- Upstream repository: https://github.com/browser-use/video-use
- Licence (SPDX): MIT
- Commit: 43cfc566833548093455c9d4a46bd69913b7e552
- Commit date: 2026-10-08T15:16:59-07:00
- Vendored (shallow clone, files copied verbatim unless listed under Modified): 4 files including this one
- `helpers/timeline_view.py` needs `numpy`, `Pillow` and `ffmpeg`; it uses no cloud services.

## Files vendored (3)

- LICENSE
- RULES.md
- helpers/timeline_view.py

## Excluded

- `helpers/transcribe.py`, `helpers/transcribe_batch.py` (ElevenLabs Scribe, needs a cloud API key), `helpers/pack_transcripts.py`, `helpers/render.py`, `helpers/grade.py`, `SKILL.md` (as a whole), `skills/manim-video`, install docs, tests, static assets.
- `RULES.md` is written by The Rushes authors and reproduces upstream `SKILL.md` lines 8-35 (Principle, Hard Rules) and 324-342 (Anti-patterns) verbatim, with an attribution header.

## Modified

- `helpers/timeline_view.py`: Modified: no (verbatim).
- `RULES.md`: text verbatim; only the attribution header is added.
