# Upstream

- Upstream repository: https://github.com/browser-use/video-use
- Licence (SPDX): MIT (LICENSE in this folder)
- Commit: 43cfc566833548093455c9d4a46bd69913b7e552 (2026-10-08), the same commit as `skills/video-use/`
- File: `helpers/timeline_view.py` -> `timeline_view.py`

## Modified

- `timeline_view.py`: a comment header with the source and the MIT licence text is added; the code is unmodified.
  `rushes review` (`rushes.review`) imports `render_timeline` from it to draw the filmstrip + waveform at each cut.

The copy under `skills/video-use/helpers/` stays as the agent-facing command-line helper; this one is the importable
package copy (the wheel carries only `src/rushes`).
