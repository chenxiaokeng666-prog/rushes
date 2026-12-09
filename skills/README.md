# Agent skills

Skills are Markdown procedures an AI agent (Claude Code, Codex, Cursor, Gemini CLI, ...) loads when a task matches.

| Folder | What | Licence | Upstream pin |
|---|---|---|---|
| [rushes/](rushes/SKILL.md) | Drive Rushes end to end: profiles, runs, edits.json, QA, private publishing | Apache-2.0 (this repo) | - |
| [auto-editor/](auto-editor/) | auto-editor's own skills (silence/motion cutting, export, effects) | Unlicense | `9974393` (see UPSTREAM.md) |
| [hyperframes/](hyperframes/) | HyperFrames motion-graphics skills (HTML/CSS/GSAP to video), core set | Apache-2.0, modified | `ac281ee` |
| [video-use/](video-use/) | Editing rules and a filmstrip + waveform timeline view for reviewing cuts | MIT | `43cfc56` |
| [packaging/](packaging/) | Titles, thumbnails, hooks, descriptions, retention editing doctrine | MIT | `fdbf39b` |

[REFERENCES.md](REFERENCES.md) lists useful skills that are deliberately **not** vendored (licence reasons).

## Install

Copy or symlink the folders you want into your agent's skills directory, for example:

```bash
mkdir -p ~/.claude/skills && cp -r skills/rushes skills/video-use ~/.claude/skills/
```

## Updating vendored skills

Each vendored folder has `UPSTREAM.md` (repository, commit, date, what was changed) and the upstream `LICENSE`.
Pins are tracked in `components/registry.yaml` (stage `skills`), so `rushes deps check --tier core` reports when
upstream moved. To update: copy the new upstream files, re-apply the changes listed in UPSTREAM.md, bump the commit
in UPSTREAM.md and `rushes deps bump <id> --to <commit>`, run `scripts/scrub_check.sh`.
