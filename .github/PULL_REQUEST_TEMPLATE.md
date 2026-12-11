## What and why

<!-- One topic per PR. Link the issue it closes, e.g. "Closes #123". -->

## How I verified it

<!-- Commands you ran and what you saw. For a behaviour change, say which test covers it. -->

## Checklist

- [ ] The PR title is a [Conventional Commit](https://www.conventionalcommits.org/) subject: `type(scope): subject`
- [ ] `uv run ruff check src tests` and `uv run ruff format --check src tests`
- [ ] `uv run pytest -q -n auto` (including e2e; needs ffmpeg)
- [ ] `scripts/scrub_check.sh`
- [ ] Docs updated (stage page, profile reference regenerated if the schema changed, registry entry for a new tool)
- [ ] `CHANGELOG.md` has a line under `[Unreleased]` for a user-visible change
- [ ] New dependencies are permissively licensed, or an opt-in plugin flagged in `components/registry.yaml`
- [ ] No secrets, personal paths or hostnames, and only CC0 or public-domain media
