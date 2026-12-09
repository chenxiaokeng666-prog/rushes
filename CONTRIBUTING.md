# Contributing to Rushes

Thanks for helping. Rushes is glue and judgement on top of mature open-source tools, so the most valuable
contributions are usually small and concrete.

## Good first contributions

- **A profile** for a video type you make (`src/rushes/data/profiles/`), with a line in its `changelog`.
- **A tool adapter** behind an existing stage (a new `engine` value), with a registry entry and a test.
- **A QA gate** that turns a review comment into code.
- **Docs** for a stage you know well.

## Ground rules

- **Deterministic first.** If code can decide it, code decides it. LLM calls go through `rushes.llm.ask_json` with a
  schema and a code check, and every stage must work with `[llm] provider = "none"`.
- **Licences.** Core dependencies are MIT, BSD, Apache-2.0, ISC or similar. GPL tools are called as separate programs,
  never imported. GPL/AGPL libraries, source-available code and non-commercial weights are opt-in plugins only, never
  vendored, never a default, and flagged in `components/registry.yaml`.
- **Media.** Only CC0 or public-domain media in the repository, with a MANIFEST.md recording source and licence. No
  footage of identifiable people without a written release.
- **No secrets, personal paths or hostnames** in code, docs, tests or fixtures. `scripts/scrub_check.sh` runs in CI.
- **Publishing stays safe.** Anything that uploads defaults to private and reads the privacy back.

## Development

```bash
git clone <this repository> && cd rushes
uv sync --group dev --extra asr          # dev tools live in a dependency group, not an extra
uv run ruff check src tests
uv run ruff format --check src tests     # `uv run ruff format src tests` to fix
uv run ty check src                      # type check; non-blocking in CI for now
uv run pytest -q -n auto                 # parallel; one end-to-end run on the CC0 sample take per session (needs ffmpeg)
scripts/scrub_check.sh
uvx prek install                         # optional: run the same checks on every commit (prek.toml)
```

After changing `src/rushes/schema.py`, regenerate the schema and reference:

```bash
uv run rushes profile schema > src/rushes/data/schema/profile.schema.json
uv run rushes profile schema --markdown > docs/profile-reference.md
```

After changing `components/registry.yaml`: `uv run rushes deps docs`.

## Pull requests

One topic per PR, tests for behaviour changes, docs updated, CI green. Describe what you verified. By contributing you
agree your work is licensed under Apache-2.0.
