# AGENTS.md

Instructions for AI coding agents working on this repository. (Agents that *use* Rushes to edit video: read
`skills/rushes/SKILL.md` and `docs/agents.md` instead.)

## Layout

- `src/rushes/cli.py` CLI; `pipeline.py` stage registry, layers, cache; `profiles.py` loading/validation;
  `schema.py` the single source of truth for profile keys; `hardware.py` GPU detection and encoder choice;
  `llm.py` optional model provider; `lint.py` text rules; `stages/*.py` one module per stage; `publish/` uploaders.
- `src/rushes/data/profiles/` built-in profiles (base, video types, `platforms/`, `hardware/`).
- `components/registry.yaml` every third-party component; `rushes deps docs` renders `docs/components/`.
- `skills/` agent skills (ours in `skills/rushes/`, vendored ones keep their LICENSE and UPSTREAM.md).
- `examples/sample-take/` CC0 test media used by the end-to-end test.

## Commands

```bash
uv sync --group dev --extra asr
uv run ruff check src tests
uv run ruff format --check src tests
uv run ty check src                  # non-blocking
uv run pytest -q                     # unit + e2e (needs ffmpeg); pytest -m "not e2e" for units only
scripts/scrub_check.sh        # must pass before every commit
```

## Rules

1. Deterministic first. A model may propose; code validates and decides. Every stage works with no LLM.
2. Licences: core deps permissive only. GPL programs only as subprocesses. GPL/AGPL/source-available/non-commercial
   code or weights are opt-in plugins, never vendored, never defaults, flagged in the registry.
3. A new profile key goes in `schema.py` and `data/profiles/base.toml`, then regenerate
   `data/schema/profile.schema.json` and `docs/profile-reference.md` (`rushes profile schema [--markdown]`); tests
   check they are in sync.
4. A stage declares every profile section or key it reads in `@stage(reads=...)`; the cache depends on it.
5. Uploaders always send privacy explicitly, default private, read it back; public needs an explicit flag; tests cover it.
6. No personal data, hostnames, absolute home paths, secrets or tracking links anywhere in the repository.
7. Only CC0 / public-domain media (US government works such as NASA footage count), with a MANIFEST.md.
