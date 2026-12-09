# 0014: Keep hatchling; add uv dependency groups, ty, prek and pinned CI actions; ruff stays

## Status
Proposed.

## Date
2026-12-09

## Context
v0.1 uses hatchling, ruff, pytest, optional-dependency extras for dev tools, and unpinned GitHub Actions tags. The
modern-python skill recommends uv, `uv_build`, PEP 735 dependency groups, ty for type checking and prek for hooks; the
open-sourcing skill says to respect working tooling, add a tool only where a category is missing, pin actions to full
commit SHAs and use least-privilege permissions.

## Decision
- Keep hatchling (works, supports `license-files`; changing backends buys nothing now).
- Move dev tools from `[project.optional-dependencies] dev` to `[dependency-groups] dev = [...]`; keep user-facing
  extras (`asr`, `matte`, `ocr`, `publish`, `cuda`, ...) as extras. Document `uv sync` and `uv run pytest`; keep a pip
  path for users.
- Add `ty` (type checking is a missing category) in CI as non-blocking for v0.2, blocking from v0.3. Add `ruff format`.
- Add `prek` hooks: ruff, ruff-format, scrub check, schema-sync check.
- Add `hypothesis` to the dev group for property-based tests (ADR-free: a test dependency).
- CI: pin every action to a full commit SHA, start from `permissions: {}`, add Dependabot for `github-actions` and pip
  with a 7-day cooldown, run `zizmor` and `actionlint`.

## Alternatives considered
- **Switch to `uv_build`**: simpler backend, but a change with no user benefit today. Revisit at 1.0.
- **mypy**: mature, slower; ty is the modern-python pick and fine as non-blocking first.

## Consequences
- Contributors need uv for the documented path; pip still works.
