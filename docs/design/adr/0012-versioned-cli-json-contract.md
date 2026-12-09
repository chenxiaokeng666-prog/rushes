# 0012: A versioned CLI JSON contract with stability tiers and fixed exit codes

## Status
Proposed.

## Date
2026-12-09

## Context
Agents drive Rushes by running commands and parsing JSON. With enough users every observable behaviour becomes
depended on (Hyrum's law). v0.1 emits ad-hoc JSON shapes per command with no version, and exit codes are 0/1 (plus 3 for
`deps check --fail-outdated`). The ffmpeg-skill project shows a working pattern: a machine-readable contract generated
from the code, a contract version separate from the package version, and per-tool stability tiers.

## Decision
- Every `--json` output is one object with a fixed envelope:
  `{"rushes_json": 1, "command": "...", "ok": bool, "data": {...}, "error": null | {"kind", "message", "stage",
  "file", "fix"}, "warnings": [...]}`. `rushes_json` changes only when a key is removed or changes meaning.
- Error `kind` is a closed, documented set: `usage`, `profile_invalid`, `missing_tool`, `stage_failed`, `gate_failed`,
  `engine_unavailable`, `licence_blocked`, `publish_refused`, `locked`, `internal`. `fix` is an actionable sentence
  (for example "add 14 to edits.json cut").
  Amended (v0.2 fix wave): `interrupted` joins the set (Ctrl-C, exit 130), so a `--json` caller gets an envelope
  instead of an empty stdout; additive, `rushes_json` stays 1. Exit codes follow the kind in human mode too.
- Exit codes: 0 ok, 1 a stage or gate failed, 2 usage or profile error, 3 outdated components (only with
  `--fail-outdated`), 4 publish refused, 5 locked, 127 missing external tool, 130 interrupted.
- `rushes contract --json` prints the contract (commands, flags, JSON schemas of each `data`) generated from the
  argparse parsers and response schemas; a test checks the docs against it.
- Stability tiers: `stable` (run, status, profile *, doctor, publish) never lose or rename a key or flag within a major
  version; `beta` (new commands) may change after one minor release of deprecation warnings.
- Machine output never mixes with logs: logs go to stderr, JSON to stdout; `--json` implies no colour and no prompts.
  Nothing ever prompts; a missing decision is an error with a `fix`.

## Alternatives considered
- **An MCP server as the primary agent interface**: convenient for some clients, but ties Rushes to one protocol and
  hides plain files. Deferred: a thin MCP wrapper can be generated from the contract later.
- **No versioning until 1.0**: breaks agents silently. Rejected.

## Consequences
- v0.2 migrates v0.1 outputs into the envelope (the v0.1 shape stays under `data`).
- Docs reference pages for commands are generated from the contract (Diataxis reference: austere, structured like the
  product).

## Addendum (v0.3 R1, draft tier)
- `rushes run` gained `--tier full|draft` (default `full`) and `--height`, additive flags on a stable command.
  `rushes run --tier draft --json` returns the beta `rushes draft` envelope data (the draft record: `draft`, `video`,
  `placeholders`, `seconds`, `cpu_seconds`), not the full tier's stage summary; the `command` field stays `run`. The
  full tier's `data` shape is unchanged. Agents that want one shape per command call `rushes draft`.
