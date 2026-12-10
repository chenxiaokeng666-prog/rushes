"""The agent contract: one versioned JSON envelope, a closed set of error kinds and fixed exit codes (ADR 0012).

Every ``--json`` output is one object on stdout; logs go to stderr. ``rushes contract --json`` prints the commands and
flags, generated from the argparse parsers, so docs and agents never depend on a hand-written list.
"""

from __future__ import annotations

import argparse
import contextvars
import json
import sys
from typing import Any

from . import __version__

CONTRACT_VERSION = 1

ERROR_KINDS: frozenset[str] = frozenset(
    {
        "usage",
        "bad_input",
        "profile_invalid",
        "missing_tool",
        "stage_failed",
        "gate_failed",
        "engine_unavailable",
        "licence_blocked",
        "publish_refused",
        "locked",
        "internal",
        "interrupted",
    }
)

# Exit statuses. "outdated" is a status, not an error kind; "interrupted" (Ctrl-C) is both.
EXIT: dict[str, int] = {
    "ok": 0,
    "stage_failed": 1,
    "gate_failed": 1,
    "engine_unavailable": 1,
    "licence_blocked": 1,
    "internal": 1,
    "usage": 2,
    "bad_input": 2,
    "profile_invalid": 2,
    "outdated": 3,
    "publish_refused": 4,
    "locked": 5,
    "missing_tool": 127,
    "interrupted": 130,
}


class RushesError(Exception):
    """A failure with a machine-readable kind and an actionable ``fix``."""

    def __init__(self, kind: str, message: str, *, fix: str = "", stage: str | None = None, file: str | None = None):
        if kind not in ERROR_KINDS:
            raise ValueError(f"unknown error kind {kind!r}; known: {', '.join(sorted(ERROR_KINDS))}")
        super().__init__(message)
        self.kind = kind
        self.envelope_kind = kind  # the kind the JSON envelope and the exit code use (EngineError maps its own)
        self.message = message
        self.fix = fix
        self.stage = stage
        self.file = file

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.envelope_kind, "message": self.message, "stage": self.stage, "file": self.file, "fix": self.fix}


def envelope(
    command: str, ok: bool, data: dict | list | None, error: RushesError | None = None, warnings: list[str] | None = None
) -> dict:
    return {
        "rushes_json": CONTRACT_VERSION,
        "command": command,
        "ok": ok,
        "data": data if data is not None else {},
        "error": error.as_dict() if error else None,
        "warnings": list(warnings or []),
    }


# ``rushes.cli.call`` (the local API) collects the envelope here instead of stdout; per thread / task, never global.
CAPTURE: contextvars.ContextVar[list | None] = contextvars.ContextVar("rushes_capture", default=None)


def emit(env: dict, compact: bool = False) -> int:
    """Print the envelope as the only thing on stdout (``compact``: on one line, the last line after NDJSON events of
    ``rushes run --events -``); return the process exit code. Under ``cli.call`` the envelope is captured instead."""
    sink = CAPTURE.get()
    if sink is not None:
        sink.append(json.loads(json.dumps(env, default=str)))  # exactly what stdout would carry
        return EXIT["ok"] if env["ok"] else EXIT[(env.get("error") or {}).get("kind") or "stage_failed"]
    sys.stdout.write(json.dumps(env, indent=None if compact else 1, default=str) + "\n")
    sys.stdout.flush()
    if env["ok"]:
        return EXIT["ok"]
    err = env.get("error")
    return EXIT[err["kind"]] if err else EXIT["stage_failed"]


STABLE = {"run", "status", "profile", "doctor", "publish"}


def _command_info(p: argparse.ArgumentParser) -> dict:
    flags, positionals = [], []

    def collect(parser: argparse.ArgumentParser) -> None:
        for a in parser._actions:  # noqa: SLF001
            if a.option_strings:
                flags.extend(a.option_strings)
            elif a.dest not in ("help", argparse.SUPPRESS):
                positionals.append(a.dest)
            if isinstance(a, argparse._SubParsersAction):  # noqa: SLF001
                for child in a.choices.values():
                    collect(child)

    collect(p)
    return {
        "help": p.description or "",
        "positionals": list(dict.fromkeys(positionals)),
        "flags": sorted(set(flags)),
        "tier": "stable" if p.prog.split()[-1] in STABLE else "beta",
    }


def contract(parser: argparse.ArgumentParser) -> dict:
    """The contract of ``parser`` (``rushes.cli.build_parser()``). The parser is passed in, never imported here: every
    stage key fingerprints the modules ``pipeline`` imports (this one among them), and the CLI must not be one."""
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))  # noqa: SLF001
    helps = {c.dest: c.help for c in sub._choices_actions}  # noqa: SLF001
    cmds = {}
    for name, p in sub.choices.items():
        info = _command_info(p)
        info["help"] = helps.get(name) or info["help"]
        cmds[name] = info
    return {
        "rushes_json": CONTRACT_VERSION,
        "version": __version__,
        "error_kinds": sorted(ERROR_KINDS),
        "exit_codes": EXIT,
        "commands": cmds,
        "events": events_contract(),
        "serve": serve_contract(parser),
    }


def serve_contract(parser: argparse.ArgumentParser) -> dict:
    """``rushes serve``: the local API's endpoints, the CLI command each mirrors, and what this build supports."""
    from .serve.spec import describe  # noqa: PLC0415 (standard library only: no web framework imported)

    return describe(parser)


def events_contract() -> dict:
    """The progress event stream (``rushes.events``): its schema id, types, where it goes and the JSON Schema."""
    from .events import SCHEMA_ID, WORK_FILE, load_schema  # noqa: PLC0415

    s = load_schema()
    return {
        "schema": SCHEMA_ID,
        "types": s["properties"]["type"]["enum"],
        "flag": "rushes run --events -|fd:N|PATH",
        "file": f"work/{WORK_FILE}",
        "json_schema": s,
    }


_EVENT_MEANING = {
    "run_start": "`stages` (in order), `take`, `outdir`, `profile`, `mode` (serial / dag), `deps` (stage -> stages it waits for)",
    "waiting": "a stage cannot start yet: `waits_on` (missing inputs, `slot:<lane>`, `memory` or `placement`), `lane`",
    "start": "a stage starts: `stage`, `layer`, `index` of `of`, `lane` (cpu, gpu:<backend>, remote:<machine>)",
    "progress": "`fraction`, `piece` of `pieces`, `frames`, `fps`, `eta_s`, `message` (each when known)",
    "preview": "a file to look at: `path` (relative to the run folder), `kind` (image / video), `piece`",
    "gate": "one quality gate: `gate`, `ok`, `warn_only`",
    "frame": "a live frame: `path` (work/live/<stage>.jpg), `kind` (frame / matte / overlay), `t_out`, `piece`",
    "device": "where the stage's engine runs: `backend` (cpu, gpu:<backend>, remote:<machine>), `engine`",
    "notice": "the stage goes on degraded: `kind` (warning / notice), `message`, `fix` (one command), `models`",
    "considering": "agent mind: options a stage weighs: `message`, `candidates`, `criteria`, `scores`",
    "decided": "agent mind: the choice: `message`, `reason`, `chosen`, `rejected`, `confidence`, `decision_id` (R2 id)",
    "done": "terminal: `secs`, `cache` (`hit`, `miss` or `skip`)",
    "error": "terminal: `kind` (an error kind above), `message`, `fix`, `secs`",
    "run_end": "`ok`, `failed` (the stage, or null), `secs`; a run that could not start (`locked`): `kind`, `message`, `fix`",
}


_KIND_MEANING = {
    "usage": "bad arguments or a missing file named on the command line",
    "bad_input": "an input file, manifest or downloaded file failed validation",
    "profile_invalid": "a profile key or value is wrong (the message names it, with a did-you-mean)",
    "missing_tool": "an external program is not installed (ffmpeg, Node for HyperFrames ...)",
    "stage_failed": "a stage could not finish",
    "gate_failed": "a quality gate failed; nothing is derived from the master",
    "engine_unavailable": "no backend of the chosen engine can run here",
    "licence_blocked": "an engine's licence needs `plugins.allow`",
    "publish_refused": "publishing was refused (public without `--confirm-public`, qa not passed ...)",
    "locked": "another run holds the take's lock",
    "internal": "a bug: please report it",
    "interrupted": "stopped by Ctrl-C",
}


def contract_markdown(parser: argparse.ArgumentParser) -> str:
    """``docs/reference/cli.md``: the contract of ``parser`` as a page (generated; a test keeps the file in sync)."""
    c = contract(parser)
    L = [
        "# CLI reference",
        "",
        "Generated by `rushes contract --markdown` from the argument parsers; do not edit by hand. Agents read the same",
        "data as JSON with `rushes contract --json`. Every `--json` output is one envelope on stdout",
        f'(`{{"rushes_json": {CONTRACT_VERSION}, "command", "ok", "data", "error", "warnings"}}`); logs go to stderr.',
        "",
        "## Commands",
        "",
        "Stable commands keep their flags and JSON fields within a major version (ADR 0012); beta commands may change in a",
        "minor release.",
        "",
        "| Command | Tier | Arguments | Flags | What it does |",
        "|---|---|---|---|---|",
    ]
    for name, i in c["commands"].items():
        flags = " ".join(f"`{f}`" for f in i["flags"] if f not in ("-h", "--help"))
        pos = " ".join(f"`{p}`" for p in i["positionals"]) or "-"
        L.append(f"| `{name}` | {i['tier']} | {pos} | {flags} | {(i['help'] or '').replace('|', '/')} |")
    L += [
        "",
        "`rushes run --tier draft --json` is `rushes draft --json` under the `run` command: its `data` is the draft record",
        "(`draft`, `video`, `placeholders`, `seconds`, ...), not the full tier's stage summary (ADR 0012 addendum).",
    ]
    L += ["", "## Error kinds and exit codes", "", "| Kind | Exit code | Meaning |", "|---|---|---|"]
    for k in c["error_kinds"]:
        L.append(f"| `{k}` | {EXIT[k]} | {_KIND_MEANING.get(k, '')} |")
    L += ["", f"Other exit statuses: `ok` {EXIT['ok']}, `outdated` {EXIT['outdated']} (`rushes deps check --fail-outdated`).", ""]
    ev = c["events"]
    L += [
        "## Event stream",
        "",
        f"`{ev['flag']}` streams `{ev['schema']}` events as JSON lines; every run also writes them to `{ev['file']}`.",
        "With `--events -` stdout holds the events, then the envelope as the last line, on one line. The JSON Schema is",
        "`rushes contract --json` -> `data.events.json_schema`; see [events.md](events.md).",
        "",
        "| Type | Fields |",
        "|---|---|",
        *(f"| `{t}` | {_EVENT_MEANING.get(t, '')} |" for t in ev["types"]),
        "",
    ]
    return "\n".join(L)
