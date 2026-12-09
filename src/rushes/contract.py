"""The agent contract: one versioned JSON envelope, a closed set of error kinds and fixed exit codes (ADR 0012).

Every ``--json`` output is one object on stdout; logs go to stderr. ``rushes contract --json`` prints the commands and
flags, generated from the argparse parsers, so docs and agents never depend on a hand-written list.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import __version__

CONTRACT_VERSION = 1

ERROR_KINDS: frozenset[str] = frozenset(
    {
        "usage",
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


def emit(env: dict) -> int:
    """Print the envelope as the only thing on stdout; return the process exit code."""
    sys.stdout.write(json.dumps(env, indent=1, default=str) + "\n")
    sys.stdout.flush()
    if env["ok"]:
        return EXIT["ok"]
    err = env.get("error")
    return EXIT[err["kind"]] if err else EXIT["stage_failed"]


STABLE = {"run", "status", "profile", "doctor", "publish"}


def _command_info(p: argparse.ArgumentParser) -> dict:
    flags, positionals = [], []
    for a in p._actions:  # noqa: SLF001
        if a.option_strings:
            flags.extend(a.option_strings)
        elif a.dest not in ("help", argparse.SUPPRESS):
            positionals.append(a.dest)
    return {
        "help": p.description or "",
        "positionals": positionals,
        "flags": sorted(flags),
        "tier": "stable" if p.prog.split()[-1] in STABLE else "beta",
    }


def contract() -> dict:
    from .cli import build_parser  # noqa: PLC0415

    sub = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))  # noqa: SLF001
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
    }
