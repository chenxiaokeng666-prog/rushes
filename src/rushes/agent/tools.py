"""Rushes as agent tools: each tool is one `rushes ... --json` command line, nothing more (parity).

``argv_for`` maps a tool call to the command line a headless caller would type; ``call_tool`` runs it as a child
process and returns its JSON envelope unchanged. The MCP server (``rushes mcp``) and every agent adapter use these two
functions, so an agent session and a headless run take the same code path and write the same files. The child's
stdout is captured (it holds only the envelope); its logs go to this process's stderr. Nothing a stage or ffmpeg
prints can reach an MCP stdio channel.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import jsonschema

from ..contract import RushesError, envelope

_PATH = {"type": "string", "minLength": 1, "pattern": "^[^-]"}  # never an option in disguise
_SETS = {"type": "array", "items": {"type": "string", "pattern": "^[^=-][^=]*=.*$"}, "description": "KEY=VALUE overrides"}


def _stage() -> dict:
    from ..pipeline import STAGE_NAMES  # noqa: PLC0415

    return {"type": "string", "enum": list(STAGE_NAMES)}


def _take_props() -> dict[str, dict]:
    return {
        "take": {**_PATH, "description": "the take folder (holds the take's video file)"},
        "profile": {**_PATH, "description": "profile name or path (default talking-head)"},
        "out": {**_PATH, "description": "run folder (default <take>/_rushes/<profile>)"},
        "hardware": {**_PATH, "description": "hardware preset to overlay (cpu, nvidia, amd, intel, apple)"},
        "set": _SETS,
        "profile_path": {"type": "array", "items": _PATH, "description": "extra profile directories"},
    }


def _profile_argv(a: dict) -> list[str]:
    out: list[str] = []
    for k, flag in (("profile", "--profile"), ("hardware", "--hardware"), ("out", "--out")):
        if k in a:
            out += [flag, a[k]]
    out += [f"--profile-path={p}" for p in a.get("profile_path", [])]
    out += [f"--set={s}" for s in a.get("set", [])]
    return out


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    props: Callable[[], dict[str, dict]]
    argv: Callable[[dict], list[str]]
    required: tuple[str, ...] = ()
    schema_cache: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def schema(self) -> dict:
        if not self.schema_cache:
            self.schema_cache.update(
                {"type": "object", "properties": self.props(), "required": list(self.required), "additionalProperties": False}
            )
        return self.schema_cache


def _run_argv(a: dict) -> list[str]:
    argv = ["run", a["take"], *_profile_argv(a)]
    if "from" in a:
        argv += ["--from", a["from"]]
    if "to" in a:
        argv += ["--to", a["to"]]
    if a.get("only"):
        argv += ["--only", *a["only"]]
    return argv + (["--force"] if a.get("force") else [])


def _profile_cmd(action: str) -> Callable[[dict], list[str]]:
    def f(a: dict) -> list[str]:
        argv = ["profile", action, a.get("name", "talking-head")]
        if "hardware" in a:
            argv += ["--hardware", a["hardware"]]
        argv += [f"--profile-path={p}" for p in a.get("profile_path", [])]
        return argv + [f"--set={s}" for s in a.get("set", [])]

    return f


def _profile_props() -> dict[str, dict]:
    p = _take_props()
    return {
        "name": {**_PATH, "description": "profile name or path (default talking-head)"},
        **{k: p[k] for k in ("hardware", "set", "profile_path")},
    }


_T: list[ToolSpec] = [
    ToolSpec("rushes_contract", "The CLI/JSON contract: commands, flags, error kinds, exit codes.", dict, lambda a: ["contract"]),
    ToolSpec(
        "rushes_stages",
        "The pipeline stages in order, with their layer and the profile keys each reads.",
        dict,
        lambda a: ["stages"],
    ),
    ToolSpec(
        "rushes_run",
        "Run the pipeline on a take (cached: re-runs only what changed). `from`/`to` bound the stages, `only` runs just those.",
        lambda: {
            **_take_props(),
            "from": _stage(),
            "to": _stage(),
            "only": {"type": "array", "items": _stage(), "minItems": 1},
            "force": {"type": "boolean"},
        },
        _run_argv,
        ("take",),
    ),
    ToolSpec(
        "rushes_run_stage",
        "Run one stage of a take (`rushes run --only <stage>`); its inputs must already exist.",
        lambda: {**_take_props(), "stage": _stage(), "force": {"type": "boolean"}},
        lambda a: _run_argv({**a, "only": [a["stage"]]}),
        ("take", "stage"),
    ),
    ToolSpec(
        "rushes_status",
        "The stage table of a take's run: status, time, cache key per stage.",
        _take_props,
        lambda a: ["status", a["take"], *_profile_argv(a)],
        ("take",),
    ),
    ToolSpec(
        "rushes_profile_show",
        "A profile's resolved keys (after extends, hardware and --set).",
        _profile_props,
        _profile_cmd("show"),
    ),
    ToolSpec(
        "rushes_profile_validate",
        "Validate a profile (unknown keys with a did-you-mean, bad values).",
        _profile_props,
        _profile_cmd("validate"),
    ),
    ToolSpec(
        "rushes_qa_result",
        "The QA verdict of a take's run (out/qa.json): pass, failed and warned gates.",
        _take_props,
        lambda a: ["qa", a["take"], *_profile_argv(a)],
        ("take",),
    ),
    ToolSpec(
        "rushes_review_pack",
        "Write the review pack (contact sheet, a filmstrip and waveform at each cut, gate table) and return its index.",
        lambda: {**_take_props(), "frames": {"type": "integer", "minimum": 1}},
        lambda a: ["review", a["take"], *_profile_argv(a), *(["--frames", str(a["frames"])] if "frames" in a else [])],
        ("take",),
    ),
]
TOOLS: dict[str, ToolSpec] = {t.name: t for t in _T}


def tool_table() -> list[dict[str, Any]]:
    """The tools as MCP lists them: name, description, inputSchema (sorted by name)."""
    return [{"name": n, "description": TOOLS[n].description, "inputSchema": TOOLS[n].schema} for n in sorted(TOOLS)]


def argv_for(tool: str, args: dict | None) -> list[str]:
    """The `rushes` command line (without the program name) a tool call stands for; ``usage`` on a bad call."""
    spec = TOOLS.get(tool)
    if spec is None:
        raise RushesError(
            "usage", f"unknown tool {tool!r}; tools: {', '.join(sorted(TOOLS))}", fix="list them with `rushes mcp --list`"
        )
    a = dict(args or {})
    try:
        jsonschema.validate(a, spec.schema)
    except jsonschema.ValidationError as e:
        where = "/".join(str(p) for p in e.absolute_path) or "arguments"
        raise RushesError(
            "usage", f"{tool}: {where}: {e.message}", fix=f"see the input schema of {tool} (`rushes mcp --list --json`)"
        ) from None
    return [*spec.argv(a), "--json"]


def call_tool(tool: str, args: dict | None, *, cwd: Path | None = None) -> dict:
    """Run one tool call as `python -m rushes <argv>` and return its envelope (an error envelope on a bad call)."""
    try:
        argv = argv_for(tool, args)
    except RushesError as e:
        return envelope(tool, False, {}, e)
    p = subprocess.run(
        [sys.executable, "-m", "rushes", *argv], cwd=cwd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True
    )
    try:
        env = json.loads(p.stdout)
        if isinstance(env, dict) and "rushes_json" in env:
            return env
    except json.JSONDecodeError:
        pass
    err = RushesError(
        "internal",
        f"`rushes {' '.join(argv)}` exited {p.returncode} without a JSON envelope",
        fix="run the command by hand to see its log",
    )
    return envelope(argv[0], False, {}, err)
