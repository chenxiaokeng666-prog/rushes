"""Rushes as agent tools: each tool is one `rushes ... --json` command line, nothing more (parity).

``argv_for`` maps a tool call to the command line a headless caller would type; ``call_tool`` runs it as a child
process and returns its JSON envelope unchanged. The MCP server (``rushes mcp``) and every agent adapter use these two
functions, so an agent session and a headless run take the same code path and write the same files. The child's
stdout is captured (it holds only the envelope); its logs go to this process's stderr (for ``rushes mcp``: the MCP
server's stderr, which the agent program keeps in its own log). Nothing a stage or ffmpeg prints can reach an MCP
stdio channel.

The tools are narrower than the CLI, because an agent's arguments can come from text it read (a transcript, a tool
result) and so must be treated as untrusted:

- ``--set`` takes only the keys in ``AGENT_SET_KEYS``, a reviewed allowlist of creative and quality keys. Never
  ``llm.*`` (an endpoint plus ``api_key_env`` would send a credential anywhere), ``hardware.*``, ``publish.*``,
  ``plugins.*``, safety gates (``scan.*``, ``qa.*``, ``lint.*``, ``stages.skip``) or any key whose value is a path,
  URL, glob, template name, raw ffmpeg argument or environment variable name.
- ``take`` and ``out`` are resolved (symlinks too) and must lie under the session root (``rushes mcp --root``);
  ``..`` escapes and absolute paths elsewhere are refused. A profile or hardware preset is a bare name only, and the
  child (``rushes.agent.child``) searches only the built-in and the user's config profile folders, with a guard that
  refuses network and credential keys from any profile layer that is not built in. No ``profile_path`` argument.
- ``set`` values must be finite (no nan or inf).
- Each child runs in its own process group with a timeout (``RUSHES_AGENT_TOOL_TIMEOUT`` seconds, default 7200);
  on timeout or cancel the group gets SIGTERM, then SIGKILL after a grace period (``procs``).
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import jsonschema

from ..contract import RushesError, envelope
from . import procs

DEFAULT_TOOL_TIMEOUT_S = 7200.0

# The only profile keys an agent may override with `set`. Reviewed by hand: creative and quality choices whose values
# are numbers, booleans, enums or plain text that stays in the video. Adding a key needs the same review (a test
# checks each one exists in the schema and is not path, URL, glob or environment typed).
AGENT_SET_KEYS: frozenset[str] = frozenset(
    {
        # transcript sentence building and retakes
        "transcribe.sentence_gap",
        "retakes.enabled",
        "retakes.min_shared_words",
        "retakes.filler_words",
        "retakes.cut_fragments",
        # chapters
        "plan.chapters",
        "plan.chapter_every",
        "plan.chapter_min_gap",
        "plan.min_chapters",
        # cut
        "cut.engine",
        "cut.max_pause",
        "cut.pre_roll",
        "cut.post_roll",
        "cut.min_piece",
        "cut.fade_ms",
        "cut.silence_db",
        "cut.max_cuts_per_min",
        # picture
        "picture.layout",
        "picture.pip_corner",
        "picture.pip_size",
        "picture.pip_margin",
        "picture.fit",
        "picture.denoise",
        # audio levels and the voice chain
        "audio.target_lufs",
        "audio.true_peak",
        "audio.highpass",
        "audio.denoise",
        "audio.compress",
        "audio.deess",
        "audio.music_duck_db",
        "audio.chain",
        "audio.eq",
        "audio.deplosive",
        "audio.expander",
        "audio.deesser",
        "audio.duck_db",
        "audio.duck_attack",
        "audio.duck_release",
        # matte, skin, bokeh
        "matte.enabled",
        "skin.enabled",
        "skin.strength",
        "skin.redness",
        "skin.protect_beard",
        "bokeh.enabled",
        "bokeh.strength",
        "bokeh.keep_sharp",
        "bokeh.grain",
        "bokeh.face_sharpen",
        # graphics options
        "graphics.enabled",
        "graphics.link_cards",
        "graphics.chapter_cards",
        "graphics.min_gap",
        "graphics.hold",
        # camera overlay
        "camoverlay.enabled",
        "camoverlay.style",
        "camoverlay.size",
        "camoverlay.margin",
        "camoverlay.face_share",
        "camoverlay.busy",
        "camoverlay.calm_ratio",
        "camoverlay.min_dwell",
        "camoverlay.hide_busy",
        "camoverlay.morph_s",
        "camoverlay.shadow",
        # captions
        "captions.burn",
        "captions.style",
        "captions.max_chars",
        "captions.lines",
        "captions.size",
        "captions.position",
        "captions.outline",
        "captions.srt",
        "captions.vtt",
        "captions.max_cps",
        "captions.place",
        "captions.candidates",
        "captions.busy",
        "captions.halo_above",
        # render size and the working files
        "render.width",
        "render.height",
        "render.fps",
        "render.export_timeline",
        "render.mezzanine",
        "render.keep_mezzanine",
        # package text, thumbnails, shorts
        "package.title",
        "package.tags",
        "package.hashtags",
        "thumbnails.count",
        "thumbnails.text",
        "thumbnails.max_words",
        "shorts.count",
        "shorts.min_s",
        "shorts.max_s",
        "shorts.fit",
    }
)
_BARE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")  # fullmatch: a profile or preset name (no /, no ., no newline)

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
    }


def _profile_argv(a: dict) -> list[str]:
    out: list[str] = []
    for k, flag in (("profile", "--profile"), ("hardware", "--hardware"), ("out", "--out")):
        if k in a:
            out += [flag, a[k]]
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
        return argv + [f"--set={s}" for s in a.get("set", [])]

    return f


def _profile_props() -> dict[str, dict]:
    p = _take_props()
    return {
        "name": {**_PATH, "description": "profile name or path (default talking-head)"},
        **{k: p[k] for k in ("hardware", "set")},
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
        "rushes_review",
        "Write out/review/ (contact sheet, a filmstrip and waveform at each cut, gate table) and return its index.",
        lambda: {**_take_props(), "frames": {"type": "integer", "minimum": 1}},
        lambda a: ["review", a["take"], *_profile_argv(a), *(["--frames", str(a["frames"])] if "frames" in a else [])],
        ("take",),
    ),
    ToolSpec(
        "rushes_review_pack",
        "Write the review pack (work/draft/review.json + review.md): every decision of the edit with a stable id.",
        lambda: {**_take_props(), "dest": {**_PATH, "description": "folder for review.json (default <run>/work/draft)"}},
        lambda a: ["review-pack", a["take"], *_profile_argv(a), *(["--dest", a["dest"]] if "dest" in a else [])],
        ("take",),
    ),
]
TOOLS: dict[str, ToolSpec] = {t.name: t for t in _T}


def tool_table() -> list[dict[str, Any]]:
    """The tools as MCP lists them: name, description, inputSchema (sorted by name)."""
    return [{"name": n, "description": TOOLS[n].description, "inputSchema": TOOLS[n].schema} for n in sorted(TOOLS)]


def _refuse(msg: str, fix: str) -> RushesError:
    return RushesError("usage", msg, fix=fix)


def _inside(value: str, root: Path, what: str) -> str:
    p = Path(value)
    p = (p if p.is_absolute() else root / p).resolve()
    if not p.is_relative_to(root):
        raise _refuse(
            f"{what} {value!r} is outside the session folder {root}",
            fix="use a path inside the folder the agent session runs in",
        )
    return str(p)


def _bare_name(value: str, what: str) -> str:
    if not _BARE_NAME.fullmatch(value):
        raise _refuse(
            f"{what} {value!r} must be a bare profile name (letters, digits, - and _)",
            fix="agent tools take built-in or user-config profiles by name; a profile file is the user's to pass on the CLI",
        )
    return value


def _finite(v: object) -> bool:
    if isinstance(v, float):
        return math.isfinite(v)
    if isinstance(v, list):
        return all(_finite(x) for x in v)
    if isinstance(v, dict):
        return all(_finite(x) for x in v.values())
    return True


def _check_set(items: list[str]) -> None:
    for item in items:
        key = item.split("=", 1)[0].strip()
        if key not in AGENT_SET_KEYS:
            raise _refuse(
                f"set {key!r} is not allowed for agent tools",
                fix="agents may set only creative and quality keys (rushes.agent.tools.AGENT_SET_KEYS); "
                "other keys belong in a profile the user writes",
            )
        try:  # parsed the way the profile loader parses it
            value = tomllib.loads(f"v = {item.split('=', 1)[1]}")["v"]
        except tomllib.TOMLDecodeError:
            continue  # a plain string
        if not _finite(value):
            raise _refuse(f"set {key!r}: values must be finite numbers (no nan or inf)", fix=f"set {key} to a real number")


def confine(args: dict, root: Path) -> dict:
    """Resolve and check every path-like argument against ``root``; refuse ``set`` keys outside the allowlist."""
    a = dict(args)
    for k in ("take", "out", "dest"):
        if k in a:
            a[k] = _inside(a[k], root, k)
    for k in ("profile", "name", "hardware"):
        if k in a:
            a[k] = _bare_name(a[k], k)
    _check_set(a.get("set", []))
    return a


def argv_for(tool: str, args: dict | None, root: Path | None = None) -> list[str]:
    """The `rushes` command line (without the program name) a tool call stands for; ``usage`` on a bad call.

    Paths come back resolved under ``root`` (default: the current folder)."""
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
    a = confine(a, (root or Path.cwd()).resolve())
    return [*spec.argv(a), "--json"]


def tool_timeout() -> float:
    v = os.environ.get("RUSHES_AGENT_TOOL_TIMEOUT", "")
    try:
        return float(v) if v else DEFAULT_TOOL_TIMEOUT_S
    except ValueError:
        return DEFAULT_TOOL_TIMEOUT_S


def call_tool(
    tool: str,
    args: dict | None,
    *,
    root: Path | None = None,
    timeout: float | None = None,
    on_start: Callable[[subprocess.Popen], None] | None = None,
) -> dict:
    """Run one tool call as `rushes <argv>` (through ``rushes.agent.child``: the same ``cli.main`` with the agent
    session's profile search and guard) in ``root`` and return its envelope (an error envelope on a bad
    call, a timeout or a child that printed no envelope). Nothing starts unless the call passes ``argv_for``."""
    root = (root or Path.cwd()).resolve()
    try:
        argv = argv_for(tool, args, root)
    except RushesError as e:
        return envelope(tool, False, {}, e)
    limit = timeout if timeout is not None else tool_timeout()
    child = [sys.executable, "-m", "rushes.agent.child", "--parent", str(os.getpid()), *argv]
    p = procs.popen(child, cwd=root, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True)
    try:
        if on_start:
            on_start(p)
        try:
            out, _ = p.communicate(timeout=limit)
            procs.reap_group(p)  # the leader exited: nothing it left running in its group outlives the call
        except subprocess.TimeoutExpired:
            procs.stop_group(p)
            p.communicate()
            err = RushesError(
                "stage_failed",
                f"`rushes {' '.join(argv)}` did not finish within {limit:g} s and was stopped",
                fix="raise RUSHES_AGENT_TOOL_TIMEOUT, or run fewer stages per call (from/to/only)",
            )
            return envelope(argv[0], False, {}, err)
    except BaseException:
        procs.stop_group(p)
        raise
    finally:
        procs.forget(p)
    try:
        env = json.loads(out)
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
