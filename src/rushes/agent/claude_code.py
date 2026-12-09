"""Claude Code adapter: runs the user's own `claude` CLI headless with the Rushes MCP server as its only tools.

Flags as listed by `claude --help` (Claude Code 2.1.340; ``--max-turns`` is accepted there but not shown in the
help): ``-p`` (print mode), ``--output-format stream-json`` with ``--verbose`` (one JSON message per line),
``--mcp-config`` (inline JSON) with ``--strict-mcp-config`` (no other MCP server), ``--tools ""`` (no built-in tools:
the agent can act only through Rushes), ``--allowedTools mcp__rushes`` (the Rushes tools run without a permission
prompt), ``--max-turns``, ``--no-session-persistence`` and optionally ``--model``. The prompt goes on stdin, because
the variadic flags would swallow a positional prompt.

The child inherits this process's environment unchanged and does its own login; this module never looks at it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterable, Iterator
from typing import Any, Callable

from ..contract import RushesError
from . import AgentEvent, AgentResult, AgentSession

SERVER = "rushes"
PREFIX = f"mcp__{SERVER}__"


def mcp_config(session: AgentSession) -> dict[str, Any]:
    cmd = session.mcp_command or [sys.executable, "-m", "rushes", "mcp"]
    return {"mcpServers": {SERVER: {"type": "stdio", "command": cmd[0], "args": list(cmd[1:])}}}


def build_argv(session: AgentSession, exe: str = "claude") -> list[str]:
    argv = [exe, "-p", "--output-format", "stream-json", "--verbose"]
    argv += ["--mcp-config", json.dumps(mcp_config(session)), "--strict-mcp-config"]
    argv += ["--tools", "", "--allowedTools", f"mcp__{SERVER}"]
    argv += ["--max-turns", str(int(session.max_turns)), "--no-session-persistence"]
    if session.model:
        argv += ["--model", session.model]
    return argv


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
    return ""


def parse_stream(lines: Iterable[str]) -> Iterator[AgentEvent]:
    """stream-json lines -> events. Blank lines are skipped; a line that is not a JSON object is an ``error`` event."""
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            yield AgentEvent("error", {"message": "not JSON", "line": line[:200]})
            continue
        if not isinstance(m, dict):
            yield AgentEvent("error", {"message": "not a JSON object", "line": line[:200]})
            continue
        t = m.get("type")
        if t == "system" and m.get("subtype") == "init":
            yield AgentEvent(
                "init",
                {k: m.get(k) for k in ("session_id", "model", "cwd")}
                | {"tools": list(m.get("tools") or []), "mcp_servers": list(m.get("mcp_servers") or [])},
            )
        elif t in ("assistant", "user"):
            for block in (m.get("message") or {}).get("content") or []:
                if not isinstance(block, dict):
                    continue
                b = block.get("type")
                if b == "text" and t == "assistant":
                    yield AgentEvent("text", {"text": block.get("text", "")})
                elif b == "tool_use":
                    name = block.get("name", "")
                    tool = name[len(PREFIX) :] if name.startswith(PREFIX) else None
                    yield AgentEvent(
                        "tool_use", {"id": block.get("id"), "name": name, "tool": tool, "input": block.get("input") or {}}
                    )
                elif b == "tool_result":
                    yield AgentEvent(
                        "tool_result",
                        {
                            "tool_use_id": block.get("tool_use_id"),
                            "is_error": bool(block.get("is_error")),
                            "text": _text_of(block.get("content")),
                        },
                    )
        elif t == "result":
            yield AgentEvent("result", {k: m.get(k) for k in ("subtype", "is_error", "num_turns", "result", "duration_ms")})
        else:
            yield AgentEvent("other", {"type": t, "subtype": m.get("subtype")})


class ClaudeCode:
    name = "claude-code"

    def __init__(self, exe: str = "claude"):
        self.exe = exe

    def unavailable(self) -> str | None:
        if shutil.which(self.exe) is None:
            return f"the `{self.exe}` program (Claude Code) is not on PATH"
        return None

    def run(self, session: AgentSession, on_event: Callable[[AgentEvent], None] | None = None) -> AgentResult:
        exe = shutil.which(self.exe)
        if exe is None:
            raise RushesError(
                "missing_tool",
                self.unavailable() or "",
                fix="install Claude Code and log in with `claude` once; Rushes never handles the login",
            )
        events: list[AgentEvent] = []
        p = subprocess.Popen(build_argv(session, exe), cwd=session.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert p.stdin is not None and p.stdout is not None
        finished = False
        try:
            writer = threading.Thread(target=_send, args=(p.stdin, session.prompt), daemon=True)
            writer.start()  # a thread, so an agent that talks before it has read its whole prompt cannot deadlock us
            for ev in parse_stream(p.stdout):
                events.append(ev)
                if on_event:
                    on_event(ev)
            finished = True
        finally:  # a failing consumer (or Ctrl-C) never leaves the agent running
            if not finished:
                p.terminate()
            p.stdout.close()
        rc = p.wait()
        writer.join(timeout=5)
        return _result(events, rc)


def _send(stdin: Any, text: str) -> None:
    """Write the prompt and close stdin; an agent that exits without reading it is not an error here (its output and
    exit code say why). close() after a failed flush still closes the pipe."""
    try:
        stdin.write(text)
    except BrokenPipeError:
        pass
    try:
        stdin.close()
    except BrokenPipeError:
        pass


def _result(events: list[AgentEvent], rc: int) -> AgentResult:
    res = next((e for e in reversed(events) if e.kind == "result"), None)
    calls = [{"tool": e.data["tool"] or e.data["name"], "input": e.data["input"]} for e in events if e.kind == "tool_use"]
    text = (res.data.get("result") if res else None) or "\n".join(e.data["text"] for e in events if e.kind == "text")
    error = None
    if res is None:
        error = f"the agent exited {rc} without a result message"
    elif res.data.get("is_error") or res.data.get("subtype") != "success":
        error = f"the agent stopped: {res.data.get('subtype')}"
    elif rc != 0:
        error = f"the agent exited {rc}"
    return AgentResult(ok=error is None, text=text or "", tool_calls=calls, events=events, error=error)
