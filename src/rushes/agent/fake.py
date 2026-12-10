"""Fake adapter for tests and dry runs: plays a script of tool calls through a real MCP client against `rushes mcp`.

No model is involved. It starts the Rushes MCP server the way an agent program would (a stdio child), lists the
tools, calls each scripted ``(tool, arguments)`` in order and reports the same events a real adapter does. A failed
tool call stops the script (``ok`` false). Needs the MCP SDK (the ``agent`` extra).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

from ..contract import RushesError
from . import AgentEvent, AgentResult, AgentSession

# the server child inherits the SDK's safe default environment plus Rushes' own settings (cache, models, ...)
_PASS_PREFIXES = ("RUSHES_", "XDG_")


class FakeAgent:
    name = "fake"

    def __init__(
        self,
        script: list[tuple[str, dict]] | None = None,
        server_command: list[str] | None = None,
        pass_env: list[str] | tuple[str, ...] = (),
    ):
        self.script = [(str(t), dict(a or {})) for t, a in (script or [])]
        self.server_command = server_command
        self.pass_env = tuple(pass_env)  # extra variable names for the server (tests: PYTHONPATH for an audit hook)

    @classmethod
    def from_file(cls, path: Path, **kw: Any) -> FakeAgent:
        """A JSON list of [tool, arguments] calls, or {"calls": [...], "pass_env": [names]}."""
        data = json.loads(Path(path).read_text())
        if isinstance(data, dict):
            kw.setdefault("pass_env", data.get("pass_env") or ())
            data = data.get("calls") or []
        return cls([(t, a) for t, a in data], **kw)

    def unavailable(self) -> str | None:
        try:
            import mcp  # noqa: F401, PLC0415
        except ImportError:
            return 'the MCP SDK is not installed (pip install "rushes[agent]")'
        return None

    def run_session(self, cwd: Path, on_event: Callable[[AgentEvent], None] | None = None) -> AgentResult:
        return self.run(AgentSession(prompt="", cwd=Path(cwd)), on_event)

    def run(self, session: AgentSession, on_event: Callable[[AgentEvent], None] | None = None) -> AgentResult:
        why = self.unavailable()
        if why:
            raise RushesError("missing_tool", why, fix='pip install "rushes[agent]"')
        import anyio  # noqa: PLC0415

        events: list[AgentEvent] = []

        def emit(ev: AgentEvent) -> None:
            events.append(ev)
            if on_event:
                on_event(ev)

        cmd = self.server_command or session.mcp_command or [sys.executable, "-m", "rushes", "mcp", "--root", str(session.cwd)]
        try:
            error = anyio.run(self._play_within, session.timeout_s, cmd, Path(session.cwd), emit)
        except TimeoutError:
            error = f"the session did not finish within {session.timeout_s:g} s and was stopped"
            emit(AgentEvent("error", {"message": error}))
        except Exception as e:  # noqa: BLE001  (a broken server or pipe is the session's failure, reported, not raised)
            error = f"MCP session failed: {e}"
            emit(AgentEvent("error", {"message": error}))
        calls = [{"tool": e.data["tool"], "input": e.data["input"]} for e in events if e.kind == "tool_use"]
        emit(
            AgentEvent(
                "result",
                {"subtype": "success" if error is None else "error", "is_error": error is not None, "num_turns": len(calls)},
            )
        )
        return AgentResult(ok=error is None, text=f"{len(calls)} tool call(s)", tool_calls=calls, events=events, error=error)

    async def _play_within(self, timeout_s: float, *args: Any) -> str | None:
        import anyio  # noqa: PLC0415

        with anyio.fail_after(timeout_s):
            return await self._play(*args)

    async def _play(self, cmd: list[str], cwd: Path, emit: Callable[[AgentEvent], None]) -> str | None:
        from mcp import ClientSession  # noqa: PLC0415
        from mcp.client.stdio import StdioServerParameters, get_default_environment, stdio_client  # noqa: PLC0415

        # only the names are scanned; only Rushes' own variables are read
        env = get_default_environment() | {
            k: os.environ[k] for k in list(os.environ) if k.startswith(_PASS_PREFIXES) or k in self.pass_env
        }
        params = StdioServerParameters(command=cmd[0], args=list(cmd[1:]), env=env, cwd=str(cwd))
        async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
            await s.initialize()
            tools = sorted(t.name for t in (await s.list_tools()).tools)
            emit(AgentEvent("init", {"tools": tools, "mcp_servers": [{"name": "rushes", "status": "connected"}]}))
            for i, (tool, args) in enumerate(self.script):
                emit(AgentEvent("tool_use", {"id": f"fake_{i}", "name": tool, "tool": tool, "input": args}))
                r = await s.call_tool(tool, args)
                text = "".join(getattr(c, "text", "") for c in getattr(r, "content", []) or [])
                env_ = getattr(r, "structured_content", None) or _json(text)
                err = bool(getattr(r, "is_error", False))
                emit(AgentEvent("tool_result", {"tool_use_id": f"fake_{i}", "is_error": err, "text": text, "envelope": env_}))
                if err:
                    return f"tool {tool} failed: {(env_ or {}).get('error') or text[:200]}"
        return None


def _json(text: str) -> dict | None:
    try:
        v = json.loads(text)
    except json.JSONDecodeError:
        return None
    return v if isinstance(v, dict) else None
