"""`rushes mcp`: the Rushes tools over MCP on stdio (needs the optional extra: pip install "rushes[agent]").

stdio only: the server opens no port and serves exactly the agent process that started it. Each tool call runs its
`rushes ... --json` command line in a worker thread (``tools.call_tool``) and returns the envelope as JSON text and as
structured content; a failed command is an MCP tool error carrying the same envelope.

The session root (``--root``, default the current folder) confines every path argument. Tool children write their
logs to this server's stderr. A cancelled call stops its child's process group; when the server exits (the client
closed the pipe) or gets SIGTERM, every running child is stopped the same way (SIGTERM, SIGKILL after a grace).
"""

from __future__ import annotations

import json
import os
import signal
import threading
from pathlib import Path
from typing import Any

from .. import __version__
from ..contract import RushesError
from . import procs
from .tools import call_tool, tool_table

INSTRUCTIONS = (
    "Rushes turns raw footage into a finished video. Every tool is one `rushes ... --json` command and returns its JSON "
    "envelope {rushes_json, command, ok, data, error, warnings}; on failure error.fix says what to do. Start with "
    "rushes_contract or rushes_stages, run with rushes_run (cached), check rushes_qa_result."
)


def _sdk() -> Any:
    try:
        import anyio  # noqa: PLC0415
        from mcp import types  # noqa: PLC0415
        from mcp.server.lowlevel import Server  # noqa: PLC0415
        from mcp.server.stdio import stdio_server  # noqa: PLC0415
    except ImportError as e:
        raise RushesError(
            "missing_tool", f"rushes mcp needs the MCP SDK ({e.name} is not installed)", fix='pip install "rushes[agent]"'
        ) from None
    return anyio, types, Server, stdio_server


def build_server(root: Path | None = None) -> Any:
    anyio, types, Server, _ = _sdk()
    root = (root or Path.cwd()).resolve()

    async def list_tools(ctx: Any, params: Any) -> Any:
        return types.ListToolsResult(
            tools=[types.Tool(name=t["name"], description=t["description"], input_schema=t["inputSchema"]) for t in tool_table()]
        )

    async def call(ctx: Any, params: Any) -> Any:
        started: list[Any] = []

        def work() -> dict:
            return call_tool(params.name, dict(params.arguments or {}), root=root, on_start=started.append)

        try:
            env = await anyio.to_thread.run_sync(work, abandon_on_cancel=True)
        except anyio.get_cancelled_exc_class():
            for p in started:  # the client cancelled the call: stop that child's group, not the server
                threading.Thread(target=procs.stop_group, args=(p,), daemon=True).start()
            raise
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(env, default=str))],
            structured_content=env,
            is_error=not env.get("ok", False),
        )

    return Server("rushes", version=__version__, instructions=INSTRUCTIONS, on_list_tools=list_tools, on_call_tool=call)


def serve(root: Path | None = None) -> None:
    """Serve on stdin/stdout until the client closes the pipe; running tool children never outlive the server."""
    anyio, _, _, stdio_server = _sdk()
    server = build_server(root)

    def shut_down(code: int) -> None:
        procs.stop_all()  # SERVER_GRACE_S: inside the agent adapter's grace before it SIGKILLs our group
        os._exit(code)

    def on_term(signum: int, frame: Any) -> None:  # no work in the handler: hand it to a thread
        threading.Thread(target=shut_down, args=(128 + signum,), daemon=True).start()

    signal.signal(signal.SIGTERM, on_term)

    async def main() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    try:
        anyio.run(main)
    finally:
        procs.stop_all()
