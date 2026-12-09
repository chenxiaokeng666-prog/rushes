"""`rushes mcp`: the Rushes tools over MCP on stdio (needs the optional extra: pip install "rushes[agent]").

stdio only: the server opens no port and serves exactly the agent process that started it. Each tool call runs its
`rushes ... --json` command line in a worker thread (``tools.call_tool``) and returns the envelope as JSON text and as
structured content; a failed command is an MCP tool error carrying the same envelope.
"""

from __future__ import annotations

import json
from typing import Any

from .. import __version__
from ..contract import RushesError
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


def build_server() -> Any:
    anyio, types, Server, _ = _sdk()

    async def list_tools(ctx: Any, params: Any) -> Any:
        return types.ListToolsResult(
            tools=[types.Tool(name=t["name"], description=t["description"], input_schema=t["inputSchema"]) for t in tool_table()]
        )

    async def call(ctx: Any, params: Any) -> Any:
        env = await anyio.to_thread.run_sync(call_tool, params.name, dict(params.arguments or {}))
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(env, default=str))],
            structured_content=env,
            is_error=not env.get("ok", False),
        )

    return Server("rushes", version=__version__, instructions=INSTRUCTIONS, on_list_tools=list_tools, on_call_tool=call)


def serve() -> None:
    """Serve on stdin/stdout until the client closes the pipe."""
    anyio, _, _, stdio_server = _sdk()
    server = build_server()

    async def main() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(main)
