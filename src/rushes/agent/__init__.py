"""The agent port (spike, v0.3 D1b): run the user's own agent CLI with Rushes exposed to it as tools.

An adapter launches an agent program the user installed and logged in to themselves (Claude Code first), gives it the
Rushes tools (``rushes mcp``, which wraps the CLI/JSON surface) and turns its output into ``AgentEvent``s. Rules every
adapter keeps:

- Rushes never reads, stores, proxies or logs a credential or token, and never shares a subscription: the agent
  program keeps its own login and inherits the environment untouched.
- No vendor code in core: adapters are imported only when selected (``rushes agent --adapter`` or ``RUSHES_AGENT``).
- Parity: every tool call is one `rushes ... --json` command line (``rushes.agent.tools``), so an agent session writes
  the same files as a headless run.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from ..contract import RushesError

DEFAULT_ADAPTER = "claude-code"
# name -> "module:Class"; imported lazily so selecting one adapter never loads another vendor's code
ADAPTERS: dict[str, str] = {
    "claude-code": "rushes.agent.claude_code:ClaudeCode",
    "fake": "rushes.agent.fake:FakeAgent",
}


@dataclass
class AgentSession:
    prompt: str
    cwd: Path
    max_turns: int = 8
    model: str | None = None
    mcp_command: list[str] | None = None  # how the agent starts the Rushes MCP server (default: this Python, -m rushes mcp)
    timeout_s: float = 3600.0  # the whole session; past it the agent's process group is stopped (SIGTERM, then SIGKILL)


@dataclass
class AgentEvent:
    kind: str  # init | text | tool_use | tool_result | result | error | other
    data: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, **self.data}


@dataclass
class AgentResult:
    ok: bool
    text: str
    tool_calls: list[dict[str, Any]]
    events: list[AgentEvent]
    error: str | None = None

    def summary(self, adapter: str) -> dict[str, Any]:
        return {
            "adapter": adapter,
            "ok": self.ok,
            "text": self.text,
            "tool_calls": self.tool_calls,
            "events": [e.as_dict() for e in self.events],
            "error": self.error,
        }


class AgentAdapter(Protocol):
    name: str

    def unavailable(self) -> str | None:
        """Why this adapter cannot run here (program not installed ...), or None."""

    def run(self, session: AgentSession, on_event: Callable[[AgentEvent], None] | None = None) -> AgentResult: ...


def get_adapter(name: str | None = None, **kwargs: Any) -> AgentAdapter:
    """The adapter named on the command line, else ``RUSHES_AGENT``, else Claude Code."""
    name = name or os.environ.get("RUSHES_AGENT") or DEFAULT_ADAPTER
    target = ADAPTERS.get(name)
    if target is None:
        raise RushesError(
            "usage",
            f"unknown agent adapter {name!r}; adapters: {', '.join(sorted(ADAPTERS))}",
            fix="rushes agent --adapter claude-code",
        )
    mod, cls = target.split(":")
    return getattr(importlib.import_module(mod), cls)(**kwargs)
