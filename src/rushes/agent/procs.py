"""Child processes of an agent session: own process group, stopped as a group (SIGTERM, then SIGKILL after a grace).

Tool children (`rushes ...`) and the agent program each start in a new session, so stopping one also stops whatever
it started (ffmpeg, Node, the agent's MCP server). ``stop_all`` stops every live child; ``rushes mcp`` calls it when it
exits or is terminated. A ``rushes mcp`` that is SIGKILLed cannot do that: on Linux each tool child arms
PR_SET_PDEATHSIG (``rushes.agent.child``) and takes its whole group down when the server dies. Elsewhere (macOS,
Windows) such children run until their command finishes or its timeout would have passed; they are not stopped.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
from typing import Any

GRACE_S = 10.0  # the agent adapter's grace: SIGTERM to the agent's group, SIGKILL after this
SERVER_GRACE_S = 4.0  # `rushes mcp` stopping its tool children; shorter, so it finishes inside the adapter's grace

_LIVE: set[subprocess.Popen] = set()
_LOCK = threading.Lock()


def popen(argv: list[str], **kw: Any) -> subprocess.Popen:
    """Start ``argv`` in its own process group and remember it until it is reaped."""
    if os.name == "posix":
        kw["start_new_session"] = True
    else:  # pragma: no cover - Windows
        kw["creationflags"] = kw.get("creationflags", 0) | subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
    p = subprocess.Popen(argv, **kw)
    with _LOCK:
        _LIVE.add(p)
    return p


def forget(p: subprocess.Popen) -> None:
    with _LOCK:
        _LIVE.discard(p)


def stop_group(p: subprocess.Popen, grace: float = GRACE_S) -> None:
    """SIGTERM the child's process group, then SIGKILL the group once the leader has exited or ``grace`` seconds have
    passed, whichever is first. The group is signalled even when the leader already exited (members it left behind
    still hold the group); a group with no members left is ignored (ESRCH)."""
    try:
        _signal(p, signal.SIGTERM)
        try:
            p.wait(grace)
        except subprocess.TimeoutExpired:
            pass
        _signal(p, getattr(signal, "SIGKILL", signal.SIGTERM))
        p.wait()
    finally:
        forget(p)


def _signal(p: subprocess.Popen, sig: int) -> None:
    try:
        if os.name == "posix":
            os.killpg(p.pid, sig)
        elif sig == signal.SIGTERM:  # pragma: no cover - Windows
            p.terminate()
        else:  # pragma: no cover
            p.kill()
    except (ProcessLookupError, PermissionError):
        pass


def reap_group(p: subprocess.Popen) -> None:
    """SIGKILL what is left of ``p``'s group after the leader exited normally (no-op when the group is empty)."""
    _signal(p, getattr(signal, "SIGKILL", signal.SIGTERM))


def live() -> list[subprocess.Popen]:
    with _LOCK:
        return [p for p in _LIVE if p.poll() is None]


def stop_all(grace: float = SERVER_GRACE_S) -> None:
    threads = [threading.Thread(target=stop_group, args=(p, grace), daemon=True) for p in live()]
    for t in threads:
        t.start()
    for t in threads:
        t.join(grace + 5)
