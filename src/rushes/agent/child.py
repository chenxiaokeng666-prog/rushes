"""Entry point of an agent tool child: `python -m rushes.agent.child --parent PID <rushes argv>`.

It runs exactly `rushes <argv>` (``rushes.cli.main``), so a tool call and a headless run share one code path, with
two session settings an agent cannot change:

- ``RUSHES_PROFILE_SEARCH=builtin,user``: profiles and hardware presets come only from the built-in folder and the
  user's own config folder (never ``./profiles``, ``--profile-path`` dirs or ``RUSHES_PROFILE_PATH``);
- ``RUSHES_AGENT_GUARD=1``: a profile layer that is not built in may not set network or credential keys
  (``profiles.AGENT_GUARDED``).

On Linux it also arms PR_SET_PDEATHSIG: if the parent (``rushes mcp``) dies, even by SIGKILL, this child kills its
whole process group (itself, ffmpeg, ...). On other systems this step is skipped (see ``procs``).

Plugin engines run in their own session, outside this group. A SIGTERM (a cancelled or timed-out call) SIGKILLs
every live plugin group before the child exits; a SIGKILLed child still takes each plugin down through the plugin's
own PR_SET_PDEATHSIG (``engines.subprocess_adapter``), though not what a plugin started in turn.
"""

from __future__ import annotations

import os
import signal
import sys

PDEATH_SIGNAL = getattr(signal, "SIGUSR1", None)


def _group_kill(signum: int, frame: object) -> None:
    os.killpg(0, signal.SIGKILL)


def _on_term(signum: int, frame: object) -> None:
    from ..engines.subprocess_adapter import kill_live  # noqa: PLC0415

    try:
        kill_live()
    finally:
        os._exit(128 + signum)


def arm(parent: int) -> bool:
    """Die with the parent (Linux): the parent's death sends PDEATH_SIGNAL, whose handler SIGKILLs this group."""
    if not sys.platform.startswith("linux") or PDEATH_SIGNAL is None:
        return False
    import ctypes  # noqa: PLC0415

    signal.signal(PDEATH_SIGNAL, _group_kill)
    libc = ctypes.CDLL(None, use_errno=True)
    PR_SET_PDEATHSIG = 1
    if libc.prctl(PR_SET_PDEATHSIG, int(PDEATH_SIGNAL), 0, 0, 0) != 0:
        return False
    if os.getppid() != parent:  # the parent died before prctl: nobody will send the signal
        _group_kill(int(PDEATH_SIGNAL), None)
    return True


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] != "--parent":
        sys.stderr.write("usage: python -m rushes.agent.child --parent PID <rushes argv>\n")
        return 2
    signal.signal(signal.SIGTERM, _on_term)
    arm(int(argv[1]))
    os.environ["RUSHES_PROFILE_SEARCH"] = "builtin,user"
    os.environ["RUSHES_AGENT_GUARD"] = "1"
    from ..cli import main as rushes_main  # noqa: PLC0415

    return rushes_main(argv[2:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
