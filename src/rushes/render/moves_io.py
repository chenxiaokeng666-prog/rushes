"""Reading work/moves.json for the stages that follow the moves (render, camoverlay, captions, graphics, the draft).

Deliberately light: it imports only the artifact reader and the camera renderer, never the planner
(``rushes.picture.moves``) or the moves stage, so editing the planner does not re-key these stages; work/moves.json
itself, which they key on when it places a move, carries every change that matters to them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..artifacts import read_artifact
from .camera import Seg, move_segments

FILE = "moves.json"


def load_segments(ctx: Any) -> list[Seg]:
    """The camera moves of work/moves.json as renderer segments: empty without the file, with ``moves.style = off``
    or when nothing was placed."""
    f = ctx.w(FILE)
    if not f.exists():
        return []
    return move_segments(read_artifact(f, "moves").get("moves") or [])


def load_dissolves(ctx: Any) -> frozenset[int]:
    """The output frames that start a piece the previous one dissolves into (cut covers, work/moves.json
    ``dissolves``); empty without the file or a dissolve."""
    f = ctx.w(FILE)
    if not f.exists():
        return frozenset()
    return frozenset(int(d["f"]) for d in read_artifact(f, "moves").get("dissolves") or [])


def moves_input(ctx: Any) -> list[Path]:
    """``[work/moves.json]`` for the input list of a stage that follows the moves, when it places a move; else
    nothing, so ``moves.style = off`` leaves that stage's key as it was."""
    try:
        return [ctx.w(FILE)] if load_segments(ctx) or load_dissolves(ctx) else []
    except Exception:  # noqa: BLE001 - a broken artifact is reported when the stage reads it
        return [ctx.w(FILE)]
