"""Composite windows: the output split wherever the set of active overlays changes (ADR 0006 decision 4).

Every edge is a frame index at the output rate, so windows tile ``[0, round(runtime * fps))`` exactly and an overlay
is either active for a whole window or not at all.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    out0: float
    out1: float
    f0: int
    f1: int
    overlays: tuple[str, ...]  # overlay ids active in the whole window, bottom to top (z, then id)

    @property
    def frames(self) -> int:
        return self.f1 - self.f0


def overlay_frames(o: dict, fps: float, n: int) -> tuple[int, int]:
    """An overlay's output frame range ``[a, b)``, clipped to ``[0, n]`` (empty when ``b <= a``)."""
    a = min(n, max(0, round(float(o["out0"]) * fps)))
    b = min(n, max(0, round(float(o["out1"]) * fps)))
    return a, b


def split_windows(runtime: float, fps: float, overlays: list[dict]) -> list[Window]:
    """Contiguous, non-overlapping windows covering the runtime; a new window starts only where the active set changes."""
    n = round(runtime * fps)
    if n <= 0:
        return []
    spans: dict[str, tuple[int, int, int]] = {}
    edges = {0, n}
    for o in overlays:
        a, b = overlay_frames(o, fps, n)
        if b > a:
            spans[str(o["id"])] = (a, b, int(o.get("z", 0) or 0))
            edges |= {a, b}
    cuts = sorted(edges)
    runs: list[list] = []
    for a, b in zip(cuts, cuts[1:]):
        active = tuple(i for _z, i in sorted((z, i) for i, (x, y, z) in spans.items() if x <= a and b <= y))
        if runs and runs[-1][2] == active:
            runs[-1][1] = b
        else:
            runs.append([a, b, active])
    return [Window(a / fps, b / fps, a, b, act) for a, b, act in runs]


def limit_runs(windows: list[Window], edges: list[int], fps: float, max_runs: int = 8) -> list[Window]:
    """Split windows further at piece edges so none reads more than ``max_runs`` pieces (each piece is one decoder).

    Captions and overlays are stamped in output time, so any split at a frame edge renders the same picture."""
    if max_runs < 1:
        raise ValueError("max_runs must be at least 1")
    out: list[Window] = []
    for w in windows:
        inner = [e for e in sorted(set(edges)) if w.f0 < e < w.f1]
        cuts = [w.f0] + inner[max_runs - 1 :: max_runs] + [w.f1]
        out += [Window(a / fps, b / fps, a, b, w.overlays) for a, b in zip(cuts, cuts[1:]) if b > a]
    return out
