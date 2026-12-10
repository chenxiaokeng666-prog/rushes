"""The stage graph and the DAG executor (ADR 0017).

The graph is derived, never written by hand: stage B depends on stage A when one of B's declared ``needs`` (run-folder
artefacts, globs allowed) matches one of A's ``outputs`` or ``writes``. ``Executor`` runs a graph: a stage starts as
soon as every dependency has finished, on the lane its placement names, while the lane has a free slot and the memory
budget has room. A failed stage cancels its dependants (transitively) and nothing else.

This module knows nothing of stages, profiles or events: ``rushes.pipeline`` supplies the declarations, the placement
and the function that runs one stage, so the executor's properties are tested on random graphs (tests/test_sched.py).
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable, Mapping

# ------------------------------------------------------------------------------------------------- globs


@functools.lru_cache(maxsize=4096)
def _glob_re(pat: str) -> re.Pattern:
    """``**`` matches across folders, ``*`` within one path part, ``?`` one character."""
    out = []
    i = 0
    while i < len(pat):
        if pat.startswith("**", i):
            out.append(".*")
            i += 2
        elif pat[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pat[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pat[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def matches(pat: str, path: str) -> bool:
    """True when the run-folder relative ``path`` matches the glob ``pat``."""
    return bool(_glob_re(pat).match(path))


def _sample(pat: str) -> str:
    """A concrete path the glob matches (``**`` -> ``x/y``, ``*`` and ``?`` -> ``x``)."""
    return pat.replace("**", "x/y").replace("*", "x").replace("?", "x")


def overlap(a: str, b: str) -> bool:
    """True when the globs ``a`` and ``b`` can name the same file (exact for the literal and simple patterns the
    declarations use: one of them matches a sample of the other)."""
    return a == b or matches(a, _sample(b)) or matches(b, _sample(a))


# ------------------------------------------------------------------------------------------------- the graph


def derive_deps(needs: Mapping[str, Iterable[str]], makes: Mapping[str, Iterable[str]]) -> dict[str, set[str]]:
    """``stage -> the stages it depends on``: B depends on A (A != B) when a need of B overlaps a file A makes."""
    mk = {a: list(m) for a, m in makes.items()}
    out: dict[str, set[str]] = {}
    for b, nb in needs.items():
        nb = list(nb)
        out[b] = {a for a, ma in mk.items() if a != b and any(overlap(n, m) for n in nb for m in ma)}
    return out


def topo_order(deps: Mapping[str, Iterable[str]], order: list[str] | None = None) -> list[str]:
    """A topological order of ``deps`` (dependencies first); ties go to ``order`` (then name). ValueError on a cycle."""
    rank = {n: i for i, n in enumerate(order or [])}
    key = lambda n: (rank.get(n, len(rank)), n)  # noqa: E731
    left = {n: set(d) & set(deps) for n, d in deps.items()}
    out: list[str] = []
    while left:
        ready = sorted((n for n, d in left.items() if not d), key=key)
        if not ready:
            raise ValueError(f"the stage graph has a cycle among {sorted(left)}")
        n = ready[0]
        out.append(n)
        del left[n]
        for d in left.values():
            d.discard(n)
    return out


def ancestors(deps: Mapping[str, Iterable[str]], name: str) -> set[str]:
    seen: set[str] = set()
    todo = list(deps.get(name, ()))
    while todo:
        a = todo.pop()
        if a not in seen:
            seen.add(a)
            todo.extend(deps.get(a, ()))
    return seen


def descendants(deps: Mapping[str, Iterable[str]], name: str) -> set[str]:
    rev: dict[str, set[str]] = {}
    for b, ds in deps.items():
        for a in ds:
            rev.setdefault(a, set()).add(b)
    return ancestors(rev, name)


def restrict(deps: Mapping[str, Iterable[str]], names: Iterable[str]) -> dict[str, set[str]]:
    """The graph on ``names`` only: B waits for every A in ``names`` it reaches through stages outside the set too."""
    keep = list(names)
    s = set(keep)
    return {b: ancestors(deps, b) & s for b in keep}
