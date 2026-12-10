"""CPU availability and pool sizing shared by every compute-heavy stage."""

from __future__ import annotations

import math
import os
from contextlib import AbstractContextManager, ContextDecorator
from contextvars import ContextVar, Token
from pathlib import Path
from typing import overload

_STAGE_SHARE: ContextVar[int | None] = ContextVar("rushes_compute_share", default=None)


class _Share(ContextDecorator):
    def __init__(self, threads: int):
        self.threads = max(1, int(threads))
        self.token: Token | None = None

    def __enter__(self) -> int:
        parent = _STAGE_SHARE.get()
        self.threads = min(self.threads, parent) if parent is not None else self.threads
        self.token = _STAGE_SHARE.set(self.threads)
        return self.threads

    def __exit__(self, *exc: object) -> None:
        assert self.token is not None
        _STAGE_SHARE.reset(self.token)


@overload
def share(*, default: int | None = None) -> int: ...


@overload
def share(threads: int, *, default: int | None = None) -> AbstractContextManager[int]: ...


def share(threads: int | None = None, *, default: int | None = None) -> int | AbstractContextManager[int]:
    """Get this stage's CPU share, or temporarily install a (parent-capped) share.

    The scheduler installs one share around a stage. Nested code receives that value through
    :func:`thread_count` or divides it explicitly with :func:`split`.
    """
    if threads is not None:
        return _Share(threads)
    current = _STAGE_SHARE.get()
    return current if current is not None else (thread_count() if default is None else max(1, int(default)))


def split(weights: tuple[int | float, ...] | list[int | float], *, total: int | None = None) -> tuple[int, ...]:
    """Divide a CPU share proportionally into deterministic integer sub-shares.

    Every live component needs one thread. If a tiny share has fewer threads than components, the fixed excess is
    the small coordination reserve; otherwise the returned values sum exactly to ``total``.
    """
    values = tuple(max(0.0, float(w)) for w in weights)
    if not values:
        return ()
    if not any(values):
        values = (1.0,) * len(values)
    budget = max(1, int(share() if total is None else total))
    if budget <= len(values):
        return (1,) * len(values)
    weight = sum(values)
    raw = [budget * w / weight for w in values]
    allotted = [max(1, math.floor(v)) for v in raw]
    while sum(allotted) < budget:
        i = max(range(len(values)), key=lambda n: (raw[n] - allotted[n], -n))
        allotted[i] += 1
    while sum(allotted) > budget:
        i = min((n for n in range(len(values)) if allotted[n] > 1), key=lambda n: (raw[n] - allotted[n], n))
        allotted[i] -= 1
    return tuple(allotted)


def affinity_cpus() -> set[int]:
    """CPUs this process may run on (the host count on platforms without affinity)."""
    try:
        return set(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return set(range(max(1, os.cpu_count() or 1)))


def cgroup_quota(proc_cgroup: str | Path = "/proc/self/cgroup", cgroup_root: str | Path = "/sys/fs/cgroup") -> float | None:
    """The cgroup-v2 ``cpu.max`` quota in CPUs, including a systemd slice quota; None means unlimited/unknown."""
    try:
        lines = Path(proc_cgroup).read_text().splitlines()
        rel = next(line.split("::", 1)[1] for line in lines if line.startswith("0::"))
        parts = Path(rel.lstrip("/")).parts
        root = Path(cgroup_root)
        limits: list[float] = []
        # A parent slice may be tighter than the leaf cgroup, so inspect every ancestor.
        for n in range(len(parts) + 1):
            path = root.joinpath(*parts[:n], "cpu.max")
            try:
                quota, period, *_ = path.read_text().split()
                if quota != "max" and float(period) > 0:
                    limits.append(float(quota) / float(period))
            except (OSError, ValueError):
                continue
        return min(limits) if limits else None
    except (OSError, StopIteration, ValueError):
        return None


_AUTO = object()


def available_cores(*, affinity: set[int] | None = None, quota: float | None | object = _AUTO) -> int:
    """Whole CPUs available to Rushes after affinity and cgroup quota constraints."""
    cpus = len(affinity_cpus() if affinity is None else affinity)
    q = cgroup_quota() if quota is _AUTO else quota
    if q is not None:
        cpus = min(cpus, max(1, math.floor(q)))
    return max(1, cpus)


def thread_count(configured: int | float | None = 0, *, reserve: int | float = 1) -> int:
    """Pool size: allowed CPUs less a small reserve, or an explicit (still quota-capped) override."""
    allowed = available_cores()
    asked = max(0, int(configured or 0))
    if asked:
        result = max(1, min(allowed, asked))
    else:
        kept = max(0, int(reserve or 0))
        result = max(1, allowed - min(kept, max(0, allowed - 1)))
    current = _STAGE_SHARE.get()
    return min(result, current) if current is not None else result
