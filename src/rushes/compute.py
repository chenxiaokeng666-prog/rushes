"""CPU availability and pool sizing shared by every compute-heavy stage."""

from __future__ import annotations

import math
import os
from pathlib import Path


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
        return max(1, min(allowed, asked))
    kept = max(0, int(reserve or 0))
    return max(1, allowed - min(kept, max(0, allowed - 1)))
