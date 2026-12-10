"""Small bounded ordered thread pool for independent per-frame CPU work."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

_In = TypeVar("_In")
_Out = TypeVar("_Out")
_Prepared = TypeVar("_Prepared")
_Resolved = TypeVar("_Resolved")

PENDING_PER_WORKER = 2


def frame_workers(configured: int | None = None, *, reserve: int = 1) -> int:
    """Affinity/cgroup-aware worker count shared by skin and bokeh; environment remains a compatibility override."""
    from .compute import thread_count

    try:
        import os

        asked = int(os.environ.get("RUSHES_FRAME_THREADS", "0")) if configured in (None, 0) else int(configured)
    except ValueError:
        asked = 0
    return thread_count(asked, reserve=reserve)


def frame_pool_pending(item_bytes: int, budget_bytes: int, *, workers: int | None = None) -> int:
    """Pending-item cap that fits a byte budget, never above the normal two items per worker."""
    nworkers = frame_workers() if workers is None else max(1, int(workers))
    by_count = nworkers * PENDING_PER_WORKER
    by_bytes = max(1, int(budget_bytes) // max(1, int(item_bytes)))
    return min(by_count, by_bytes)


def ordered_frame_pool(
    source: Iterable[_In],
    prepare: Callable[[_In], _Out],
    *,
    workers: int | None = None,
    max_pending: int | None = None,
    thread_name_prefix: str = "rushes-frame",
) -> Iterator[_Out]:
    """Apply ``prepare`` in parallel and yield in source order, with at most two pending frames per worker.

    The bound covers running work and completed results waiting behind an earlier frame.  It keeps full-resolution
    frame arrays bounded without making a slow frame reorder the encode stream.
    """
    nworkers = frame_workers() if workers is None else max(1, int(workers))
    bound = nworkers * PENDING_PER_WORKER if max_pending is None else max(1, int(max_pending))
    with ThreadPoolExecutor(nworkers, thread_name_prefix=thread_name_prefix) as pool:
        pending = deque()
        for item in source:
            pending.append(pool.submit(prepare, item))
            if len(pending) < bound:
                continue
            yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def ordered_frame_pipeline(
    source: Iterable[_In],
    prepare: Callable[[_In], _Prepared],
    ordered: Callable[[_Prepared], _Resolved],
    finish: Callable[[_Resolved], _Out],
    *,
    workers: int | None = None,
    thread_name_prefix: str = "rushes-frame",
) -> Iterator[_Out]:
    """Two parallel phases around an ordered state update, bounded to the same two frames per worker.

    Skin uses this for spatial correction -> temporal carry -> frame materialisation. Work is chunked at the memory
    bound: each phase is parallel, while ``ordered`` sees results strictly in source order.
    """
    nworkers = frame_workers() if workers is None else max(1, int(workers))
    bound = nworkers * PENDING_PER_WORKER
    iterator = iter(source)
    with ThreadPoolExecutor(nworkers, thread_name_prefix=thread_name_prefix) as pool:
        while True:
            prepared = []
            for _ in range(bound):
                try:
                    item = next(iterator)
                except StopIteration:
                    break
                prepared.append(pool.submit(prepare, item))
            if not prepared:
                break
            resolved = [ordered(future.result()) for future in prepared]
            del prepared  # futures otherwise retain the pre-carry arrays through the materialisation phase
            finished = deque(pool.submit(finish, item) for item in resolved)
            del resolved
            while finished:
                yield finished.popleft().result()
