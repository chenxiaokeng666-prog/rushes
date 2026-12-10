"""Small bounded ordered thread pool for independent per-frame CPU work."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

_In = TypeVar("_In")
_Out = TypeVar("_Out")
_Prepared = TypeVar("_Prepared")
_Resolved = TypeVar("_Resolved")

DEFAULT_WORKERS = 6
PENDING_PER_WORKER = 2


def frame_workers() -> int:
    """Frame worker count shared by skin and bokeh; ``RUSHES_FRAME_THREADS`` overrides the six-thread default."""
    try:
        asked = int(os.environ.get("RUSHES_FRAME_THREADS", "0"))
    except ValueError:
        asked = 0
    return max(1, asked or min(DEFAULT_WORKERS, os.cpu_count() or 1))


def ordered_frame_pool(
    source: Iterable[_In],
    prepare: Callable[[_In], _Out],
    *,
    workers: int | None = None,
    thread_name_prefix: str = "rushes-frame",
) -> Iterator[_Out]:
    """Apply ``prepare`` in parallel and yield in source order, with at most two pending frames per worker.

    The bound covers running work and completed results waiting behind an earlier frame.  It keeps full-resolution
    frame arrays bounded without making a slow frame reorder the encode stream.
    """
    nworkers = frame_workers() if workers is None else max(1, int(workers))
    with ThreadPoolExecutor(nworkers, thread_name_prefix=thread_name_prefix) as pool:
        pending = deque()
        for item in source:
            pending.append(pool.submit(prepare, item))
            if len(pending) < nworkers * PENDING_PER_WORKER:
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
