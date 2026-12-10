"""The stage graph and the DAG executor (ADR 0020).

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
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace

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


# ------------------------------------------------------------------------------------------------- the executor


@dataclass(frozen=True)
class Placement:
    """Where a stage runs: ``lane`` (``cpu``, ``gpu:<backend>``, ``remote:<machine>``) and the memory it claims on this
    machine. ``free``: needs no slot (a skipped or switched-off stage writes an empty record and runs nothing)."""

    lane: str
    mem_gb: float = 0.0
    free: bool = False
    cost: int = 1
    threads: int = 0
    mem_per_thread_gb: float = 0.0


@dataclass
class Outcome:
    ok: bool
    failed: str | None  # the first stage that failed (None when ok)
    states: dict[str, str] = field(default_factory=dict)  # stage -> done | failed | cancelled | pending


def lane_kind(lane: str) -> str:
    return lane.split(":", 1)[0]


PLACEMENT_SAY_S = 1.0  # a placement slower than this (a remote probe) shows as waiting on "placement"
PLACEMENT_BATCH_S = 0.02  # coalesce ordinary fast placements before dividing the finite CPU share


class Executor:
    """Run a stage graph. ``run_one(name, placement) -> bool`` runs a stage (in a worker thread; in the calling thread
    when ``serial``) and says whether it succeeded; an exception counts as a failure and is re-raised by ``run`` once
    the running stages have ended (except KeyboardInterrupt in the calling thread, re-raised at once).

    ``slots(lane)`` is how many stages a lane runs at once; ``budget_gb`` the memory every running stage's placement
    shares (a stage larger than the budget runs when nothing else does). ``serial`` runs one stage at a time in
    ``names`` order and stops at the first failure (the pre-0020 behaviour). ``on_state(name, state, placement,
    waits_on)`` hears every change (``waiting`` with what it waits on, ``running``, ``done``, ``failed``,
    ``cancelled``); ``missing(name)`` lists what a stage that is not ready yet waits for (default: its dependencies).
    """

    def __init__(
        self,
        names: list[str],
        deps: Mapping[str, Iterable[str]],
        place: Callable[[str], Placement],
        run_one: Callable[[str, Placement], bool],
        *,
        slots: Callable[[str], int] = lambda lane: 1,
        budget_gb: float = float("inf"),
        budget_threads: int | None = None,
        serial: bool = False,
        on_state: Callable[[str, str, Placement | None, list[str]], None] | None = None,
        missing: Callable[[str, set[str]], list[str]] | None = None,
        poll_s: float = 0.25,
        thread_init: Callable[[], None] | None = None,
    ):
        self.names = list(names)
        self.deps = {n: set(deps.get(n, ())) & set(self.names) for n in self.names}
        self.place = place
        self.run_one = run_one
        self.slots = slots
        self.budget_gb = budget_gb
        self.budget_threads = None if budget_threads is None else max(1, int(budget_threads))
        self.serial = serial
        self.on_state = on_state or (lambda *a: None)
        self.missing = missing or (lambda n, waiting_for: sorted(waiting_for))
        self.poll_s = poll_s
        self.thread_init = thread_init or (lambda: None)
        self.state = dict.fromkeys(self.names, "pending")
        self._threads: list[threading.Thread] = []  # every stage and placement thread (stop() joins them)
        self._stopping = False
        self._cv = threading.Condition()
        self._running: dict[str, Placement] = {}
        self._errors: list[BaseException] = []
        self._said: dict[str, tuple] = {}
        self._placed: dict[str, Placement] = {}
        self._lanes: dict[str, Placement] = {}  # a stage's lane after a relane
        self._moving: set[str] = set()  # running stages waiting for admission on their new lane
        self._placing: dict[str, float] = {}  # placements computing in their own thread (a probe may take minutes)
        self.failed: str | None = None

    # -------------------------------------------------------------------------------------------- helpers
    def _say(self, name: str, state: str, pl: Placement | None, waits: list[str]) -> None:
        sig = (state, pl.lane if pl else None, tuple(waits))
        if self._said.get(name) == sig:
            return
        self._said[name] = sig
        self.on_state(name, state, pl, waits)

    def _finish(self, name: str, ok: bool) -> None:
        self.state[name] = "done" if ok else "failed"
        if not ok and self.failed is None:
            self.failed = name

    def _cancel_blocked(self) -> None:
        changed = True
        while changed:
            changed = False
            for n in self.names:
                if self.state[n] == "pending" and any(self.state[d] in ("failed", "cancelled") for d in self.deps[n]):
                    self.state[n] = "cancelled"
                    self._say(n, "cancelled", None, sorted(d for d in self.deps[n] if self.state[d] != "done"))
                    changed = True

    def _admit(self, pl: Placement, running: Mapping[str, Placement] | None = None) -> str | None:
        """None when ``pl`` may start now, else what it waits for (``slot:<lane>`` or ``memory``)."""
        if pl.free:
            return None
        busy = [p for p in (running or self._running).values() if not p.free]
        if sum(1 for p in busy if p.lane == pl.lane) >= max(1, int(self.slots(pl.lane))):
            return f"slot:{pl.lane}"
        if self.budget_threads is not None and sum(p.threads for p in busy) + max(1, pl.threads) > self.budget_threads:
            return "compute"
        used = sum(p.mem_gb for p in busy)
        if busy and used + pl.mem_gb > self.budget_gb:
            return "memory"
        return None

    def _claim(self, pl: Placement, threads: int) -> Placement:
        if self.budget_threads is None or pl.free:
            return pl
        n = max(1, int(threads))
        mem = pl.mem_gb + max(0, n - 1) * max(0.0, pl.mem_per_thread_gb)
        return replace(pl, threads=n, mem_gb=mem)

    def _allocate(self, candidates: list[tuple[str, Placement]]) -> list[tuple[str, Placement]]:
        """Give a concurrently admitted batch the unclaimed CPU tokens, weighted by placement cost."""
        if self.budget_threads is None:
            return candidates
        from .compute import split  # local: scheduling policy, never stage output identity

        free = [(n, p) for n, p in candidates if p.free]
        used = sum(p.threads for p in self._running.values() if not p.free)
        available = max(1, self.budget_threads - used)
        chosen = [(n, p) for n, p in candidates if not p.free]
        if not chosen:
            return free
        while chosen:
            shares = split(tuple(max(1, p.cost) for _, p in chosen), total=available)
            claimed = [(n, self._claim(p, share)) for (n, p), share in zip(chosen, shares, strict=True)]
            busy = [p for p in self._running.values() if not p.free]
            total_mem = sum(p.mem_gb for p in busy) + sum(p.mem_gb for _, p in claimed if not p.free)
            if (not busy and len(claimed) == 1) or total_mem <= self.budget_gb:
                return [*free, *claimed]
            chosen.pop()
        return free

    def _placement(self, name: str) -> Placement:
        if name not in self._placed:
            self._placed[name] = self.place(name)
        return self._placed[name]

    def _place_async(self, name: str) -> None:
        """Compute ``name``'s placement outside the lock (called with it held): placing may probe a remote worker."""
        self._placing[name] = time.monotonic()

        def go() -> None:
            try:
                self.thread_init()
                pl = self.place(name)
            except BaseException as e:  # noqa: BLE001 - handed to the calling thread
                with self._cv:
                    self._errors.append(e)
                    self._placing.pop(name, None)
                    self._cv.notify_all()
                return
            with self._cv:
                self._placed[name] = pl
                self._placing.pop(name, None)
                self._cv.notify_all()

        self._spawn(go, f"place-{name}")

    def _spawn(self, target: Callable[[], None], name: str) -> None:
        t = threading.Thread(target=target, name=name, daemon=True)
        self._threads.append(t)
        t.start()

    # -------------------------------------------------------------------------------------------- run
    def run(self) -> Outcome:
        if self.serial:
            return self._run_serial()
        return self._run_dag()

    def _run_serial(self) -> Outcome:
        for n in self.names:
            pl = self._placement(n)
            pl = self._claim(pl, self.budget_threads or 1)
            self.state[n] = "running"
            self._say(n, "running", pl, [])
            ok = bool(self.run_one(n, pl))
            self._finish(n, ok)
            self._say(n, self.state[n], pl, [])
            if not ok:
                break
        return Outcome(self.failed is None, self.failed, dict(self.state))

    def _worker(self, name: str, pl: Placement) -> None:
        ok = False
        try:
            self.thread_init()
            ok = bool(self.run_one(name, pl))
        except BaseException as e:  # noqa: BLE001 - handed to the calling thread
            with self._cv:
                self._errors.append(e)
        finally:
            with self._cv:
                self._running.pop(name, None)
                self._finish(name, ok)
                self._say(name, self.state[name], self._said_pl(name, pl), [])
                self._cv.notify_all()

    def _run_dag(self) -> Outcome:
        with self._cv:
            while True:
                self._cancel_blocked()
                if self._errors:  # an exception (Ctrl-C, a bug) left a stage: start nothing more
                    for n in self.names:
                        if self.state[n] == "pending":
                            self.state[n] = "cancelled"
                            self._say(n, "cancelled", None, [])
                pending = [n for n in self.names if self.state[n] == "pending"]
                if not pending and not self._running and not self._moving:
                    break
                started = False
                candidates: list[tuple[str, Placement]] = []
                provisional = dict(self._running)
                for n in pending:
                    waiting_for = {d for d in self.deps[n] if self.state[d] != "done"}
                    if waiting_for:
                        self._say(n, "waiting", None, list(self.missing(n, waiting_for)))
                        continue
                    if n not in self._placed:
                        if n not in self._placing:
                            self._place_async(n)
                        elif time.monotonic() - self._placing[n] > PLACEMENT_SAY_S:  # a slow probe: say so
                            self._say(n, "waiting", None, ["placement"])
                        continue
                    pl = self._placed[n]
                    minimal = self._claim(pl, 1)
                    why = self._admit(minimal, provisional)
                    if why is not None:
                        self._say(n, "waiting", pl, [why])
                        continue
                    candidates.append((n, pl))
                    provisional[n] = minimal
                young_placements = [
                    started_at
                    for n, started_at in self._placing.items()
                    if self.state[n] == "pending" and time.monotonic() - started_at < PLACEMENT_BATCH_S
                ]
                if candidates and not self._running and young_placements:
                    left = min(PLACEMENT_BATCH_S - (time.monotonic() - started_at) for started_at in young_placements)
                    self._cv.wait(max(0.001, left))
                    continue
                for n, pl in self._allocate(candidates):
                    self.state[n] = "running"
                    self._running[n] = pl
                    self._say(n, "running", pl, [])
                    self._spawn(lambda n=n, pl=pl: self._worker(n, pl), f"stage-{n}")
                    started = True
                if started:
                    continue
                if (
                    not self._running and not self._placing and not self._moving
                ):  # nothing runs or is placed, nothing can start: a bug
                    raise RuntimeError(f"scheduler stalled with {pending} pending")
                self._cv.wait(self.poll_s)
        if self._errors:
            raise self._errors[0]
        return Outcome(self.failed is None and all(s == "done" for s in self.state.values()), self.failed, dict(self.state))

    def _said_pl(self, name: str, pl: Placement) -> Placement:
        return self._lanes.get(name, pl)

    def relane(self, name: str, pl: Placement) -> None:
        """A running stage moves to another lane (a remote worker refused it and a local backend runs it): it gives up
        its claim and waits, like any stage, until the new lane has a slot and the memory budget room (ADR 0020).
        Called from the stage's own thread; a no-op in serial mode and for the same lane and claim."""
        with self._cv:
            cur = self._running.get(name)
            if self.serial or cur is None or (cur.lane == pl.lane and cur.mem_gb >= pl.mem_gb):
                if self.serial and cur is not None:
                    self._lanes[name] = pl
                return
            self._running.pop(name)
            self._moving.add(name)
            pl = self._claim(pl, cur.threads or 1)
            self._cv.notify_all()
            try:
                while True:
                    if self._stopping:
                        raise KeyboardInterrupt(f"{name}: the run was interrupted")
                    why = self._admit(pl)
                    if why is None:
                        self._running[name] = pl
                        self._lanes[name] = pl
                        self._say(name, "running", pl, [])
                        return
                    self._say(name, "waiting", pl, [why])
                    self._cv.wait(self.poll_s)
            finally:
                self._moving.discard(name)

    def stop(self, timeout: float = 30.0) -> list[str]:
        """After an interruption: start nothing more, then wait for every stage and placement thread to end (their
        child processes are killed by the caller first). The threads still alive after ``timeout``."""
        with self._cv:
            self._stopping = True
            for n in self.names:
                if self.state[n] == "pending":
                    self.state[n] = "cancelled"
            self._cv.notify_all()
        end = time.monotonic() + timeout
        for t in list(self._threads):
            t.join(max(0.0, end - time.monotonic()))
        return [t for t in self._threads if t.is_alive()]

    def running(self) -> dict[str, Placement]:
        with self._cv:
            return dict(self._running)
