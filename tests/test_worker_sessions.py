"""The worker keeps one model configuration resident: matching jobs share it, a different one waits and releases."""

import threading
import time

import pytest

from rushes import worker as W
from rushes.engines.ports import EngineError


class _Control:
    def __init__(self) -> None:
        self.event = threading.Event()

    def check(self) -> None:
        if self.event.is_set():
            raise EngineError("failed", "remote job cancelled")


def test_same_configuration_shares_and_a_different_one_waits_then_releases(monkeypatch):
    released = []
    monkeypatch.setattr(W, "release_sessions", lambda: released.append(time.monotonic()))
    sessions, a, b = W.DeviceSessions(), ("matte", "cuda", "fp16"), ("matte", "cuda", "fp32")
    logs: list[str] = []
    order: list[str] = []
    first_in, let_go = threading.Event(), threading.Event()

    def hold_a(tag: str) -> None:
        with sessions.hold(a, _Control(), logs.append):
            order.append(f"{tag} in")
            first_in.set()
            let_go.wait(5)
            order.append(f"{tag} out")

    t1 = threading.Thread(target=hold_a, args=("a1",))
    t1.start()
    first_in.wait(5)
    with sessions.hold(a, _Control(), logs.append):  # same configuration: no wait while a1 is inside
        order.append("a2 in")
    t2 = threading.Thread(target=lambda: sessions.hold(b, _Control(), logs.append).__enter__() or order.append("b in"))
    t2.start()
    time.sleep(0.3)
    assert "b in" not in order and any("queued" in line for line in logs)
    let_go.set()
    t1.join(5)
    t2.join(5)
    assert order.index("a1 out") < order.index("b in") and len(released) == 1


def test_a_queued_job_can_be_cancelled_while_it_waits():
    sessions, control = W.DeviceSessions(), _Control()
    inside, done = threading.Event(), threading.Event()

    def holder() -> None:
        with sessions.hold(("x",), _Control(), lambda s: None):
            inside.set()
            done.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    inside.wait(5)
    control.event.set()
    with pytest.raises(EngineError), sessions.hold(("y",), control, lambda s: None):
        pass
    done.set()
    t.join(5)


def test_a_same_configuration_job_waits_until_the_switch_has_released_the_old_sessions(monkeypatch):
    """Review 12-10: the switching job published the new key before releasing the old sessions, so a job with the new
    configuration could build its session and then have it cleared (or a second one built). The switch is exclusive."""
    order: list[str] = []
    releasing = threading.Event()

    def slow_release() -> None:
        order.append("release start")
        releasing.set()
        time.sleep(0.3)
        order.append("release end")

    monkeypatch.setattr(W, "release_sessions", slow_release)
    monkeypatch.setattr(W, "_gpu_memory", lambda: "")
    sessions, a, b = W.DeviceSessions(), ("matte", "cuda", "fp16"), ("matte", "cuda", "fp32")
    with sessions.hold(a, _Control(), lambda s: None):
        pass
    let_go = threading.Event()

    def switching() -> None:
        with sessions.hold(b, _Control(), lambda s: None):
            order.append("b1 in")
            let_go.wait(5)

    def same_key() -> None:
        with sessions.hold(b, _Control(), lambda s: None):
            order.append("b2 in")

    t1 = threading.Thread(target=switching)
    t1.start()
    assert releasing.wait(5)
    t2 = threading.Thread(target=same_key)
    t2.start()
    t2.join(5)
    let_go.set()
    t1.join(5)
    assert order.index("release end") < order.index("b2 in"), order
    assert order.count("release start") == 1
