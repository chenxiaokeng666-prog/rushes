import threading

import numpy as np

from rushes import compute
from rushes.sched import Executor, Placement


def test_available_cores_honours_affinity_and_quota():
    assert compute.available_cores(affinity=set(range(24)), quota=None) == 24
    assert compute.available_cores(affinity=set(range(24)), quota=6.5) == 6
    assert compute.available_cores(affinity={2, 4, 6}, quota=20) == 3


def test_cgroup_quota_uses_tightest_parent(tmp_path):
    proc = tmp_path / "cgroup"
    root = tmp_path / "sys"
    (root / "rushes.slice" / "job").mkdir(parents=True)
    proc.write_text("0::/rushes.slice/job\n")
    (root / "cpu.max").write_text("max 100000\n")
    (root / "rushes.slice" / "cpu.max").write_text("800000 100000\n")
    (root / "rushes.slice" / "job" / "cpu.max").write_text("max 100000\n")
    assert compute.cgroup_quota(proc, root) == 8.0


def test_thread_count_reserves_and_caps(monkeypatch):
    monkeypatch.setattr(compute, "available_cores", lambda: 24)
    assert compute.thread_count() == 23
    assert compute.thread_count(reserve=2) == 22
    assert compute.thread_count(40) == 24
    assert compute.thread_count(6) == 6


def test_share_caps_nested_counts_and_split_is_composable(monkeypatch):
    monkeypatch.setattr(compute, "available_cores", lambda: 24)
    assert compute.share() == 23
    assert compute.share(default=24) == 24
    with compute.share(8):
        assert compute.thread_count() == 8
        assert sum(compute.split((3, 1, 1))) == 8
        with compute.share(20):
            assert compute.share() == 8
    assert sum(compute.split((1, 1, 1), total=1)) == 3  # one fixed thread per live component: reserve of two


def test_scheduler_stage_shares_and_nested_pools_never_multiply_the_budget():
    placements = {"light": Placement("cpu", cost=1), "heavy": Placement("cpu", cost=3)}
    live = {}
    peak = []
    lock = threading.Lock()
    together = threading.Barrier(2)

    def run_one(name, pl):
        with compute.share(pl.threads):
            nested = compute.split((3, 1, 1))  # Python pool, decoder/filter work, encoder work
            with lock:
                live[name] = (pl.threads, nested)
            together.wait(timeout=5)
            with lock:
                peak.append(dict(live))
                del live[name]
        return True

    ex = Executor(
        list(placements),
        {},
        placements.__getitem__,
        run_one,
        slots=lambda _: 2,
        budget_threads=12,
        poll_s=0.01,
    )
    assert ex.run().ok
    both = next(row for row in peak if len(row) == 2)
    assert sum(stage_share for stage_share, _ in both.values()) == 12
    assert all(sum(nested) == stage_share for stage_share, nested in both.values())
    assert both["heavy"][0] == 3 * both["light"][0]


def test_scheduler_gives_a_lone_stage_the_whole_budget():
    seen = []
    ex = Executor(
        ["only"],
        {},
        lambda _: Placement("cpu", cost=4),
        lambda _name, pl: seen.append(pl.threads) or True,
        budget_threads=11,
    )
    assert ex.run().ok and seen == [11]


def test_bokeh_pixels_are_identical_across_thread_counts(monkeypatch):
    from rushes.picture import bokeh

    rng = np.random.default_rng(4)
    frame = rng.random((40, 40, 3), dtype=np.float32)
    alpha = np.zeros((40, 40), np.float32)
    alpha[3:37, 3:37] = rng.uniform(0.1, 0.9, (34, 34))
    blurred = rng.random((40, 40, 3), dtype=np.float32)
    plate = rng.random((40, 40, 3), dtype=np.float32)
    monkeypatch.setattr(bokeh, "EDGE_TILE", 8)  # several independent tiles even in a small unit-test image
    one = bokeh.edge_composite(frame, alpha, blurred, plate, workers=1)
    four = bokeh.edge_composite(frame, alpha, blurred, plate, workers=4)
    assert all(np.array_equal(a, b) for a, b in zip(one, four))
