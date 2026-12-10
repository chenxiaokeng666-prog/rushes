import numpy as np

from rushes import compute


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
