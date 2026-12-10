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
