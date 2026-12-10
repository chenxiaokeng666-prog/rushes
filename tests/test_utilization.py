from rushes import utilization
from rushes.utilization import Recorder, aggregate


def test_aggregate_fake_samples_and_steady_window():
    samples = [
        {"t": 0, "cpu_busy_cores": 1, "gpu_busy_pct": {"gpu": 10}},
        {"t": 1, "cpu_busy_cores": 8, "gpu_busy_pct": {"gpu": 80}},
        {"t": 5, "cpu_busy_cores": 12, "gpu_busy_pct": {"gpu": 90}},
        {"t": 9, "cpu_busy_cores": 16, "gpu_busy_pct": {"gpu": 100}},
        {"t": 10, "cpu_busy_cores": 2, "gpu_busy_pct": {"gpu": 20}},
    ]
    row = aggregate(samples, {"matte": (0, 10)}, 16)["matte"]
    assert row["samples"] == 5 and row["allotted_cores"] == 16
    assert row["cpu_busy_cores"]["mean"] == 7.8
    assert row["cpu_busy_cores_steady"]["mean"] == 12.0
    assert row["gpu_busy_pct_steady"]["p50"] == 90.0


def test_sampler_failure_logs_once_disables_and_never_escapes(monkeypatch):
    warnings = []
    monkeypatch.setattr(utilization, "snapshot", lambda cpu: (_ for _ in ()).throw(RuntimeError("probe broke")))
    monkeypatch.setattr(utilization, "log", warnings.append)
    recorder = Recorder(allotted=4, interval=0.01)
    recorder.start()
    recorder.stage_start("matte")
    recorder.stage_end("matte")
    report = recorder.finish()
    assert recorder.disabled and len(warnings) == 1 and "probe broke" in warnings[0]
    assert report["allotted_cores"] == 4 and isinstance(report["stages"], dict)
