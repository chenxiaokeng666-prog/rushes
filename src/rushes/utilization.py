"""Low-overhead host/GPU utilization sampling and per-stage aggregation."""

from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from statistics import mean
from typing import Any

from .compute import affinity_cpus, thread_count
from .util import log

INTERVAL_S = 1.0


def _cpu_times(path: str | Path = "/proc/stat", cpus: set[int] | None = None) -> tuple[int, int] | None:
    """(busy, total) jiffies for the process affinity CPUs."""
    wanted = affinity_cpus() if cpus is None else cpus
    try:
        rows = Path(path).read_text().splitlines()
    except OSError:
        return None
    busy = total = 0
    for line in rows:
        cols = line.split()
        if not cols or not cols[0].startswith("cpu") or not cols[0][3:].isdigit():
            continue
        if int(cols[0][3:]) not in wanted:
            continue
        vals = [int(v) for v in cols[1:]]
        idle = sum(vals[i] for i in (3, 4) if i < len(vals))
        total += sum(vals)
        busy += sum(vals) - idle
    return (busy, total) if total else None


class CpuSampler:
    def __init__(self) -> None:
        self.cpus = affinity_cpus()
        self.previous = _cpu_times(cpus=self.cpus)

    def sample(self) -> float | None:
        current = _cpu_times(cpus=self.cpus)
        if current is None or self.previous is None:
            self.previous = current
            return None
        db, dt = current[0] - self.previous[0], current[1] - self.previous[1]
        self.previous = current
        return round(len(self.cpus) * db / dt, 3) if dt > 0 else None


def _number(text: str) -> float | None:
    try:
        return max(0.0, min(100.0, float(text.strip().split()[0].rstrip("%"))))
    except (ValueError, IndexError):
        return None


def gpu_busy() -> dict[str, float]:
    """Local GPU busy percentages, using sysfs first and vendor CLIs as fallbacks."""
    out: dict[str, float] = {}
    for p in sorted(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent")):
        with contextlib.suppress(OSError):
            value = _number(p.read_text())
            if value is not None:
                out[p.parts[-3]] = value
    if out:
        return out
    commands = []
    if shutil.which("nvidia-smi"):
        commands.append(("nvidia", ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]))
    if shutil.which("rocm-smi"):
        commands.append(("amd", ["rocm-smi", "--showuse", "--json"]))
    for kind, cmd in commands:
        try:
            raw = subprocess.run(cmd, capture_output=True, text=True, timeout=0.5, check=False).stdout
            if kind == "nvidia":
                for i, line in enumerate(raw.splitlines()):
                    if (value := _number(line)) is not None:
                        out[f"nvidia:{i}"] = value
            else:
                doc = json.loads(raw)
                for card, fields in doc.items():
                    for key, value in fields.items():
                        if "use" in key.lower() and (number := _number(str(value))) is not None:
                            out[f"amd:{card}"] = number
                            break
        except (OSError, subprocess.TimeoutExpired, ValueError):
            continue
    return out


def snapshot(cpu: CpuSampler | None = None) -> dict[str, Any]:
    cpu = cpu or CpuSampler()
    return {"cpu_busy_cores": cpu.sample(), "gpu_busy_pct": gpu_busy()}


def _stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(values)

    def percentile(q: float) -> float:
        pos = (len(ordered) - 1) * q
        lo = int(pos)
        hi = min(len(ordered) - 1, lo + 1)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)

    return {
        "mean": round(mean(values), 3),
        "p50": round(percentile(0.5), 3),
        "p95": round(percentile(0.95), 3),
    }


def aggregate(samples: list[dict], spans: dict[str, tuple[float, float]], allotted: int) -> dict[str, dict]:
    """Aggregate fake or real samples per stage, with a middle-80% steady-state window."""
    out: dict[str, dict] = {}
    for stage, (start, end) in spans.items():
        duration = max(0.0, end - start)
        rows = [s for s in samples if start <= float(s["t"]) <= end]
        lo, hi = start + 0.1 * duration, end - 0.1 * duration
        steady = [s for s in rows if lo <= float(s["t"]) <= hi] or rows
        cpu = [float(s["cpu_busy_cores"]) for s in rows if s.get("cpu_busy_cores") is not None]
        steady_cpu = [float(s["cpu_busy_cores"]) for s in steady if s.get("cpu_busy_cores") is not None]
        gpu = [float(v) for s in rows for v in (s.get("gpu_busy_pct") or {}).values()]
        steady_gpu = [float(v) for s in steady for v in (s.get("gpu_busy_pct") or {}).values()]
        remote = [float(v) for s in rows for v in ((s.get("remote_gpu_busy_pct") or {}).get(stage) or {}).values()]
        steady_remote = [float(v) for s in steady for v in ((s.get("remote_gpu_busy_pct") or {}).get(stage) or {}).values()]
        out[stage] = {
            "duration_s": round(duration, 3),
            "samples": len(rows),
            "allotted_cores": allotted,
            "cpu_busy_cores": _stats(cpu),
            "cpu_busy_cores_steady": _stats(steady_cpu),
            "gpu_busy_pct": _stats(gpu),
            "gpu_busy_pct_steady": _stats(steady_gpu),
            "remote_gpu_busy_pct": _stats(remote),
            "remote_gpu_busy_pct_steady": _stats(steady_remote),
        }
    return out


class Recorder:
    """One sampler thread per run; stage threads only update small dictionaries under a lock."""

    def __init__(self, *, allotted: int | None = None, interval: float = INTERVAL_S) -> None:
        self.allotted = allotted or thread_count()
        self.interval = interval
        self.samples: list[dict] = []
        self.spans: dict[str, list[float | None]] = {}
        self.remote: dict[str, dict[str, float]] = {}
        self.lock = threading.Lock()
        self.take_lock = threading.Lock()
        self.failure_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.started = time.monotonic()
        self.cpu = CpuSampler()
        self.disabled = False
        self.warned = False
        self.thread = threading.Thread(target=self._run, name="rushes-utilization", daemon=True)

    def _failed(self, where: str, error: Exception) -> None:
        self.disabled = True
        self.stop_event.set()
        with self.failure_lock:
            warn = not self.warned
            self.warned = True
        if warn:
            log(f"WARNING: utilization recording disabled after {where} failed ({type(error).__name__}: {error})")

    def disable(self) -> None:
        self.disabled = True
        self.stop_event.set()

    def start(self) -> None:
        if self.disabled:
            return
        try:
            self.thread.start()
        except Exception as e:  # noqa: BLE001 - optional diagnostics are fail-open
            self._failed("start", e)

    def stage_start(self, stage: str) -> None:
        if self.disabled:
            return
        try:
            with self.lock:
                self.spans[stage] = [time.monotonic() - self.started, None]
            self._take()  # boundary samples also make sub-second stages measurable
        except Exception as e:  # noqa: BLE001 - optional diagnostics are fail-open
            self._failed("stage_start", e)

    def stage_end(self, stage: str) -> None:
        if self.disabled:
            return
        try:
            self._take()
            with self.lock:
                if stage in self.spans:
                    self.spans[stage][1] = time.monotonic() - self.started
        except Exception as e:  # noqa: BLE001 - optional diagnostics are fail-open
            self._failed("stage_end", e)

    def remote_sample(self, worker: str, sample: dict, stage: str | None = None) -> None:
        if self.disabled:
            return
        try:
            vals = (sample.get("gpu_busy_pct") or {}).values()
            with self.lock:
                if vals:
                    self.remote.setdefault(stage or "remote", {})[worker] = max(float(v) for v in vals)
        except Exception as e:  # noqa: BLE001 - optional diagnostics are fail-open
            self._failed("remote sampler", e)

    def _take(self) -> None:
        if self.disabled:
            return
        with self.take_lock:
            try:
                row = {"t": round(time.monotonic() - self.started, 3), **snapshot(self.cpu)}
            except Exception as e:  # noqa: BLE001 - optional diagnostics are fail-open
                self._failed("sampler", e)
                return
            with self.lock:
                row["active"] = sorted(k for k, v in self.spans.items() if v[1] is None)
                row["remote_gpu_busy_pct"] = {stage: dict(values) for stage, values in self.remote.items()}
                self.samples.append(row)

    def _run(self) -> None:
        try:
            while not self.stop_event.wait(self.interval):
                self._take()
        except Exception as e:  # noqa: BLE001 - optional diagnostics are fail-open
            self._failed("sampler thread", e)

    def finish(self) -> dict:
        try:
            self.stop_event.set()
            if self.thread.is_alive():
                self.thread.join(timeout=max(1.0, self.interval * 2))
            if not self.disabled:
                self._take()
            now = time.monotonic() - self.started
            with self.lock:
                spans = {k: (float(v[0] or 0), float(v[1] if v[1] is not None else now)) for k, v in self.spans.items()}
                stages = aggregate(list(self.samples), spans, self.allotted)
            return {"interval_s": self.interval, "allotted_cores": self.allotted, "stages": stages}
        except Exception as e:  # noqa: BLE001 - optional diagnostics are fail-open
            self._failed("finish", e)
            return {"interval_s": self.interval, "allotted_cores": self.allotted, "stages": {}}


def summary(doc: dict) -> str:
    lines = []
    for name, row in (doc.get("stages") or {}).items():
        cpu = (row.get("cpu_busy_cores_steady") or {}).get("mean")
        gpu = (row.get("gpu_busy_pct_steady") or {}).get("mean")
        remote = (row.get("remote_gpu_busy_pct_steady") or {}).get("mean")
        values = []
        if cpu is not None:
            values.append(f"CPU {cpu:g}/{row['allotted_cores']} cores")
        if gpu is not None:
            values.append(f"GPU {gpu:g}%")
        if remote is not None:
            values.append(f"remote GPU {remote:g}%")
        lines.append(f"  {name}: {', '.join(values) if values else 'no steady-state samples'}")
    return "utilization (steady-state mean):\n" + "\n".join(lines)
