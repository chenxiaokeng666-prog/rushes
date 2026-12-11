"""Profile one matte piece end to end and print the time and frames per second of every stage.

    python -m rushes.matte_bench RUSH [--engine matte/birefnet] [--backend cuda] [--model portrait]
                                      [--f0 900] [--frames 124] [--path local|split|remote] [--busy-cmd CMD]

``--path``:

- ``local`` (default): the engine in this process, as a local run does it (decode, model, post-processing, encode).
- ``split``: the remote-worker path without the network, in this process: the proxy is made, the worker's half
  (`rushes.engines.matte.run_matte_low`) runs on ``--backend``, and the low-resolution alpha is lifted here. On the
  GPU machine this measures what the worker does per frame. Engines with a remote split only (``matte/birefnet``).
- ``remote``: through the worker named by ``RUSHES_REMOTE_URL`` / ``RUSHES_REMOTE_TOKEN(_FILE)`` on backend
  ``remote:<backend>``: proxy, upload, the worker's inference, download, lift. The worker's own ``--busy-cmd`` decides
  whether it takes the job.

``--busy-cmd`` (``local`` and ``split``): run first; a non-zero exit stops the bench (exit 3) with its first output line,
so a GPU kept for other work stays free, as the worker's own ``--busy-cmd`` would keep it.

Stage times are CPU seconds summed over threads for stages that run on the matte thread pool; ``wall`` is the elapsed
time of the piece, and its fps is the number that matters. Output: the engine's log lines, then one table.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

LINE = re.compile(r"timings for (\d+) frames: wall ([\d.]+)s = [\d.]+ fps; (.*)$")


def parse(line: str) -> dict | None:
    """``{"frames", "wall", "stages": {name: s}, "bytes": {name: MB}}`` from a `Timings.line` log line, else None."""
    m = LINE.search(line)
    if not m:
        return None
    stages: dict[str, float] = {}
    mb: dict[str, float] = {}
    cpu: dict[str, float] = {}
    body = re.sub(r" \([^)]*\)$", "", m.group(3))
    body, _, cpart = body.partition("; cpu ms/frame: ")
    for part in filter(None, cpart.split(", ")):
        k, _, v = part.rpartition(" ")
        cpu[k] = float(v)
    for part in body.split(", "):
        k, _, v = part.rpartition(" ")
        if v.endswith("s") and k:
            stages[k] = float(v[:-1])
        elif v == "MB":
            k2, _, num = k.rpartition(" ")
            mb[k2] = float(num)
    return {"frames": int(m.group(1)), "wall": float(m.group(2)), "stages": stages, "bytes": mb, "cpu": cpu}


def table(client: dict | None, worker: dict | None) -> str:
    rows = ["stage                    seconds      fps  cpu ms/frame"]

    def add(prefix: str, t: dict) -> None:
        n = t["frames"]
        for k, v in t["stages"].items():
            c = t.get("cpu", {}).get(k)
            cpu = f" {c:13.1f}" if c is not None else ""
            rows.append(f"{prefix + k:<22} {v:9.2f} {n / v if v > 0 else float('inf'):9.1f}{cpu}")
        for k, v in t["bytes"].items():
            rows.append(f"{prefix + k + ' MB':<22} {v:9.1f}")
        rows.append(f"{prefix + 'wall':<22} {t['wall']:9.2f} {n / t['wall'] if t['wall'] > 0 else 0:9.1f}")

    if worker:
        add("worker ", worker)
    if client:
        add("", client)
    return "\n".join(rows)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rushes.matte_bench", description=__doc__.split("\n\n")[0])
    ap.add_argument("rush", type=Path)
    ap.add_argument("--engine", default="matte/birefnet")
    ap.add_argument("--backend", default="cpu", help="cpu, cuda, rocm, ... (remote: the worker's backend)")
    ap.add_argument("--model", default="auto", help="matte/birefnet model (auto: resolved for the backend)")
    ap.add_argument("--f0", type=int, default=0, help="first frame (at the rush's own rate)")
    ap.add_argument("--frames", type=int, default=124)
    ap.add_argument("--fps", type=float, default=None, help="conform rate (default: the rush's)")
    ap.add_argument("--path", choices=("local", "split", "remote"), default="local")
    ap.add_argument("--busy-cmd", default=None)
    ap.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra engine param (JSON value or string), e.g. precision=fp16 or trt=true; repeatable",
    )
    ap.add_argument("--scratch", type=Path, default=None, help="work folder (default: a temporary one, removed)")
    a = ap.parse_args(argv)

    from .engines import EngineCtx, builtin_ports  # noqa: PLC0415
    from .engines.matte import MATTE, MatteReq, _rate  # noqa: PLC0415
    from .media import probe, video_stream  # noqa: PLC0415

    if a.busy_cmd and a.path != "remote":
        from .worker import busy_from_cmd  # noqa: PLC0415

        reason = busy_from_cmd(a.busy_cmd)()
        if reason:
            print(f"busy: {reason}", file=sys.stderr)
            return 3
    builtin_ports()
    eng = MATTE.engines().get(a.engine)
    if eng is None:
        print(f"unknown engine {a.engine}", file=sys.stderr)
        return 2
    fps = a.fps or _rate(video_stream(probe(a.rush)) or {})
    req = MatteReq(rush=a.rush.resolve(), f0=a.f0, f1=a.f0 + a.frames, fps=fps)
    params = {"model": a.model} if "model" in (eng.manifest.params_schema.get("properties") or {}) else {}
    for kv in a.param:
        k, _, v = kv.partition("=")
        try:
            params[k] = json.loads(v)
        except ValueError:
            params[k] = v
    logs: list[str] = []

    def log(s: str) -> None:
        logs.append(s)
        print(s, flush=True)

    tmp = None
    if a.scratch is None:
        tmp = tempfile.TemporaryDirectory(prefix="rushes-matte-bench-")
        root = Path(tmp.name)
    else:
        root = a.scratch
        root.mkdir(parents=True, exist_ok=True)
    try:
        t0 = time.perf_counter()
        if a.path == "remote":
            from .engines import remote as rm  # noqa: PLC0415

            cfg = rm.config_from_env()
            if cfg is None:
                print("set RUSHES_REMOTE_URL (and RUSHES_REMOTE_TOKEN or RUSHES_REMOTE_TOKEN_FILE)", file=sys.stderr)
                return 2
            run_eng = rm.RemoteEngine(eng, rm.shared_client(cfg))
            backend = rm.PREFIX + a.backend
        else:
            run_eng, backend = eng, a.backend
        resolve = getattr(run_eng, "resolve_params", None)
        if callable(resolve):
            params, why = resolve(params, backend)
            if why:
                log(why)
        params.setdefault("temporal", 0.6)
        ctx = EngineCtx(backend=backend, scratch=root / "client", params=params, log=log)
        ctx.scratch.mkdir(parents=True, exist_ok=True)
        if a.path == "split":
            split = getattr(eng, "remote_split", None)
            if not callable(split):
                print(f"{a.engine} has no remote split", file=sys.stderr)
                return 2
            wctx = EngineCtx(backend=a.backend, scratch=root / "worker", params=params, log=lambda s: log(f"remote: {s}"))
            wctx.scratch.mkdir(parents=True, exist_ok=True)
            res = split(req, ctx, lambda low, t: eng.run(low, wctx))
        else:
            res = run_eng.run(req, ctx)
        log(f"{res.frames} frames in {time.perf_counter() - t0:.2f} s ({a.path}, {a.engine} on {backend}, {params})")
    finally:
        if tmp is not None:
            tmp.cleanup()
    client = next((p for s in reversed(logs) if not s.startswith("remote: ") and (p := parse(s))), None)
    worker = next((p for s in reversed(logs) if s.startswith("remote: ") and (p := parse(s))), None)
    print(table(client, worker))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
