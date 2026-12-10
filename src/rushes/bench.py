"""``rushes bench``: speed, memory, stability and halo of every engine and backend of a stage on one clip.

``bench("matte", engines, clip, out)`` runs each engine (and each backend that passes its probe, CPU last) on the
same frame range of the clip, **each in its own spawned process** (never forked: the parent may have threads), so the
peak resident memory (the child's own ``getrusage(RUSAGE_SELF)`` ``ru_maxrss``, ffmpeg children not included) belongs
to that engine alone and an out-of-memory kill is a row, not a crash. The child rebuilds the engine from its registry
id (or unpickles it, for engines made in the parent such as test fakes). A backend listed in an engine's manifest that does not pass its probe here (no GPU execution
provider) is a ``not_run`` row with the reason, never dropped (DESIGN 19). Quality is measured on the alpha each
engine wrote, in this process:

- ``fps`` = frames / ``wall_s`` (the engine run: decode, inference, filters, encode, and model load), ``rtf`` =
  ``wall_s`` / clip seconds (the unit of the DESIGN 13 budgets; ``budget_rtf`` is the 1080p30 budget of the row's
  hardware class: cpu, igpu or dgpu, none for the ``gpu`` placeholder row).
- A ``remote:<backend>`` row is the real end-to-end figure of ``rushes run`` against the worker: upload, inference and
  download included, with the worker's machine as its health reports it (``machine``). Its ``peak_rss_gb`` is the
  client's, not the worker's.
- ``stability`` = mean share of pixels crossing 0.5 between consecutive frames, over pairs where the *source* barely
  changes (mean luma difference <= ``STATIC_DIFF``): the number the ``matte_stability`` gate reads.
- ``halo`` = mean `rushes.picture.halo.halo_score` over every ``HALO_STRIDE``-th frame; ``area`` = mean subject share.

The result is also written to ``<out>/bench-matte.json``; each alpha stays in ``<out>/alpha/``.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import pickle
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .contract import RushesError
from .engines import EngineCtx, EngineError, port
from .engines.budgets import BUDGETS  # the DESIGN 13 budgets (bench.BUDGETS)
from .engines.ports import Engine
from .engines.remote import Client, RemoteEngine, config_from_env, worker_for
from .engines.select import probed_backends
from .media import fps_rational, probe, video_stream
from .picture.halo import halo_score
from .util import log

STATIC_DIFF = 0.004  # mean |luma difference| between two source frames at most this: a still shot
HALO_STRIDE = 3  # halo is measured on every third frame (it is the slow metric)
GPU_NOT_RUN = "no GPU execution provider on the benchmark machine"
TOLERANCE = 0.30
FIELDS = ("frames", "wall_s", "fps", "rtf", "peak_rss_gb", "stability", "halo", "halo_p95", "area")


def _engine(family: str, name: str, *, announce: bool = True) -> Engine:
    """A registered engine by id or short name; a plugin (``rushes-engine-<name>`` on PATH) named on the bench command
    line is loaded here: naming it is the opt-in, as ``plugins.allow`` is for a run, with the same licence banner
    (``announce``; the per-row worker processes load it again silently)."""
    from .engines import builtin_ports  # noqa: PLC0415

    builtin_ports()  # first: a spawned child starts with no engine imported, and port() would make a bare port
    engines = port(family).engines()
    if name not in engines and f"{family}/{name}" not in engines:
        from .engines.subprocess_adapter import discover  # noqa: PLC0415

        discover({name if "/" in name else f"{family}/{name}"}, via="the bench command line" if announce else None)
        engines = port(family).engines()
    for key in (name, f"{family}/{name}"):
        if key in engines:
            return engines[key]
    raise RushesError("usage", f"unknown {family} engine {name!r}", fix=f"use one of: {', '.join(engines)}")


def parse_spec(spec: str) -> tuple[str, dict[str, Any]]:
    """``"matte/birefnet:model=portrait,temporal=0.4"`` -> (id, params); values are JSON when they parse."""
    name, _, rest = spec.partition(":")
    params: dict[str, Any] = {}
    for kv in filter(None, rest.split(",")):
        k, _, v = kv.partition("=")
        try:
            params[k.strip()] = json.loads(v)
        except ValueError:
            params[k.strip()] = v
    return name.strip(), params


def clip_info(clip: Path, start: float, seconds: float | None) -> dict[str, Any]:
    vs = video_stream(probe(clip)) or {}
    num, _, den = str(vs.get("r_frame_rate") or "30/1").partition("/")
    fps = float(fps_rational(float(num) / float(den or 1)))
    total = float(vs.get("duration") or probe(clip).get("format", {}).get("duration") or 0)
    f0 = max(0, round(start * fps))
    f1 = round(total * fps) if seconds is None else f0 + round(seconds * fps)
    f1 = min(f1, round(total * fps))
    if f1 <= f0:
        raise RushesError("usage", f"{clip.name}: nothing to bench from {start} s", fix="lower --start or --seconds")
    h = hashlib.sha256()
    with open(clip, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return {
        "name": clip.name,
        "sha256": h.hexdigest(),
        "width": int(vs.get("width") or 0),
        "height": int(vs.get("height") or 0),
        "fps": fps,
        "start_s": round(f0 / fps, 3),
        "f0": f0,
        "f1": f1,
        "frames": f1 - f0,
        "seconds": round((f1 - f0) / fps, 3),
    }


@dataclass(frozen=True)
class EngineRef:
    """What a spawned bench child needs to rebuild the engine: the engine object itself when it pickles (test fakes),
    else its registry id, plus the remote wrapping (``client`` when one was injected, else built from the env)."""

    family: str
    id: str
    engine: Engine | None = None
    remote: bool = False
    client: Any = None

    @classmethod
    def of(cls, eng: Engine, family: str) -> EngineRef:
        inner = getattr(eng, "inner", None)
        remote = isinstance(eng, RemoteEngine) and inner is not None
        base = inner if remote else eng
        try:
            pickle.dumps(base)
            obj: Engine | None = base
        except Exception:  # noqa: BLE001 - a registered engine is found again by id in the child
            obj = None
        client = getattr(eng, "client", None) if remote else None
        if client is not None:
            try:
                pickle.dumps(client)
            except Exception:  # noqa: BLE001 - a client from the env is rebuilt from the env in the child
                client = None
        return cls(family, base.manifest.id, obj, remote, client)

    def build(self) -> Engine:
        eng = self.engine if self.engine is not None else _engine(self.family, self.id, announce=False)
        if not self.remote:
            return eng
        client = self.client
        if client is None:
            cfg = config_from_env(os.environ)
            if cfg is None:
                raise EngineError("unavailable", "the remote worker configuration is gone (RUSHES_REMOTE_URL)")
            client = Client(cfg)
        return RemoteEngine(eng, client)


def _peak_rss_gb() -> float | None:
    """This process's own peak resident memory in GB (``getrusage(RUSAGE_SELF).ru_maxrss``: kibibytes on Linux, bytes
    on macOS), or None where it is not available (Windows). Called in the spawned child, so the figure is the engine's
    plus a fresh interpreter and its imports (about 0.05 GB), never pages inherited from the parent; ffmpeg
    subprocesses are not included."""
    try:
        import resource  # noqa: PLC0415
    except ImportError:
        return None
    m = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return m / 1e9 if sys.platform == "darwin" else m * 1024 / 1e9


def _job(
    ref: EngineRef,
    req: Any,
    backend: str,
    params: dict,
    scratch: Path,
    dst: Path,
    result: Path,
    utilization: bool = False,
) -> None:
    """The spawned child: run the engine once, move its alpha to ``dst``, write ``result`` as JSON (with its own peak
    RSS)."""
    doc: dict[str, Any]
    try:
        eng = ref.build()
        resolve = getattr(eng, "resolve_params", None)
        full = {**eng.manifest.param_defaults(), **params}
        why = ""
        if resolve:
            full, why = resolve(full, backend)
        from .compute import thread_count  # noqa: PLC0415

        ctx = EngineCtx(
            backend=backend,
            scratch=scratch,
            params=full,
            log=lambda s: log(f"{eng.manifest.id}: {s}"),
            threads=thread_count(),
        )
        recorder = None
        if utilization:
            from .utilization import Recorder  # noqa: PLC0415

            recorder = Recorder(allotted=ctx.threads)
            recorder.start()
            recorder.stage_start("matte")
        t0 = time.perf_counter()
        try:
            res = eng.run(req, ctx)
        finally:
            if recorder is not None:
                recorder.stage_end("matte")
        wall = time.perf_counter() - t0
        os.replace(res.alpha, dst)
        doc = {"ok": True, "wall_s": wall, "frames": res.frames, "params": full, "why": why}
        if recorder is not None:
            doc["utilization"] = recorder.finish()["stages"]["matte"]
    except EngineError as e:
        doc = {"ok": False, "kind": e.kind, "message": e.message}
    except MemoryError:
        doc = {"ok": False, "kind": "oom", "message": "MemoryError"}
    except BaseException as e:  # noqa: BLE001 - the parent records any failure as a row
        traceback.print_exc()
        doc = {"ok": False, "kind": "failed", "message": f"{type(e).__name__}: {e}"}
    doc["peak_rss_gb"] = _peak_rss_gb()
    result.write_text(json.dumps(doc, default=str))


def _isolated(
    ref: EngineRef,
    req: Any,
    backend: str,
    params: dict,
    work: Path,
    dst: Path,
    *,
    utilization: bool = False,
) -> tuple[dict, float | None]:
    """Run ``_job`` in a freshly spawned process (never ``os.fork``: the parent may have threads, and a forked child
    would count the parent's pages as its own); returns (its result, its peak RSS in GB)."""
    work.mkdir(parents=True, exist_ok=True)
    result = work / "result.json"
    result.unlink(missing_ok=True)
    scratch = work / "scratch"
    scratch.mkdir(exist_ok=True)
    sys.stdout.flush()
    sys.stderr.flush()
    proc = multiprocessing.get_context("spawn").Process(
        target=_job, args=(ref, req, backend, params, scratch, dst, result, utilization), name="rushes-bench"
    )
    proc.start()
    proc.join()
    if result.exists():
        doc = json.loads(result.read_text())
        return doc, doc.pop("peak_rss_gb", None)
    code = proc.exitcode or 0
    if code < 0:
        sig = -code
        why = "killed by the kernel (SIGKILL), out of memory under the memory cap" if sig == 9 else f"signal {sig}"
        return {"ok": False, "kind": "oom" if sig == 9 else "failed", "message": why}, None
    return {"ok": False, "kind": "failed", "message": f"worker exited with status {code}"}, None


def measure(clip: Path, alpha: Path, f0: int, f1: int, fps: float) -> dict[str, Any]:
    """Stability, halo and area of an alpha file against the source frames ``[f0, f1)`` of ``clip``."""
    from .engines.matte import decode_range, luma, read_alpha  # noqa: PLC0415

    flips: list[float] = []
    halos: list[float] = []
    areas: list[float] = []
    prev_on = prev_y = None
    for i, (rgb, a) in enumerate(zip(decode_range(clip, f0, f1, fps), read_alpha(alpha))):
        y = luma(rgb)
        on = a >= 0.5
        areas.append(float(on.mean()))
        if prev_on is not None and float(np.abs(y - prev_y).mean()) <= STATIC_DIFF:
            flips.append(float(np.count_nonzero(on != prev_on)) / on.size)
        if i % HALO_STRIDE == 0:
            h = halo_score(a, y)
            if h is not None:
                halos.append(h)
        prev_on, prev_y = on, y

    def r(x: float | None) -> float | None:
        return None if x is None else round(float(x), 5)

    return {
        "stability": r(np.mean(flips)) if flips else None,
        "stability_pairs": len(flips),
        "halo": r(np.mean(halos)) if halos else None,
        "halo_p95": r(np.percentile(halos, 95)) if halos else None,
        "area": r(np.mean(areas)) if areas else None,
    }


def _blank(engine: str, backend: str, status: str, reason: str, params: dict | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {"engine": engine, "backend": backend, "status": status, "reason": reason}
    row |= {k: None for k in FIELDS} | {"params": params or {}, "budget_rtf": None, "budget_met": False}
    return row


def _budget(row: dict[str, Any]) -> None:
    """The DESIGN 13 budget of the row's hardware class: cpu, dgpu (cuda, directml, also remote) or igpu (the other GPU
    backends). The ``gpu`` placeholder (no GPU provider on this machine) stands for no class in particular, so it gets
    no budget figure; like every row that did not run it is "not met"."""
    b = BUDGETS.get(row["engine"], {})
    backend = row["backend"].removeprefix("remote:")  # a remote cuda row is held to the discrete-GPU budget
    if backend == "gpu":
        cls = None
    else:
        cls = "cpu" if backend == "cpu" else ("dgpu" if backend in ("cuda", "directml") else "igpu")
    row["budget_rtf"] = b.get(cls) if cls else None
    if row["budget_rtf"] is not None:  # a row that did not run is "not met", never dropped (DESIGN 19)
        row["budget_met"] = row["status"] == "ok" and row["rtf"] <= row["budget_rtf"] * (1 + TOLERANCE)


def bench(
    stage: str,
    engines: list[str],
    clip: Path,
    out: Path,
    *,
    start: float = 0.0,
    seconds: float | None = None,
    backends: list[str] | None = None,
    remote: str = "auto",
    remote_client: Any = None,
    seed_mask: Path | None = None,
    utilization: bool = False,
) -> dict:
    """Benchmark ``engines`` (ids, or ``id:key=value,...`` with params) of ``stage`` on ``clip``; see the module doc.

    ``start``/``seconds`` pick a sub-range of the clip (default all of it); ``backends`` restricts the backends
    (``remote:cuda`` selects the remote worker's row). A configured remote worker (``RUSHES_REMOTE_URL``, ``remote``
    not ``"off"``) adds one ``remote:<backend>`` row per backend it offers for the engine, run through
    ``RemoteEngine`` exactly as ``rushes run`` does; ``remote_client`` replaces the client built from the environment.
    ``seed_mask`` (a greyscale image of the first benched frame) goes to every engine as ``MatteReq.seed_mask``; engines
    that need a first-frame mask (MatAnyone 2) use it, the others ignore it."""
    if stage != "matte":
        raise RushesError("usage", f"bench supports the matte stage, not {stage!r}", fix="rushes bench matte --clip ...")
    from .engines.matte import MATTE, MatteReq  # noqa: PLC0415

    clip, out = Path(clip), Path(out)
    if not clip.is_file():
        raise RushesError("usage", f"clip {clip.name} not found", fix="pass --clip PATH (see examples/bench/MANIFEST.md)")
    (out / "alpha").mkdir(parents=True, exist_ok=True)
    info = clip_info(clip, start, seconds)
    if seed_mask is not None and not Path(seed_mask).is_file():
        raise RushesError("usage", f"seed mask {Path(seed_mask).name} not found", fix="pass --seed-mask PATH (an image)")
    req = MatteReq(rush=clip, f0=info["f0"], f1=info["f1"], fps=info["fps"], seed_mask=seed_mask)
    rows: list[dict[str, Any]] = []
    for spec in engines:
        name, params = parse_spec(spec)
        eng = _engine(MATTE.family, name)
        m = eng.manifest
        props = (m.params_schema or {}).get("properties") or {}
        params = {k: v for k, v in params.items() if k in props}
        ok = [b for b in probed_backends(eng) if not backends or b in backends]
        runner: dict[str, tuple[Engine, str]] = {}  # backend -> (engine to run it on, machine label)
        w = worker_for(eng, remote=remote, client=remote_client)
        if w is not None:
            rem_eng, rem_backends, label = w
            rb = [b for b in rem_backends if not backends or b in backends]
            runner |= {b: (rem_eng, label) for b in rb}
            ok = rb + ok
        plan = ok + [b for b in ("gpu",) if not any(x != "cpu" for x in ok) and any(x != "cpu" for x in m.backends)]
        for b in plan:
            if b == "gpu":
                rows.append(_blank(m.id, "gpu", "not_run", GPU_NOT_RUN, params))
                _budget(rows[-1])
                continue
            run_eng, machine = runner.get(b, (eng, ""))
            b_slug = b.replace(":", "-")
            slug = f"{m.id.split('/')[-1]}-{b_slug}" + (f"-{params['model']}" if "model" in params else "")
            dst = out / "alpha" / f"{slug}.mkv"
            log(f"bench: {m.id} on {b} {info['frames']} frames")
            res, peak = _isolated(
                EngineRef.of(run_eng, MATTE.family),
                req,
                b,
                params,
                out / "work" / slug,
                dst,
                utilization=utilization,
            )
            if not res["ok"]:
                status = "oom" if res["kind"] == "oom" else "failed"
                row = _blank(m.id, b, status, f"{res['kind']}: {res['message']}", params)
                row["peak_rss_gb"] = None if peak is None else round(peak, 3)
            else:
                row = {"engine": m.id, "backend": b, "status": "ok", "reason": res.get("why") or ""}
                row |= {"params": {k: v for k, v in res["params"].items() if k in props}}
                row["frames"] = res["frames"]
                row["wall_s"] = round(res["wall_s"], 3)
                row["fps"] = round(res["frames"] / res["wall_s"], 3)
                row["rtf"] = round(res["wall_s"] / info["seconds"], 3)
                row["peak_rss_gb"] = None if peak is None else round(peak, 3)
                row["alpha"] = str(dst.relative_to(out))
                if utilization:
                    row["utilization"] = res.get("utilization") or {}
                    row["utilization_gate"] = utilization_gate(row)
                row |= measure(clip, dst, info["f0"], info["f1"], info["fps"])
                row["budget_rtf"], row["budget_met"] = None, False
            if machine:
                row["machine"] = machine
            if m.isolation == "subprocess":
                row["licence"] = m.licence
                if m.terms:
                    row["terms"] = m.terms
            _budget(row)
            rows.append(row)
            log(f"bench: {m.id} on {b}: {row['status']} {row.get('fps')} fps, rss {row.get('peak_rss_gb')} GB")
            _write(out, stage, info, rows)  # partial result after every row: a stopped run loses nothing
    return _write(out, stage, info, rows)


def utilization_gate(row: dict, *, io_bound: dict | None = None) -> dict:
    """Bench pass/fail: GPU >=85%; CPU >=80% of allotted, unless measured I/O-bound work is declared."""
    util = row.get("utilization") or {}
    raw_backend = str(row.get("backend") or "cpu")
    backend = raw_backend.removeprefix("remote:")
    if io_bound:
        measured = {k: v for k, v in io_bound.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        passed = bool(measured)
        return {"passed": passed, "kind": "io", "target": None, "measured": measured, "reason": io_bound.get("reason")}
    if backend != "cpu":
        local = (util.get("gpu_busy_pct_steady") or {}).get("mean")
        remote = (util.get("remote_gpu_busy_pct_steady") or {}).get("mean")
        measured = remote if raw_backend.startswith("remote:") and remote is not None else local
        return {"passed": measured is not None and measured >= 85.0, "kind": "gpu", "target": 85.0, "measured": measured}
    allotted = int(util.get("allotted_cores") or 1)
    measured = (util.get("cpu_busy_cores_steady") or {}).get("mean")
    target = 0.8 * allotted
    return {"passed": measured is not None and measured >= target, "kind": "cpu", "target": target, "measured": measured}


def synthetic_clip(path: Path, seconds: float = 5.0) -> Path:
    """Create the deterministic 1080p source used by ``bench --utilization`` when no clip is supplied."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=1920x1080:rate=30",
        "-t",
        str(seconds),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        str(path),
    ]
    subprocess.run(cmd, check=True)
    return path


def _write(out: Path, stage: str, info: dict, rows: list[dict]) -> dict:
    doc = {"stage": stage, "clip": info, "machine": _machine(), "rows": list(rows)}
    plugins = sorted({(r["engine"], r["terms"]) for r in rows if r.get("terms")})
    if plugins:  # a plugin's licence travels with every result it produced, as in qa.json
        doc["plugins"] = [{"engine": e, "terms": t} for e, t in plugins]
    (out / f"bench-{stage}.json").write_text(json.dumps(doc, indent=2))
    return doc


def _machine() -> dict[str, Any]:
    from .compute import available_cores  # noqa: PLC0415
    from .hardware import max_memory_gb, total_ram_gb  # noqa: PLC0415

    return {"cpus": available_cores(), "ram_gb": round(total_ram_gb(), 1), "max_memory_gb": round(max_memory_gb(0), 1)}


def _gb(x: float | None) -> str:
    return "-" if x is None else f"{x:.1f} GB"  # None: not measurable on this OS (Windows has no ru_maxrss)


def table(res: dict) -> str:
    """The result as a markdown table (what the benchmark report page shows)."""
    head = "| engine | backend | status | fps | RTF (budget) | peak RSS | stability | halo | wall |\n|---|---|---|---|---|---|---|---|---|\n"
    lines = []
    for r in res["rows"]:
        model = (r.get("params") or {}).get("model") or (r.get("params") or {}).get("mediapipe_model")
        name = r["engine"] + (f" ({model})" if model else "")
        backend = r["backend"] + (f", {r['machine']}" if r.get("machine") else "")
        if r["status"] != "ok":
            peak = f"{r['peak_rss_gb']:.1f} GB" if r.get("peak_rss_gb") else "-"
            lines.append(
                f"| {name} | {backend} | {r['status'].replace('_', ' ')}: {r['reason']} | - | not met | {peak} | - | - | - |"
            )
            continue
        bud = f"{r['budget_rtf']:g} {'met' if r['budget_met'] else 'not met'}" if r["budget_rtf"] else "-"
        stab = "-" if r["stability"] is None else f"{r['stability'] * 100:.3f} %"
        halo = "-" if r["halo"] is None else f"{r['halo']:.3f}"
        lines.append(
            f"| {name} | {backend} | ok | {r['fps']:.2f} | {r['rtf']:.2f} ({bud}) | {_gb(r['peak_rss_gb'])} | "
            f"{stab} | {halo} | {r['wall_s']:.0f} s |"
        )
    return head + "\n".join(lines)


# ------------------------------------------------------------------------------------------------- stills
def contact_sheet(
    res: dict, out: Path, clip: Path, frame: int, crops: dict[str, tuple[float, float, float, float]], dst: Path
) -> Path:
    """A labelled JPEG: one row per ok engine (and the source), one column per crop, the subject over a flat red so a
    halo or a hole shows. ``frame`` is a source frame index of the clip; ``crops`` map a name to a normalised box."""
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

    from .engines.matte import decode_range, read_alpha  # noqa: PLC0415

    info = res["clip"]
    rgb = next(decode_range(clip, frame, frame + 1, info["fps"]))
    H, W = rgb.shape[:2]
    scale = 2
    rows: list[tuple[str, np.ndarray]] = [("source", rgb)]
    for r in res["rows"]:
        if r["status"] != "ok":
            continue
        for i, a in enumerate(read_alpha(out / r["alpha"])):
            if i == frame - info["f0"]:
                bg = np.empty_like(rgb)
                bg[:] = (200, 30, 30)
                al = a[..., None]
                comp = (rgb * al + bg * (1 - al)).astype(np.uint8)
                model = (r.get("params") or {}).get("model") or ""
                rows.append((f"{r['engine'].split('/')[-1]} {model} ({r['backend']})".replace("  ", " "), comp))
                break
    font = ImageFont.load_default(size=26)
    cw = [round(b[2] * W) * scale for b in crops.values()]
    label_w = 340
    sheet = Image.new(
        "RGB",
        (label_w + sum(cw) + 10 * (len(cw) + 1), 44 + len(rows) * (max(round(b[3] * H) for b in crops.values()) * scale + 10)),
        (24, 24, 24),
    )
    d = ImageDraw.Draw(sheet)
    x = label_w + 10
    for name, w in zip(crops, cw):
        d.text((x, 8), name, fill=(235, 235, 235), font=font)
        x += w + 10
    y = 44
    for label, img in rows:
        d.text((8, y + 8), label, fill=(235, 235, 235), font=font)
        x = label_w + 10
        for b, w in zip(crops.values(), cw):
            x0, y0, bw, bh = round(b[0] * W), round(b[1] * H), round(b[2] * W), round(b[3] * H)
            tile = Image.fromarray(img[y0 : y0 + bh, x0 : x0 + bw]).resize((bw * scale, bh * scale), Image.LANCZOS)
            sheet.paste(tile, (x, y))
            x += w + 10
        y += max(round(b[3] * H) for b in crops.values()) * scale + 10
    dst.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(dst, quality=88, optimize=True)
    return dst
