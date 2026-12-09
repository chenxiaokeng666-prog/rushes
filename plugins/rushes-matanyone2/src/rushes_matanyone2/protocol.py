"""``rushes-engine-matanyone2``: the Rushes subprocess engine protocol (version 1) for the ``matte`` family.

Rushes starts the program once per request, writes one JSON line ``{"rushes_engine": 1, "op": ...}`` to stdin and
reads JSON lines from stdout until the result:

- ``manifest`` -> ``{"ok": true, "manifest": {...}}`` (id ``matte/matanyone2``, licence, backends cuda then cpu,
  params, ``unit = "range"``, ``terms``);
- ``probe`` -> ``{"ok": true, "available": bool}`` (never fails);
- ``run`` -> ``{"progress": x}`` lines, then ``{"ok": true, "res": {"alpha": <file in out_dir>, "frames": n}}`` or
  ``{"ok": false, "error": {"kind", "message"}}``.

Command line (for people, not Rushes): ``--licence`` prints the model's licence, ``--fetch-weights --accept-licence``
downloads the weights from the upstream release, ``--version`` prints the version, ``--check`` probes the backends.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, TextIO

from . import __version__, licence, model, video

ENGINE_ID = "matte/matanyone2"
PROTOCOL = 1
PROGRESS_EVERY_S = 5.0
ERROR_KINDS = ("unavailable", "oom", "bad_input", "failed")

PARAMS: dict[str, Any] = {
    "seed": {
        "type": "string",
        "enum": ["auto", "mask", "sam3"],
        "default": "auto",
        "description": "First-frame subject mask. auto: Rushes mattes the first frame of each range with its best "
        "built-in engine (BiRefNet, else MediaPipe) and thresholds it at 0.5; mask: the image seed_mask names, a path "
        "inside the take folder; sam3: SAM 3 with the text prompt (opt-in, gated weights, unverified). With auto and "
        "mask the plugin only reads the mask Rushes hands it.",
    },
    "seed_mask": {
        "type": "string",
        "default": "",
        "description": "seed = mask: a first-frame mask image (white = subject), relative to the take folder.",
    },
    "max_size": {
        "type": "integer",
        "minimum": 0,
        "default": 1080,
        "description": "MatAnyone 2 runs with the short side at most this many px (0 = full size); the alpha comes "
        "back at full size. 1080 keeps 1080p native and 4K under about 16 GB.",
    },
    "warmup": {
        "type": "integer",
        "minimum": 0,
        "maximum": 50,
        "default": 10,
        "description": "First-frame refinement passes before the video runs (MatAnyone 2's n_warmup).",
    },
    "erode_dilate": {
        "type": "integer",
        "minimum": 0,
        "maximum": 64,
        "default": 10,
        "description": "Kernel in px of the dilate-then-erode applied to the first-frame mask (MatAnyone 2's r_dilate / r_erode).",
    },
    "prompt": {
        "type": "string",
        "minLength": 1,
        "default": "person",
        "description": "SAM 3 text prompt for the subject.",
    },
}


def manifest() -> dict[str, Any]:
    return {
        "id": ENGINE_ID,
        "family": "matte",
        "version": f"{__version__}+matanyone2-{model.MODEL_VERSION}",
        "licence": licence.SPDX,
        "isolation": "subprocess",
        "backends": ["cuda", "cpu"],
        "params_schema": {"type": "object", "additionalProperties": False, "properties": PARAMS},
        "weights": [f"matanyone2.pth sha256:{model.WEIGHTS_SHA256}"],
        "unit": "range",
        "overlap_s": 0.5,
        "mem_gb": 6.0,
        "idle_timeout_s": 900,
        "terms": licence.TERMS,
        "first_frame_mask": True,
    }


class Failure(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind if kind in ERROR_KINDS else "failed"
        self.message = message


def _params(given: dict | None) -> dict[str, Any]:
    p = {k: v["default"] for k, v in PARAMS.items()}
    for k, v in (given or {}).items():
        if k not in PARAMS:
            raise Failure("bad_input", f"unknown parameter {k!r}; known: {', '.join(PARAMS)}")
        p[k] = v
    if not isinstance(p["seed_mask"], str):
        raise Failure("bad_input", f"seed_mask must be a path string, got {p['seed_mask']!r}")
    if p["seed"] not in PARAMS["seed"]["enum"]:
        raise Failure("bad_input", f"seed must be one of {PARAMS['seed']['enum']}, got {p['seed']!r}")
    for k in ("max_size", "warmup", "erode_dilate"):
        if not isinstance(p[k], int) or isinstance(p[k], bool) or p[k] < 0:
            raise Failure("bad_input", f"{k} must be a non-negative integer, got {p[k]!r}")
    return p


def run(req: dict, backend: str, params: dict, say) -> dict:  # noqa: ANN001
    """One range: seed mask, matte, alpha file. Returns ``res``; raises Failure."""
    try:
        rush, f0, f1, fps = Path(req["rush"]), int(req["f0"]), int(req["f1"]), float(req["fps"])
        out_dir = Path(req["out_dir"])
    except (KeyError, TypeError, ValueError) as e:
        raise Failure("bad_input", f"request needs rush, f0, f1, fps and out_dir: {e}") from e
    if f1 <= f0 or f0 < 0 or fps <= 0:
        raise Failure("bad_input", f"bad range {f0}..{f1} at {fps} fps")
    if backend not in ("cuda", "cpu"):
        raise Failure("unavailable", f"backend {backend} is not offered")
    p = _params(params)
    seed_path = req.get("seed_mask")
    if p["seed"] != "sam3" and not seed_path:
        raise Failure("bad_input", f"seed = {p['seed']!r} but the request carries no seed_mask (Rushes provides it)")
    ok, why = model.runtime_status(backend)
    if not ok:
        raise Failure("unavailable", why)
    try:
        size = video.display_size(rush)
        frames = video.decode_range(rush, f0, f1, fps)
        first = next(frames, None)
        if first is None:
            raise Failure("bad_input", f"{rush.name} has no frames in {f0}..{f1}")
        if seed_path and p["seed"] != "sam3":
            seed = video.load_mask(Path(seed_path), size)
            how = "seed mask"
        else:
            seeder = model.load_seeder(backend)
            seed = seeder.mask(first, p["prompt"])
            del seeder
            model.free(backend)
            how = "SAM 3"
        matter = model.load_matter(backend, p)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "alpha.mkv"
        last = [time.monotonic()]
        total = f1 - f0

        def chain():  # noqa: ANN202
            yield first
            yield from frames

        def counted():  # noqa: ANN202
            for i, a in enumerate(matter.run(chain(), seed)):
                if time.monotonic() - last[0] >= PROGRESS_EVERY_S:
                    say({"progress": round((i + 1) / total, 4)})
                    last[0] = time.monotonic()
                yield a

        n = video.write_alpha(out, counted(), size, fps)
    except Failure:
        raise
    except model.ModelError as e:
        raise Failure(e.kind, str(e)) from e
    except video.VideoError as e:
        raise Failure(e.kind, str(e)) from e
    except MemoryError as e:
        raise Failure("oom", f"out of memory on {backend}") from e
    except Exception as e:  # noqa: BLE001 - GPU runtime errors move Rushes to the next backend; CPU ones are bugs
        kind = "oom" if "OutOfMemory" in type(e).__name__ else ("unavailable" if backend != "cpu" else "failed")
        raise Failure(kind, f"{type(e).__name__}: {e}") from e
    if n == 0:
        raise Failure("bad_input", f"{rush.name} has no frames in {f0}..{f1}")
    print(f"matanyone2: {n} frames {f0}..{f0 + n} at {size[0]}x{size[1]} on {backend}, seeded by {how}", file=sys.stderr)
    return {"alpha": str(out), "frames": n}


def serve(stdin: TextIO, stdout: TextIO) -> int:
    def say(obj: dict) -> None:
        stdout.write(json.dumps(obj) + "\n")
        stdout.flush()

    line = stdin.readline()
    try:
        msg = json.loads(line)
        if not isinstance(msg, dict):
            raise ValueError("not an object")
    except ValueError as e:
        say({"ok": False, "error": {"kind": "failed", "message": f"bad request line: {e}"}})
        return 2
    if msg.get("rushes_engine") != PROTOCOL:
        say({"ok": False, "error": {"kind": "failed", "message": f"protocol {msg.get('rushes_engine')!r} not supported (1)"}})
        return 2
    # No licence notice here: Rushes captures this stderr, so it prints the terms itself on first load.
    op = msg.get("op")
    if op == "manifest":
        say({"ok": True, "manifest": manifest()})
    elif op == "probe":
        try:
            ok, _ = model.runtime_status(str(msg.get("backend")))
        except Exception:  # noqa: BLE001 - a probe never fails
            ok = False
        say({"ok": True, "available": bool(ok)})
    elif op == "run":
        try:
            res = run(msg.get("req") or {}, str(msg.get("backend")), msg.get("params") or {}, say)
        except Failure as e:
            say({"ok": False, "error": {"kind": e.kind, "message": e.message}})
            return 1
        say({"ok": True, "res": res})
    else:
        say({"ok": False, "error": {"kind": "failed", "message": f"unknown op {op!r}"}})
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--version" in argv:
        print(f"rushes-engine-matanyone2 {__version__} (MatAnyone 2 {model.MODEL_VERSION})")
        return 0
    if "--licence" in argv or "--license" in argv:
        print(licence.full_text())
        return 0
    if "--fetch-weights" in argv:
        print(licence.TERMS)
        if "--accept-licence" not in argv:
            print("\nNot downloaded: read the licence above (--licence for the full text), then re-run with --accept-licence.")
            return 3
        try:
            p = model.fetch_weights()
        except (OSError, model.ModelError) as e:
            print(f"download failed: {e}", file=sys.stderr)
            return 1
        print(f"weights: {p} (sha256 {model.WEIGHTS_SHA256})")
        return 0
    if "--check" in argv:
        licence.first_run_notice()  # a person at a terminal: the terms once per machine
        for b in ("cuda", "cpu"):
            ok, why = model.runtime_status(b)
            print(f"{b}: {'available' if ok else 'not available: ' + why}")
        return 0
    if argv:
        print(__doc__)
        return 2
    return serve(sys.stdin, protocol_stdout())


def protocol_stdout() -> TextIO:
    """Keep stdout for protocol lines only: the real stdout moves to a private descriptor, and file descriptor 1
    (``print`` in the model libraries, C extensions) goes to stderr, where Rushes keeps it for error messages."""
    sys.stdout.flush()
    fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(fd, "w", encoding="utf-8", buffering=1)


if __name__ == "__main__":
    sys.exit(main())
