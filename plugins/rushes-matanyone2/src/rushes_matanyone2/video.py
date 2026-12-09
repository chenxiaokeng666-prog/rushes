"""Frames in and alpha out, through ffmpeg as a program, exactly on the grid Rushes renders on.

The plugin is a separate program with its own environment, so it cannot import Rushes. It reproduces the matte port's
contract (rushes ``engines/matte.py``): frames ``[f0, f1)`` of the rush conformed to a constant ``fps`` from the rush's
start (``fps=<exact rational>``), at its display size, up to ``TAIL_CLONE`` frames past the end cloned from the last
one; the alpha is an FFV1 ``gray16le`` file at that size and rate. The plugin's protocol test decodes a clip with this
module and with Rushes' own ``decode_range`` and requires the same frames.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable, Iterator
from fractions import Fraction
from pathlib import Path

import numpy as np

TAIL_CLONE = 2
PREROLL_S = 1.0
NTSC_BASES = (24, 30, 48, 60, 120, 240)
SNAP = 0.001


class VideoError(Exception):
    """ffmpeg or ffprobe failed on the input (bad_input) or the output (failed)."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def fps_rational(fps: float) -> Fraction:
    """The exact rate behind a float rate: the nearest integer or NTSC rate within 0.1 %, else the closest fraction
    with a denominator of at most 1001 (the same rule as Rushes)."""
    if fps <= 0:
        return Fraction(fps).limit_denominator(1001)
    cands = [Fraction(round(fps))] + [Fraction(n * 1000, 1001) for n in NTSC_BASES]
    best = min((c for c in cands if c > 0), key=lambda c: abs(float(c) - fps))
    if abs(float(best) - fps) <= SNAP * fps:
        return best
    return Fraction(fps).limit_denominator(1001)


def display_size(path: Path) -> tuple[int, int]:
    """Width and height as ffmpeg decodes the picture (after its automatic rotation)."""
    try:
        out = subprocess.run(  # noqa: S603 - fixed program, file path argument
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
            capture_output=True,
            check=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise VideoError("bad_input", f"ffprobe could not read {Path(path).name}: {e}") from e
    vs = next((s for s in json.loads(out).get("streams", []) if s.get("codec_type") == "video"), None)
    if vs is None:
        raise VideoError("bad_input", f"{Path(path).name} has no video stream")
    w, h = int(vs.get("width") or 0), int(vs.get("height") or 0)
    rot = int((vs.get("tags") or {}).get("rotate", 0) or 0)
    for sd in vs.get("side_data_list") or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    return (h, w) if abs(rot) % 180 == 90 else (w, h)


def decode_range(rush: Path, f0: int, f1: int, fps: float) -> Iterator[np.ndarray]:
    """RGB uint8 frames ``[f0, f1)`` of ``rush`` conformed to ``fps``, at its display size."""
    w, h = display_size(rush)
    r = fps_rational(fps)
    ss = max(0.0, f0 / fps - PREROLL_S)
    seek = ["-ss", f"{ss:.6f}"] if ss > 0 else []
    vf = f"setpts=PTS+{ss:.6f}/TB," if ss > 0 else ""
    vf += f"fps={r.numerator}/{r.denominator},tpad=stop_mode=clone:stop={TAIL_CLONE},"
    vf += f"trim=start_pts={f0}:end_pts={f1},setpts=PTS-STARTPTS"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", *seek, "-i", str(rush), "-map", "0:v:0", "-an", "-vf", vf]
    cmd += ["-fps_mode", "passthrough", "-frames:v", str(f1 - f0), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    size = w * h * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)  # noqa: S603
    assert proc.stdout is not None
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    except BaseException:  # the consumer stopped early (GeneratorExit) or failed: stop ffmpeg quietly
        proc.kill()
        proc.communicate()
        raise
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise VideoError("bad_input", f"ffmpeg could not decode {Path(rush).name}: {err.decode(errors='replace')[-300:]}")


def write_alpha(path: Path, frames: Iterable[np.ndarray], size: tuple[int, int], fps: float) -> int:
    """Encode float 0..1 frames (H x W) as FFV1 gray16le at ``size`` (w, h); returns the frame count."""
    w, h = size
    r = fps_rational(fps)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "gray16le", "-s", f"{w}x{h}"]
    cmd += ["-framerate", f"{r.numerator}/{r.denominator}", "-i", "-", "-c:v", "ffv1", "-level", "3", "-g", "1"]
    cmd += ["-pix_fmt", "gray16le", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)  # noqa: S603
    assert proc.stdin is not None
    n = 0
    try:
        for a in frames:
            q = np.rint(np.clip(np.asarray(a, np.float32), 0.0, 1.0) * 65535.0).astype("<u2")
            if q.shape != (h, w):
                raise VideoError("failed", f"alpha frame is {q.shape[1]}x{q.shape[0]}, the file is {w}x{h}")
            try:
                proc.stdin.write(q.tobytes())
            except BrokenPipeError:
                break
            n += 1
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr else b""
    if proc.wait() != 0:
        raise VideoError("failed", f"ffmpeg could not write {Path(path).name}: {err.decode(errors='replace')[-300:]}")
    return n


def load_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
    """A user's first-frame mask as uint8 0/255 at ``size`` (w, h): greyscale, nearest-neighbour resize, >= 128 is
    the subject."""
    from PIL import Image  # noqa: PLC0415

    try:
        im = Image.open(path).convert("L")
    except OSError as e:
        raise VideoError("bad_input", f"seed mask {Path(path).name} is not an image: {e}") from e
    if im.size != size:
        im = im.resize(size, Image.NEAREST)
    m = np.where(np.asarray(im) >= 128, 255, 0).astype(np.uint8)
    if not m.any():
        raise VideoError("bad_input", f"seed mask {Path(path).name} is empty (no pixel >= 128)")
    return m
