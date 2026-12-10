"""Measure lip sync inside one video file: how far its picture lags (or leads) its own audio.

``python -m rushes.sync_probe <video> [--audio FILE] [--start S] [--windows N] [--window S]``

For each window the probe decodes the picture at 30 fps (640 px wide) and the audio at 16 kHz from the same seek point,
finds the face with YuNet, and measures mouth-region motion (mean absolute frame difference around the mouth). It
cross-correlates that motion with the voice's RMS envelope over lags of +/- 500 ms. Speech energy and mouth movement
rise and fall together, so the lag of the peak is the picture's delay relative to the audio: positive means the
picture is LATE (shows a word after it is heard). Mouths open slightly before the sound they make, so a file in
perfect sync reads about -100 to -150 ms with the jawOpen signal (a public interview clip reads -133 ms); compare files
against each other (the source camera file, the master's face shots) rather than against 0. The median over windows is the file's lip-sync offset; windows
whose peak is weak are reported but left out.

A camera recording whose picture lags its own audio (capture latency) is fixed by a per-rush video delay; a value
near 0 here rules that out and points at the edit instead. Read-only: it never writes next to the footage.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

FPS = 30.0
WIDTH = 640
SR = 16000
MAX_LAG = 15  # frames: +/- 500 ms


def _probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


def _frames(path: Path, start: float, dur: float) -> np.ndarray:
    """Grey frames at FPS, WIDTH wide, from ``start`` for ``dur`` seconds (accurate seek)."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    st = json.loads(probe)["streams"][0]
    h = round(int(st["height"]) * WIDTH / int(st["width"]) / 2) * 2
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(path), "-map", "0:v:0",
         "-vf", f"fps={FPS},scale={WIDTH}:{h}", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        capture_output=True,
        check=True,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, h, WIDTH, 3)


def _audio(path: Path, start: float, dur: float) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(path), "-map", "0:a:0",
         "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, np.float32)


def _jaw_open(frames: np.ndarray, model: Path) -> np.ndarray:
    """Per-frame MediaPipe face-landmarker ``jawOpen`` blendshape (0 closed .. 1 open); NaN where no face."""
    import mediapipe as mp  # noqa: PLC0415
    from mediapipe.tasks.python import vision  # noqa: PLC0415
    from mediapipe.tasks.python.core.base_options import BaseOptions  # noqa: PLC0415

    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        num_faces=1,
    )
    out = np.full(len(frames), np.nan)
    with vision.FaceLandmarker.create_from_options(opts) as lm:
        for i, rgb in enumerate(frames):
            res = lm.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), int(i * 1000 / FPS)
            )
            if res.face_blendshapes:
                for b in res.face_blendshapes[0]:
                    if b.category_name == "jawOpen":
                        out[i] = float(b.score)
                        break
    return out


def _mouth_motion(frames: np.ndarray) -> np.ndarray:
    """Per-frame mouth-region motion; NaN where no face is found."""
    from .engines.face import YUNET_MODEL, _yunet_session, yunet_detect  # noqa: PLC0415
    from .models import model_path  # noqa: PLC0415

    sess = _yunet_session(str(model_path(YUNET_MODEL)), "cpu")
    out = np.full(len(frames), np.nan)
    prev = None
    for i, rgb in enumerate(frames):
        faces = yunet_detect(sess, rgb, 0.6, 0.3)
        if not faces:
            prev = None
            continue
        (x, y, w, h, _), pts = max(faces, key=lambda f: f[0][2] * f[0][3])
        mx, my = pts["mouth"]
        x0, x1 = int(max(0, mx - 0.35 * w)), int(min(rgb.shape[1], mx + 0.35 * w))
        y0, y1 = int(max(0, my - 0.15 * h)), int(min(rgb.shape[0], my + 0.25 * h))
        if x1 - x0 < 8 or y1 - y0 < 8:
            prev = None
            continue
        g = rgb[y0:y1, x0:x1].mean(axis=2)
        # a fixed 32x20 grid so a slightly moving box compares like with like
        ys = np.linspace(0, g.shape[0] - 1, 20).astype(int)
        xs = np.linspace(0, g.shape[1] - 1, 32).astype(int)
        g = g[np.ix_(ys, xs)]
        if prev is not None:
            out[i] = float(np.abs(g - prev).mean())
        prev = g
    return out


def _envelope(audio: np.ndarray, n: int) -> np.ndarray:
    hop = SR / FPS
    env = np.zeros(n)
    for i in range(n):
        a = audio[int(i * hop) : int((i + 1) * hop)]
        env[i] = float(np.sqrt((a * a).mean())) if len(a) else 0.0
    return env


def _band(x: np.ndarray, lo: float = 1.5, hi: float = 8.0) -> np.ndarray:
    """Keep the 1.5-8 Hz band (syllable rate) of a FPS-rate signal."""
    f = np.fft.rfft(x - x.mean())
    hz = np.fft.rfftfreq(len(x), 1 / FPS)
    f[(hz < lo) | (hz > hi)] = 0
    return np.fft.irfft(f, len(x))


def lag_frames(motion: np.ndarray, env: np.ndarray, max_lag: int = MAX_LAG) -> tuple[int, float, float]:
    """(lag, peak correlation, peak/median ratio): the shift of ``motion`` relative to ``env`` that correlates best.
    A positive lag means the motion (picture) happens ``lag`` frames after the matching audio."""
    n = min(len(motion), len(env))
    m, e = motion[:n].copy(), env[:n].copy()
    ok = np.isfinite(m)
    if ok.sum() < 3 * max_lag:
        return 0, 0.0, 0.0
    m[~ok] = np.nanmean(m)
    m, e = _band(m), _band(e)  # syllable-rate band: drift and frame noise out
    m = (m - m.mean()) / (m.std() + 1e-9)
    e = (e - e.mean()) / (e.std() + 1e-9)
    scores = []
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            c = float(np.mean(m[lag:] * e[: n - lag]))
        else:
            c = float(np.mean(m[: n + lag] * e[-lag:]))
        scores.append(c)
    k = int(np.argmax(scores))
    med = float(np.median(np.abs(scores))) + 1e-9
    return k - max_lag, scores[k], scores[k] / med


def measure(
    video: Path,
    audio: Path | None = None,
    start: float = 0.0,
    windows: int = 6,
    window: float = 20.0,
    landmarker: Path | None = None,
) -> dict:
    total = _probe_duration(video)
    span = max(window, total - start)
    step = max(window, (span - window) / max(1, windows - 1))
    rows = []
    for i in range(windows):
        t = start + i * step
        if t + window > total + 0.01:
            break
        fr = _frames(video, t, window)
        au = _audio(audio or video, t, window)
        motion = _jaw_open(fr, landmarker) if landmarker else _mouth_motion(fr)
        env = _envelope(au, len(fr))
        lag, corr, ratio = lag_frames(motion, env)
        face = float(np.isfinite(motion).mean())
        rows.append({"t": round(t, 2), "lag_ms": round(lag * 1000 / FPS), "corr": round(corr, 3), "peak_ratio": round(ratio, 2),
                     "face": round(face, 2)})  # fmt: skip
    good = [r for r in rows if r["corr"] >= 0.15 and r["peak_ratio"] >= 2.0 and r["face"] >= 0.5]
    lag = float(np.median([r["lag_ms"] for r in good])) if good else None
    return {"video": str(video), "audio": str(audio or video), "signal": "jawOpen" if landmarker else "mouth motion", "windows": rows, "used": len(good), "lag_ms": lag,
            "meaning": "positive = picture late (behind the voice)"}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rushes.sync_probe", description=__doc__.split("\n\n")[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("--audio", type=Path, default=None, help="audio file on the same clock (default: the video's own)")
    ap.add_argument("--start", type=float, default=1.0, help="first window start (s); >0 so both streams seek alike")
    ap.add_argument("--windows", type=int, default=6)
    ap.add_argument("--window", type=float, default=20.0, help="seconds per window")
    ap.add_argument(
        "--landmarker",
        type=Path,
        default=None,
        help="MediaPipe face_landmarker.task: uses the jawOpen blendshape (much cleaner than mouth motion)",
    )
    a = ap.parse_args(argv)
    res = measure(a.video, a.audio, a.start, a.windows, a.window, a.landmarker)
    print(json.dumps(res, indent=1))
    return 0 if res["lag_ms"] is not None else 2


if __name__ == "__main__":
    sys.exit(main())
