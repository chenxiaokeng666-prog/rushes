"""ffprobe / ffmpeg helpers. ffmpeg is always an external program (never linked), whatever its build licence."""

from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

from .util import out, stderr_of

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mts", ".mxf"}
AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus"}


def probe(p: str | Path) -> dict:
    return json.loads(out(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", p]))


def duration(p: str | Path) -> float:
    return float(probe(p)["format"]["duration"])


def video_stream(pr: dict) -> dict | None:
    return next(
        (s for s in pr["streams"] if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")), None
    )


def audio_streams(pr: dict) -> list[dict]:
    return [s for s in pr["streams"] if s.get("codec_type") == "audio"]


def fps_of(stream: dict) -> float:
    r = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "30/1"
    try:
        f = float(Fraction(r))
    except (ZeroDivisionError, ValueError):
        f = 0.0
    return f if f > 0 else 30.0


def _rate(r: str | None) -> float:
    try:
        return float(Fraction(r or "0/1"))
    except (ZeroDivisionError, ValueError):
        return 0.0


def detect_vfr(path: str | Path, stream: dict | None = None, packets: int = 300, spread: float = 0.1) -> tuple[bool, dict]:
    """Variable frame rate? True when the container rate (r_frame_rate) and the average rate disagree by more than 1 %,
    or when frame durations over the first ``packets`` frames spread by more than ``spread`` of their median
    (less one timebase tick of rounding). Returns the verdict and the evidence."""
    vs = stream if stream is not None else video_stream(probe(path))
    if vs is None:
        return False, {}
    r, avg = _rate(vs.get("r_frame_rate")), _rate(vs.get("avg_frame_rate"))
    raw = out(
        [
            *("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time"),
            *("-of", "csv=p=0", "-read_intervals", f"%+#{packets}", path),
        ]
    )
    pts = sorted(float(x) for x in (s.strip(",") for s in raw.split()) if re.fullmatch(r"-?[\d.]+", x))
    d = sorted(b - a for a, b in zip(pts, pts[1:]) if b > a)
    med = d[len(d) // 2] if d else 0.0
    tick = _rate(vs.get("time_base"))  # one timebase tick of rounding is not variation (1 ms in Matroska)
    jitter = max(0.0, d[-1] - d[0] - tick) / med if med > 0 else 0.0
    rate_gap = abs(r - avg) / avg if r > 0 and avg > 0 else 0.0
    ev = {"r_frame_rate": round(r, 4), "avg_frame_rate": round(avg, 4), "duration_spread": round(jitter, 4)}
    return rate_gap > 0.01 or jitter > spread, ev


def count_frames(p: str | Path) -> int:
    """Video frames in a file, counted from packets (no decode): exact for intra-only FFV1 and for H.264/HEVC/AV1."""
    raw = out(
        [
            *("ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets"),
            *("-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", p),
        ]
    )
    return int(raw.strip().strip(",") or 0)


def fps_rational(fps: float) -> Fraction:
    """The exact rate behind a float frame rate: 29.97002997 -> 30000/1001, 25.0 -> 25/1 (denominator at most 1001)."""
    return Fraction(fps).limit_denominator(1001)


def cfr_filter(fps: float) -> str:
    """The conform to constant frame rate, applied at the first decode that needs frames (render, picture stages).

    The rate is exact (``fps=30000/1001``), so the output timebase is one frame: after this filter a frame's PTS is
    its frame index, and ``trim=start_pts=a:end_pts=b`` cuts frames ``[a, b)`` exactly, with or without input seeking.
    """
    r = fps_rational(fps)
    return f"fps={r.numerator}/{r.denominator}"


def r128(path: str | Path) -> dict:
    """EBU R128 integrated loudness, LRA, true peak and momentary/short-term series via ffmpeg ebur128."""
    e = stderr_of(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-v",
            "verbose",
            "-i",
            path,
            "-af",
            "ebur128=peak=true:framelog=verbose",
            "-f",
            "null",
            "-",
        ]
    )
    M = [float(v) for v in re.findall(r"\bM:\s*(-?[\d.]+)", e)]
    S = [float(v) for v in re.findall(r"\bS:\s*(-?[\d.]+)", e)]
    summ = e[e.rfind("Summary:") :]

    def g(k: str) -> float:
        m = re.search(k + r":\s+(-?[\d.]+|-inf)", summ)
        return float(m.group(1)) if m and m.group(1) != "-inf" else -70.0

    return {
        "I": g("I"),
        "LRA": g("LRA"),
        "TP": g("Peak"),
        "M_max": max(M) if M else None,
        "S_max": max(S) if S else None,
        "M": M,
        "S": S,
    }


def detect_runs(path: str | Path, vf: str) -> str:
    return stderr_of(["ffmpeg", "-hide_banner", "-i", path, "-vf", vf, "-an", "-f", "null", "-"])
