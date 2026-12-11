"""Small shared helpers: subprocess wrappers, JSON IO, hashing, logging."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

QUIET = os.environ.get("RUSHES_QUIET") == "1"


def user_cache_dir() -> Path:
    """Rushes' user cache folder (models, range cache, encoder probe): ``RUSHES_CACHE``, else
    ``$XDG_CACHE_HOME/rushes``, else the platform's user cache folder."""
    if os.environ.get("RUSHES_CACHE"):
        return Path(os.environ["RUSHES_CACHE"])
    if os.environ.get("XDG_CACHE_HOME"):
        return Path(os.environ["XDG_CACHE_HOME"]) / "rushes"
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "rushes" / "cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "rushes"
    return Path.home() / ".cache" / "rushes"


def user_data_dir() -> Path:
    """Rushes' user data folder (a private Node runtime): ``RUSHES_DATA``, else ``$XDG_DATA_HOME/rushes``, else the
    platform's user data folder (``~/.local/share/rushes`` on Linux)."""
    if os.environ.get("RUSHES_DATA"):
        return Path(os.environ["RUSHES_DATA"])
    if os.environ.get("XDG_DATA_HOME"):
        return Path(os.environ["XDG_DATA_HOME"]) / "rushes"
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "rushes" / "data"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "rushes"
    return Path.home() / ".local" / "share" / "rushes"


def log(*a: Any) -> None:
    if not QUIET:
        print(f"[{time.strftime('%H:%M:%S')}]", *a, file=sys.stderr, flush=True)


def run(cmd: Iterable[Any], **k: Any) -> subprocess.CompletedProcess:
    k.setdefault("check", True)
    return subprocess.run([str(c) for c in cmd], **k)


def out(cmd: Iterable[Any], **k: Any) -> str:
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, check=True, **k).stdout


def stderr_of(cmd: Iterable[Any]) -> str:
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True).stderr


def ffmpeg_major(version_line: str) -> int | None:
    """Major version from the first line of ``ffmpeg -version``; None for git snapshots and unknown builds."""
    m = re.match(r"\s*ffmpeg version n?(\d+)\.", version_line)
    return int(m.group(1)) if m else None


@lru_cache(maxsize=1)
def filter_script_flag() -> str:
    """The ffmpeg option that reads a ``-filter_complex`` graph from a file.

    FFmpeg 7 added ``-/filter_complex <file>`` and FFmpeg 8 removed ``-filter_complex_script``; 6.x (Ubuntu 24.04)
    only has the old one. Git snapshots and unparsable versions are new builds, so they get the new form.
    """
    try:
        first = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return "-/filter_complex"
    major = ffmpeg_major(first.splitlines()[0] if first else "")
    return "-filter_complex_script" if major is not None and major < 7 else "-/filter_complex"


def which(name: str) -> str | None:
    return shutil.which(name)


def jload(p: str | Path) -> Any:
    return json.loads(Path(p).read_text())


def jsave(p: str | Path, d: Any) -> None:
    p = Path(p)
    from .cache import atomic_write  # noqa: PLC0415

    with atomic_write(p) as tmp:
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False))


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def norm_words(t: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", t.lower())


def fhash(paths: Iterable[str | Path]) -> str:
    """Cheap content key: path + size + first/last 1 MB of each file (takes can be many GB)."""
    h = hashlib.sha256()
    for p in paths:
        p = Path(p)
        h.update(p.name.encode())
        if not p.exists():
            h.update(b"missing")
            continue
        if p.is_dir():
            for c in sorted(p.rglob("*")):
                if c.is_file():
                    h.update(c.name.encode() + str(c.stat().st_size).encode())
            continue
        st = p.stat()
        h.update(str(st.st_size).encode())
        with open(p, "rb") as f:
            h.update(f.read(1 << 20))
            if st.st_size > 2 << 20:
                f.seek(-(1 << 20), 2)
                h.update(f.read())
    return h.hexdigest()[:16]


def vhash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def extract_json(txt: str) -> Any:
    """First JSON object/array in a model reply (tolerates ```json fences and prose)."""
    m = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", txt, re.S)
    if m:
        s = m.group(1)
    else:
        starts = [i for i in (txt.find("{"), txt.find("[")) if i >= 0]
        s = txt[min(starts) :] if starts else txt
    return json.JSONDecoder().raw_decode(s.strip())[0]


def srt_time(x: float) -> str:
    ms = int(round(max(0.0, x) * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def mmss(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"
