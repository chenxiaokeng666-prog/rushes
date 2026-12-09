import os
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "sample-take"
os.environ.setdefault("RUSHES_QUIET", "1")


@pytest.fixture
def sample_take(tmp_path: Path) -> Path:
    d = tmp_path / "take"
    d.mkdir()
    for f in ("take.mp4", "transcript.json"):
        shutil.copy(SAMPLE / f, d / f)
    return d


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


os.environ.setdefault("RUSHES_VALIDATE_ARTIFACTS", "1")  # CI validates every artifact write


@pytest.fixture
def ctx_factory(tmp_path: Path):
    """A Ctx on a bare profile holding only the given flat keys (plus hardware.accel and plugins.allow)."""
    from rushes.pipeline import Ctx
    from rushes.profiles import Profile

    def make(**values):
        prof = Profile(name="t", path=tmp_path / "t.toml", values={"hardware.accel": "auto", "plugins.allow": [], **values})
        take = tmp_path / "take"
        take.mkdir(exist_ok=True)
        return Ctx(take=take, outdir=take / "_rushes" / "t", profile=prof)

    return make
