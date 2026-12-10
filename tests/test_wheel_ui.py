"""The wheel ships the built web UI as rushes/data/ui (hatch_build.py), where `rushes serve` looks first."""

from __future__ import annotations

import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
uv_only = pytest.mark.skipif(shutil.which("uv") is None or shutil.which("git") is None, reason="needs uv and git")

FAKE_NPM = """#!/bin/sh
# stands in for npm: records its argv, `run build` writes dist/index.html
echo "$@" >> "$NPM_LOG"
if [ "$1" = run ] && [ "$2" = build ]; then mkdir -p dist/assets && echo '<!doctype html><title>rushes</title>' > dist/index.html && echo x > dist/assets/app.js; fi
"""


def _tree(tmp_path: Path) -> Path:
    """The tracked source tree (as in an sdist) with a stand-in ui/ instead of the real one."""
    dst = tmp_path / "src-tree"
    files = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout.decode().split("\0")
    for f in files:
        if not f or f.startswith("ui/") or not (ROOT / f).is_file():
            continue
        (dst / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dst / f)
    (dst / "ui").mkdir(exist_ok=True)
    (dst / "ui" / "package.json").write_text('{"name": "rushes-ui", "private": true}')
    return dst


def _build(tree: Path, tmp_path: Path, **env: str) -> tuple[subprocess.CompletedProcess, list[str]]:
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    (bin_ / "npm").write_text(FAKE_NPM)
    (bin_ / "npm").chmod(0o755)
    log = tmp_path / "npm.log"
    e = os.environ | {"PATH": f"{bin_}:{os.environ['PATH']}", "NPM_LOG": str(log)} | env
    out = tmp_path / "wheel"
    r = subprocess.run(["uv", "build", "--wheel", "-q", "-o", str(out), str(tree)], env=e, capture_output=True, text=True)
    names = []
    for w in out.glob("*.whl"):
        names = zipfile.ZipFile(w).namelist()
    return r, names


@uv_only
@pytest.mark.slow
def test_wheel_contains_the_built_ui(tmp_path):
    r, names = _build(_tree(tmp_path), tmp_path)
    assert r.returncode == 0, r.stderr
    assert "rushes/data/ui/index.html" in names and "rushes/data/ui/assets/app.js" in names
    assert (tmp_path / "npm.log").read_text().splitlines() == ["ci --ignore-scripts", "run build"]


@uv_only
@pytest.mark.slow
def test_prebuilt_ui_is_shipped_without_running_npm(tmp_path):
    tree = _tree(tmp_path)
    (tree / "ui" / "dist").mkdir()
    (tree / "ui" / "dist" / "index.html").write_text("<!doctype html>")
    r, names = _build(tree, tmp_path, RUSHES_UI_PREBUILT="1")
    assert r.returncode == 0, r.stderr
    assert "rushes/data/ui/index.html" in names and not (tmp_path / "npm.log").exists()
