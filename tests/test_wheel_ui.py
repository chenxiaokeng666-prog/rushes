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
    calls = (tmp_path / "npm.log").read_text().splitlines()
    assert [c.split(" --cache ")[0] for c in calls] == ["ci --ignore-scripts", "run build"]
    assert all(c.endswith("/rushes-npm") for c in [c.split(" --cache ")[1] for c in calls]), calls


@uv_only
@pytest.mark.slow
def test_prebuilt_ui_is_shipped_without_running_npm(tmp_path):
    tree = _tree(tmp_path)
    (tree / "ui" / "dist").mkdir()
    (tree / "ui" / "dist" / "index.html").write_text("<!doctype html>")
    r, names = _build(tree, tmp_path, RUSHES_UI_PREBUILT="1")
    assert r.returncode == 0, r.stderr
    assert "rushes/data/ui/index.html" in names and not (tmp_path / "npm.log").exists()


# ---------------------------------------------------------------------------------------------- private npm cache
FAKE_NPM_EACCES = """#!/bin/sh
echo "$@" >> "$NPM_LOG"
echo "npm error code EACCES" >&2
echo "npm error syscall mkdir" >&2
echo "npm error path $HOME/.npm/_cacache/index-v5/aa" >&2
echo "npm error errno -13" >&2
exit 243
"""


def _hook(monkeypatch):  # noqa: ANN202
    """hatch_build.py as a module, with a stand-in for hatchling (not installed in the test environment)."""
    import importlib.util
    import sys
    import types

    iface = types.ModuleType("hatchling.builders.hooks.plugin.interface")
    iface.BuildHookInterface = type("BuildHookInterface", (), {})
    for name in ("hatchling", "hatchling.builders", "hatchling.builders.hooks", "hatchling.builders.hooks.plugin"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, iface.__name__, iface)
    spec = importlib.util.spec_from_file_location("rushes_hatch_build", ROOT / "hatch_build.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _npm(tmp_path: Path, script: str) -> Path:
    npm = tmp_path / "bin" / "npm"
    npm.parent.mkdir(exist_ok=True)
    npm.write_text(script)
    npm.chmod(0o755)
    return npm


def _ui(tmp_path: Path) -> Path:
    root = tmp_path / "tree"
    (root / "ui").mkdir(parents=True)
    (root / "ui" / "package.json").write_text('{"name": "rushes-ui", "private": true}')
    return root


@pytest.mark.skipif(os.name == "nt", reason="a shell-script npm")
def test_ui_build_uses_a_private_npm_cache(tmp_path, monkeypatch):
    hb = _hook(monkeypatch)
    monkeypatch.delenv("npm_config_cache", raising=False)
    monkeypatch.delenv("NPM_CONFIG_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("NPM_LOG", str(tmp_path / "npm.log"))
    dist = hb.ui_dist(_ui(tmp_path), prebuilt=False, npm=str(_npm(tmp_path, FAKE_NPM)))
    assert (dist / "index.html").is_file()
    cache = tmp_path / "xdg" / "rushes-npm"
    assert (tmp_path / "npm.log").read_text().splitlines() == [
        f"ci --ignore-scripts --cache {cache}",
        f"run build --cache {cache}",
    ]


@pytest.mark.skipif(os.name == "nt", reason="a shell-script npm")
def test_ui_build_keeps_the_users_npm_cache_setting(tmp_path, monkeypatch):
    hb = _hook(monkeypatch)
    monkeypatch.setenv("npm_config_cache", str(tmp_path / "mine"))
    monkeypatch.setenv("NPM_LOG", str(tmp_path / "npm.log"))
    hb.ui_dist(_ui(tmp_path), prebuilt=False, npm=str(_npm(tmp_path, FAKE_NPM)))
    assert (tmp_path / "npm.log").read_text().splitlines() == ["ci --ignore-scripts", "run build"]


@pytest.mark.skipif(os.name == "nt", reason="a shell-script npm")
def test_ui_build_eacces_names_the_fix(tmp_path, monkeypatch):
    hb = _hook(monkeypatch)
    monkeypatch.delenv("npm_config_cache", raising=False)
    monkeypatch.delenv("NPM_CONFIG_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("NPM_LOG", str(tmp_path / "npm.log"))
    with pytest.raises(RuntimeError) as e:
        hb.ui_dist(_ui(tmp_path), prebuilt=False, npm=str(_npm(tmp_path, FAKE_NPM_EACCES)))
    msg = str(e.value)
    assert "npm ci" in msg and "EACCES" in msg and "exit 243" in msg
    assert "npm_config_cache=" in msg and "uv build" in msg
    assert "sudo chown -R $USER ~/.npm" in msg
