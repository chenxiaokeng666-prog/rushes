"""Wheel build hook: build the web UI (ui/) and ship it as rushes/data/ui, where `rushes serve` looks first.

Runs `npm ci --ignore-scripts && npm run build` in ui/ for a regular wheel. Skipped for editable installs (a source
checkout serves ui/dist directly) and when there is no ui/ folder. RUSHES_UI_PREBUILT=1 uses an existing ui/dist
without running npm (a release job that built it in an earlier step).

npm runs with its own cache, ``--cache <XDG cache>/rushes-npm`` (``npm_cache_dir``), unless the user set
``npm_config_cache``: a ``~/.npm`` holding root-owned files (left by an earlier ``sudo npm``) then cannot fail the build
with EACCES. A failed npm step names the fix."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


def npm_cache_dir() -> Path | None:
    """The private npm cache for the UI build (``$XDG_CACHE_HOME/rushes-npm``, else ``~/.cache/rushes-npm``), or None
    when the user chose one with ``npm_config_cache`` (npm reads it in any letter case)."""
    if any(k.lower() == "npm_config_cache" and v for k, v in os.environ.items()):
        return None
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "rushes-npm"


def _npm(npm: str, args: list[str], ui: Path, cache: Path | None) -> None:
    """Run one npm step in ``ui`` (output streams through; stderr kept for the error), with the private cache."""
    cmd = [npm, *args] + (["--cache", str(cache)] if cache is not None else [])
    r = subprocess.run(cmd, cwd=ui, stderr=subprocess.PIPE, text=True, errors="replace")
    sys.stderr.write(r.stderr or "")
    if r.returncode == 0:
        return
    err = (r.stderr or "").strip()
    eacces = "EACCES" in err or "EPERM" in err
    where = f"npm_config_cache={cache}" if cache is not None else "npm_config_cache=<a folder you own>"
    why = (
        "npm could not write its cache (EACCES: a folder owned by another user, often ~/.npm after an earlier sudo npm)"
        if eacces
        else "the web UI build failed"
    )
    raise RuntimeError(
        f"npm {' '.join(args)} failed (exit {r.returncode}): {why}.\n"
        f"  fix: build with another npm cache: {where} uv build\n"
        "  or give ~/.npm back to your user: sudo chown -R $USER ~/.npm\n"
        f"  npm said: {err[-600:]}"
    )


def ui_dist(root: Path, *, prebuilt: bool, npm: str | None) -> Path | None:
    """The built ui/dist to ship, building it first unless prebuilt. None when the tree has no UI."""
    ui = root / "ui"
    if not (ui / "package.json").is_file():
        return None
    if not prebuilt:
        if not npm:
            raise RuntimeError("building the rushes wheel needs Node.js/npm for the web UI (ui/); install Node >= 22")
        cache = npm_cache_dir()
        _npm(npm, ["ci", "--ignore-scripts"], ui, cache)
        _npm(npm, ["run", "build"], ui, cache)
    dist = ui / "dist"
    if not (dist / "index.html").is_file():
        raise RuntimeError(f"{dist} has no index.html after the UI build")
    return dist


class UIBuildHook(BuildHookInterface):
    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict) -> None:
        if self.target_name != "wheel" or version == "editable":
            return
        dist = ui_dist(Path(self.root), prebuilt=os.environ.get("RUSHES_UI_PREBUILT") == "1", npm=shutil.which("npm"))
        if dist is not None:
            build_data["force_include"][str(dist)] = "rushes/data/ui"
