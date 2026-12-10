"""Wheel build hook: build the web UI (ui/) and ship it as rushes/data/ui, where `rushes serve` looks first.

Runs `npm ci --ignore-scripts && npm run build` in ui/ for a regular wheel. Skipped for editable installs (a source
checkout serves ui/dist directly) and when there is no ui/ folder. RUSHES_UI_PREBUILT=1 uses an existing ui/dist
without running npm (a release job that built it in an earlier step)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


def ui_dist(root: Path, *, prebuilt: bool, npm: str | None) -> Path | None:
    """The built ui/dist to ship, building it first unless prebuilt. None when the tree has no UI."""
    ui = root / "ui"
    if not (ui / "package.json").is_file():
        return None
    if not prebuilt:
        if not npm:
            raise RuntimeError("building the rushes wheel needs Node.js/npm for the web UI (ui/); install Node >= 22")
        subprocess.run([npm, "ci", "--ignore-scripts"], cwd=ui, check=True)
        subprocess.run([npm, "run", "build"], cwd=ui, check=True)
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
