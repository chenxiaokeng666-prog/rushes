"""Rushes core never imports, depends on or bundles the MatAnyone 2 plugin (ADR 0003, DESIGN 18 decision 4)."""

import ast
import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "rushes"
PLUGIN_SRC = ROOT / "plugins" / "rushes-matanyone2" / "src"
FORBIDDEN = ("rushes_matanyone2", "matanyone2", "sam3")


def test_no_core_module_imports_the_plugin_or_its_models():
    hits = []
    for py in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(py.read_text(), str(py))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in (
                "import_module",
                "__import__",
            ):
                names = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            hits += [f"{py.relative_to(ROOT)}: {n}" for n in names if n.split(".")[0] in FORBIDDEN]
    assert hits == []


def test_rushes_does_not_depend_on_the_plugin():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    deps = list(meta.get("dependencies", [])) + [d for ds in meta.get("optional-dependencies", {}).values() for d in ds]
    assert not [d for d in deps if "matanyone" in d.lower() or "sam3" in d.lower()]
    wheel = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert wheel["packages"] == ["src/rushes"]  # the plugins/ folder is never inside the rushes wheel


def test_importing_every_core_module_never_loads_the_plugin():
    """Every rushes module imported with the plugin importable (on sys.path): it must still not be loaded."""
    code = (
        "import importlib, pkgutil, sys, rushes\n"
        "for m in pkgutil.walk_packages(rushes.__path__, 'rushes.'):\n"
        "    if '.vendor' in m.name or m.name.endswith('__main__'): continue\n"
        "    try: importlib.import_module(m.name)\n"
        "    except Exception: pass\n"
        "from rushes.engines import builtin_ports\n"
        "builtin_ports()\n"
        "print(sorted(n for n in sys.modules if n.split('.')[0] in ('rushes_matanyone2', 'matanyone2', 'sam3')))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(PLUGIN_SRC)}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1] == "[]"
