"""External Node tools Rushes installs and pins itself (ADR 0008): ``rushes tools install hyperframes``.

HyperFrames is installed **pinned** from the committed lockfile (``rushes/data/node/hyperframes/package-lock.json``)
into ``<user cache>/node/hyperframes@<pin>`` (``RUSHES_HYPERFRAMES_DIR`` moves it) with ``npm ci --ignore-scripts``,
together with the headless browser it renders in (``chrome-headless-shell`` at the version HyperFrames 0.10.25
manages, downloaded by the pinned ``@puppeteer/browsers`` into the same folder). That command is the only network use;
``rushes run`` never downloads: the browser path is fixed by ``HYPERFRAMES_BROWSER_PATH`` and every invocation runs
with telemetry, update checks and automatic installs turned off (`hyperframes_env`). Never ``npx <pkg>@latest``.

Node comes from ``RUSHES_NODE`` (a path to the ``node`` binary), else the node recorded at install time, else ``node``
on ``PATH``; it must be at least 22.19.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .contract import RushesError
from .util import log, user_cache_dir

HYPERFRAMES_PIN = "0.10.25"
CHROME_PIN = "158.0.8127.107"  # chrome-headless-shell HyperFrames 0.10.25 manages (its CHROME_VERSION)
# Folder digests of that build per platform, as HyperFrames 0.10.25 pins them (PINNED_SHELL_DIGESTS): sha256 over the
# sorted lines "<relative path>\0<sha256 of the file>\n" of the folder holding the executable.
CHROME_DIGESTS = frozenset(
    {
        "e145db2eb7e5c8d7fb85b2dcc403fc3e297c637f04a8e5f19ce830a62702cd3a",
        "457e8ac7106add4ecff4d4306c3348ce59663f1a8a57a84c30870849eb1e6ca5",
        "4eff4a51547d2fc519131b43c8d6b03f91ff3eef5ef98c843385feb6b07b6e42",
        "e106cb9bac55fec6b27917fc5841d59fcfdb9ee655e0e5006f0e0f23a4dbbdd2",
        "35dc67c347e189859659dee776c0fe1850c1900b686d916b5809ce4b82bc6a57",
    }
)
NODE_MIN = (22, 19, 0)
LOCK_DIR = Path(__file__).resolve().parent / "data" / "node" / "hyperframes"
MANIFEST = "rushes-install.json"

# Every HyperFrames call: no telemetry, no update check or self-install, no optional downloads, no skills sync, and the
# page may only reach the local render server.
QUIET_ENV = {
    "HYPERFRAMES_NO_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
    "HYPERFRAMES_NO_UPDATE_CHECK": "1",
    "HYPERFRAMES_NO_AUTO_INSTALL": "1",
    "HYPERFRAMES_NO_OPTIONAL_INSTALL": "1",
    "HYPERFRAMES_SKIP_SKILLS": "1",
    "HYPERFRAMES_NO_PREVIEW_DISCOVERY": "1",
    "PRODUCER_RESTRICT_PAGE_NETWORK": "true",
    "NPM_CONFIG_UPDATE_NOTIFIER": "false",
    "NPM_CONFIG_FUND": "false",
    "NPM_CONFIG_AUDIT": "false",
}
# Subcommands Rushes never runs (they upload, sign in or reach the vendor); the engine checks its own command line.
FORBIDDEN = frozenset(
    {"cloud", "auto", "share", "publish", "upload", "login", "auth", "feedback", "transcribe", "update", "upgrade"}
)


def install_dir() -> Path:
    """``RUSHES_HYPERFRAMES_DIR``, else ``<user cache>/node/hyperframes@<pin>``."""
    env = os.environ.get("RUSHES_HYPERFRAMES_DIR")
    return Path(env) if env else user_cache_dir() / "node" / f"hyperframes@{HYPERFRAMES_PIN}"


def _version(node: str) -> tuple[int, int, int] | None:
    try:
        out = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.match(r"v?(\d+)\.(\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def _manifest(d: Path) -> dict[str, Any]:
    try:
        return json.loads((d / MANIFEST).read_text())
    except (OSError, ValueError):
        return {}


def find_node(d: Path | None = None) -> tuple[str | None, str]:
    """``(path to a node >= 22.19, "")`` or ``(None, why not)``."""
    cands = [os.environ.get("RUSHES_NODE"), _manifest(d or install_dir()).get("node"), shutil.which("node")]
    seen = []
    for c in [c for c in cands if c]:
        v = _version(c)
        if v and v >= NODE_MIN:
            return c, ""
        seen.append(f"{c} ({'.'.join(map(str, v)) if v else 'not runnable'})")
    need = ".".join(map(str, NODE_MIN))
    return None, (f"Node >= {need} needed; found {', '.join(seen)}" if seen else f"Node >= {need} not found") + (
        " (set RUSHES_NODE to its path)"
    )


def chrome_path(d: Path) -> Path | None:
    p = _manifest(d).get("chrome")
    return Path(p) if p and Path(p).is_file() else None


def hyperframes_bin(d: Path) -> Path:
    return d / "node_modules" / "hyperframes" / "bin" / "hyperframes.mjs"


def hyperframes_status() -> dict[str, Any]:
    """``{ok, reason, dir, node, version, chrome}``: whether the pinned HyperFrames can render on this machine."""
    d = install_dir()
    st: dict[str, Any] = {
        "ok": False,
        "reason": "",
        "dir": str(d),
        "node": None,
        "version": None,
        "chrome": None,
        "pin": HYPERFRAMES_PIN,
    }
    node, why = find_node(d)
    st["node"] = node
    try:
        st["version"] = json.loads((d / "node_modules" / "hyperframes" / "package.json").read_text()).get("version")
    except (OSError, ValueError):
        pass
    ch = chrome_path(d)
    st["chrome"] = str(ch) if ch else None
    if node is None:
        st["reason"] = why
    elif st["version"] != HYPERFRAMES_PIN or not hyperframes_bin(d).is_file():
        st["reason"] = f"HyperFrames {HYPERFRAMES_PIN} is not installed in {d}"
    elif ch is None:
        st["reason"] = f"the pinned headless browser (chrome-headless-shell {CHROME_PIN}) is not installed in {d}"
    elif _manifest(d).get("lock_sha256") != _sha256(LOCK_DIR / "package-lock.json"):
        st["reason"] = f"the install in {d} was made from another lockfile: reinstall (rushes tools install hyperframes --force)"
    else:
        st["ok"] = True
    return st


def hyperframes_env(d: Path, base: dict[str, str] | None = None) -> dict[str, str]:
    """The environment of every HyperFrames call: telemetry and updates off, config and caches inside ``d``."""
    env = dict(os.environ if base is None else base)
    env.update(QUIET_ENV)
    env["HYPERFRAMES_CONFIG_DIR"] = str(d / "config")
    env["HYPERFRAMES_CACHE_DIR"] = str(d / "cache")  # render history and locks stay in the install, not ~/.cache
    env["HYPERFRAMES_HISTORY_ROOT"] = str(d / "cache" / "history")
    ch = chrome_path(d)
    if ch:
        env["HYPERFRAMES_BROWSER_PATH"] = str(ch)
    node, _ = find_node(d)
    if node:  # the pinned node first on PATH for any child process HyperFrames starts
        env["PATH"] = str(Path(node).parent) + os.pathsep + env.get("PATH", "")
    return env


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shell_digest(folder: Path) -> str:
    """HyperFrames' digest of a chrome-headless-shell folder (see CHROME_DIGESTS)."""
    names = sorted(
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and p.name not in ("debug.log", "chrome_debug.log")
    )
    lines = "".join(f"{n}\0{_sha256(folder / n)}\n" for n in names)
    return hashlib.sha256(lines.encode()).hexdigest()


def _run(cmd: list[str], cwd: Path, env: dict[str, str]) -> str:
    for a in cmd:
        if "@latest" in a or a in FORBIDDEN:
            raise RushesError("internal", f"refusing to run {' '.join(cmd)}: unpinned or uploading command")
    r = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RushesError("stage_failed", f"{' '.join(cmd[:3])} failed: {(r.stderr or r.stdout).strip()[-800:]}")
    return r.stdout


def install_hyperframes(force: bool = False) -> dict[str, Any]:
    """Install the pinned HyperFrames and its browser (the only network use). Idempotent: a complete install is kept."""
    d = install_dir()
    node, why = find_node(d)
    if node is None:
        raise RushesError("missing_tool", why, fix="install Node 22.19 or newer (nodejs.org), or set RUSHES_NODE")
    npm = Path(node).parent / ("npm.cmd" if os.name == "nt" else "npm")
    npm_cmd = [str(npm)] if npm.exists() else [shutil.which("npm") or "npm"]
    st = hyperframes_status()
    if st["ok"] and not force:
        log(f"hyperframes {HYPERFRAMES_PIN}: already installed in {d}")
        return st
    d.mkdir(parents=True, exist_ok=True)
    for f in ("package.json", "package-lock.json"):
        shutil.copyfile(LOCK_DIR / f, d / f)
    env = hyperframes_env(d)
    env["PATH"] = str(Path(node).parent) + os.pathsep + env.get("PATH", "")
    log(f"hyperframes {HYPERFRAMES_PIN}: npm ci into {d}")
    _run([*npm_cmd, "ci", "--ignore-scripts", "--no-audit", "--no-fund", "--omit=dev"], d, env)
    got = json.loads((d / "node_modules" / "hyperframes" / "package.json").read_text()).get("version")
    if got != HYPERFRAMES_PIN:
        raise RushesError("stage_failed", f"installed hyperframes {got}, expected {HYPERFRAMES_PIN}", fix="re-run with --force")
    browsers = d / "node_modules" / "@puppeteer" / "browsers" / "lib" / "main-cli.js"
    log(f"hyperframes {HYPERFRAMES_PIN}: chrome-headless-shell {CHROME_PIN} into {d / 'chrome'}")
    out = _run([node, str(browsers), "install", f"chrome-headless-shell@{CHROME_PIN}", "--path", str(d / "chrome")], d, env)
    exe = next(
        (Path(t) for t in out.split() if t.endswith("chrome-headless-shell") or t.endswith("chrome-headless-shell.exe")), None
    )
    if exe is None or not exe.is_file():
        raise RushesError("stage_failed", f"chrome-headless-shell {CHROME_PIN} did not install: {out.strip()[-400:]}")
    digest = shell_digest(exe.parent)
    if digest not in CHROME_DIGESTS:
        shutil.rmtree(d / "chrome", ignore_errors=True)
        raise RushesError(
            "stage_failed", f"chrome-headless-shell {CHROME_PIN}: folder digest {digest[:16]} is not a pinned build; removed"
        )
    cfg = d / "config"
    cfg.mkdir(exist_ok=True)
    (cfg / "config.json").write_text(json.dumps({"telemetryEnabled": False, "telemetryNoticeShown": True}) + "\n")
    man = {
        "hyperframes": HYPERFRAMES_PIN,
        "lock_sha256": _sha256(LOCK_DIR / "package-lock.json"),
        "chrome": str(exe),
        "chrome_version": CHROME_PIN,
        "chrome_digest": digest,
        "node": node,
    }
    (d / MANIFEST).write_text(json.dumps(man, indent=1) + "\n")
    st = hyperframes_status()
    if not st["ok"]:
        raise RushesError("stage_failed", f"hyperframes install incomplete: {st['reason']}")
    return st
