"""External Node tools Rushes installs and pins itself (ADR 0008): ``rushes tools install hyperframes``.

HyperFrames is installed **pinned** from the committed lockfile (``rushes/data/node/hyperframes/package-lock.json``)
into ``<user cache>/node/hyperframes@<pin>`` (``RUSHES_HYPERFRAMES_DIR`` moves it) with ``npm ci --ignore-scripts``,
together with the headless browser it renders in (``chrome-headless-shell`` at the version HyperFrames 0.10.25
manages, downloaded by the pinned ``@puppeteer/browsers`` into the same folder). That command is the only network use;
``rushes run`` never downloads: the browser path is fixed by ``HYPERFRAMES_BROWSER_PATH`` and every invocation runs
with telemetry, update checks and automatic installs turned off (`hyperframes_env`). Never ``npx <pkg>@latest``.

Node comes from ``RUSHES_NODE`` (a path to the ``node`` binary), else the node recorded at install time, else Rushes'
private Node, else ``node`` on ``PATH``; it must be at least 22.19. When none is (Debian 13 ships Node 20), ``rushes
tools install hyperframes`` offers to fetch the private Node: the build pinned in the component registry (``node``:
version, and a url and sha256 per platform from nodejs.org, ADR 0015), verified and unpacked atomically into
``<user data>/node/<version>`` (`fetch_node`). ``--yes`` fetches without asking.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
import urllib.request
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from .contract import RushesError
from .util import log, user_cache_dir, user_data_dir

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
NODE_NEED = "22.19+"
INSTALL_CMD = "rushes tools install hyperframes"
INSTALL_YES_CMD = "rushes tools install hyperframes --yes"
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


def _private_candidate() -> str | None:
    try:
        exe = private_node_bin(node_pin()["version"], node_platform())
    except (RushesError, OSError, KeyError, ValueError):
        return None
    return str(exe) if exe.is_file() else None


def node_candidates(d: Path | None = None) -> list[tuple[str, tuple[int, int, int] | None]]:
    """Every node Rushes would consider, in order, with its version (None: not runnable): ``RUSHES_NODE``, the node
    recorded at install time, the private Node (`fetch_node`), ``node`` on ``PATH``."""
    cands = [os.environ.get("RUSHES_NODE"), _manifest(d or install_dir()).get("node"), _private_candidate(), shutil.which("node")]
    out: list[tuple[str, tuple[int, int, int] | None]] = []
    for c in dict.fromkeys(c for c in cands if c):
        out.append((c, _version(c)))
    return out


def find_node(d: Path | None = None) -> tuple[str | None, str]:
    """``(path to a node >= 22.19, "")`` or ``(None, why not)``."""
    seen = []
    for c, v in node_candidates(d):
        if v and v >= NODE_MIN:
            return c, ""
        seen.append(f"{c} ({'.'.join(map(str, v)) if v else 'not runnable'})")
    need = ".".join(map(str, NODE_MIN))
    return None, (f"Node >= {need} needed; found {', '.join(seen)}" if seen else f"Node >= {need} not found") + (
        f" (run: {INSTALL_CMD}, which can fetch a private Node; or set RUSHES_NODE to its path)"
    )


def node_problem(d: Path | None = None) -> str:
    """What is wrong with Node, in a few words ("Node 20 is too old (need 22.19+)"); "" when a good one is found."""
    cands = node_candidates(d)
    if any(v and v >= NODE_MIN for _, v in cands):
        return ""
    vs = [v for _, v in cands if v]
    if vs:
        return f"Node {max(vs)[0]} is too old (need {NODE_NEED})"
    return f"Node not found (need {NODE_NEED})" if not cands else f"Node is not runnable (need {NODE_NEED})"


def graphics_status(st: dict[str, Any] | None = None) -> dict[str, Any]:
    """``{on, reason, fix}``: whether motion graphics can render here (HyperFrames ready), and if not why, in the
    words doctor and the graphics stage use."""
    st = st if st is not None else hyperframes_status()
    if st["ok"]:
        return {"on": True, "reason": "", "fix": ""}
    reason = (node_problem() if st.get("node") is None else "") or st["reason"]
    return {"on": False, "reason": reason, "fix": INSTALL_CMD}


# ------------------------------------------------------------------------------------------------- private Node
_ARCH = {"x86_64": "x64", "amd64": "x64", "x64": "x64", "aarch64": "arm64", "arm64": "arm64"}
_OS = {"linux": "linux", "darwin": "darwin", "windows": "win"}


def node_pin(registry: list[dict] | None = None) -> dict[str, Any]:
    """The pinned Node from the component registry: ``{version, files: {platform: {url, sha256}}}``."""
    from . import deps  # noqa: PLC0415

    comps = deps.load() if registry is None else registry
    c = next((c for c in comps if c.get("id") == "node"), None)
    if c is None or not c.get("files"):
        raise RushesError("internal", "the component registry has no pinned Node (id: node)", fix="reinstall rushes")
    return {"version": str(c["pinned_version"]), "files": dict(c["files"])}


def node_platform(system: str | None = None, machine: str | None = None) -> str:
    """This machine as nodejs.org names its builds (``linux-x64``, ``darwin-arm64``, ``win-x64`` ...); a platform
    without a pinned build is ``missing_tool`` naming the way out."""
    sysname = (system or platform.system()).lower()
    mach = (machine or platform.machine()).lower()
    plat = f"{_OS.get(sysname, sysname)}-{_ARCH.get(mach, mach)}"
    if plat not in ("linux-x64", "linux-arm64", "darwin-x64", "darwin-arm64", "win-x64"):
        raise RushesError(
            "missing_tool",
            f"no pinned Node build for {system or platform.system()} {machine or platform.machine()}",
            fix=f"install Node {NODE_NEED} yourself (nodejs.org) and set RUSHES_NODE to its node binary",
        )
    return plat


def private_node_dir(version: str) -> Path:
    """Where the private Node of ``version`` lives: ``<user data>/node/<version>`` (`rushes.util.user_data_dir`)."""
    return user_data_dir() / "node" / version


def private_node_bin(version: str, plat: str) -> Path:
    d = private_node_dir(version)
    return d / "node.exe" if plat.startswith("win") else d / "bin" / "node"


def _extract(archive: Path, dest: Path, zip_: bool) -> None:
    """Unpack ``archive`` into ``dest``; a member that would land outside it (or a link that points outside) fails."""
    if zip_:
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                pp = PurePosixPath(n.replace("\\", "/"))
                if pp.is_absolute() or ".." in pp.parts or re.match(r"^[A-Za-z]:", n):
                    raise RushesError("stage_failed", f"the Node archive has an unsafe member {n!r}; nothing stored")
            z.extractall(dest)
        return
    with tarfile.open(archive) as tf:
        if hasattr(tarfile, "data_filter"):
            try:
                tf.extractall(dest, filter="data")
            except tarfile.FilterError as e:
                raise RushesError("stage_failed", f"the Node archive has an unsafe member ({e}); nothing stored") from e
            return
        root = dest.resolve()
        for m in tf.getmembers():  # Python without extraction filters (3.11 before 3.11.4)
            target = (dest / m.name).resolve()
            # a symlink's target is relative to its folder; a hard link's names another member, from the archive root
            link = (target.parent / m.linkname).resolve() if m.issym() else (dest / m.linkname).resolve() if m.islnk() else root
            if not target.is_relative_to(root) or not link.is_relative_to(root) or m.isdev():
                raise RushesError("stage_failed", f"the Node archive has an unsafe member {m.name!r}; nothing stored")
        tf.extractall(dest)  # noqa: S202 - every member checked above


def _remove(p: Path) -> None:
    """Remove ``p`` whatever it is: a link or a file is unlinked (a link's target is never touched), a folder removed."""
    try:
        if p.is_symlink() or p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p)
    except OSError as e:
        log(f"node: could not remove {p} ({e}); remove it by hand")


def fetch_node(*, pin: dict[str, Any] | None = None, plat: str | None = None) -> Path:
    """Download the pinned Node for ``plat`` (default this machine), check its sha256, unpack it into a temp folder
    beside `private_node_dir` and rename it into place: a failure at any step stores nothing. A complete private Node
    is kept (no download). Returns the node binary. The only network use besides ``models fetch`` and the HyperFrames
    install itself."""
    from .models import _check_url  # noqa: PLC0415 - the same https rule as model downloads

    pin = pin or node_pin()
    plat = plat or node_platform()
    ver = pin["version"]
    exe = private_node_bin(ver, plat)
    if exe.is_file():
        return exe
    f = (pin.get("files") or {}).get(plat)
    if not f:
        raise RushesError("missing_tool", f"no pinned Node build for {plat}", fix=f"install Node {NODE_NEED}; set RUSHES_NODE")
    try:
        _check_url(f["url"])
    except RushesError as e:
        raise RushesError("usage", f"refusing to fetch Node over {f['url']}: https only", fix=e.fix) from e
    dest = private_node_dir(ver)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex
    part = dest.parent / f".{ver}-{tag}.part"
    tmp = dest.parent / f".{ver}-{tag}.tmp"
    old = dest.parent / f".{ver}-{tag}.old"
    try:
        log(f"node {ver}: downloading {f['url']}")
        h = hashlib.sha256()
        req = urllib.request.Request(f["url"], headers={"User-Agent": "rushes-tools"})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as out:  # noqa: S310 - checked above
            for chunk in iter(lambda: r.read(1 << 20), b""):
                h.update(chunk)
                out.write(chunk)
        if h.hexdigest() != f["sha256"]:
            raise RushesError(
                "stage_failed",
                f"node {ver} ({plat}): sha256 {h.hexdigest()[:16]}... is not the pinned {f['sha256'][:16]}...; nothing stored",
                fix="retry; if it persists, the download is not the pinned build (a proxy or a changed file)",
            )
        tmp.mkdir()
        try:
            _extract(part, tmp, zip_=f["url"].endswith(".zip"))
        except (tarfile.TarError, zipfile.BadZipFile, EOFError) as e:
            raise RushesError(
                "stage_failed",
                f"node {ver} ({plat}): the archive cannot be unpacked ({type(e).__name__}: {e}); nothing stored",
                fix="retry; if it persists, the download is not the pinned build",
            ) from e
        tops = [p for p in tmp.iterdir()]
        top = tops[0] if len(tops) == 1 and tops[0].is_dir() else tmp
        got = top / exe.relative_to(dest)
        if not got.is_file():
            raise RushesError("stage_failed", f"node {ver} ({plat}): the archive has no {exe.relative_to(dest)}; nothing stored")
        if (dest.exists() or dest.is_symlink()) and not exe.is_file():  # a leftover without the binary
            os.replace(dest, old)
        try:
            os.replace(top, dest)
        except OSError:
            if not exe.is_file():  # another process put it there first: keep theirs
                raise
    except OSError as e:
        raise RushesError(
            "stage_failed",
            f"node {ver}: download or unpack failed: {e}",
            fix=f"retry; if it keeps failing, remove {dest} and retry",
        ) from e
    finally:
        part.unlink(missing_ok=True)
        shutil.rmtree(tmp, ignore_errors=True)
        _remove(old)
    log(f"node {ver}: ready in {dest}")
    return exe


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
