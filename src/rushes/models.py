"""Model weights: hashed downloads, separate from `rushes run` (`rushes models list|fetch|path`).

Rushes never hosts weights. ``components/registry.yaml`` (the ``models:`` list) points at the upstream release file of
each model with a sha256 pin and a size. ``fetch`` is the only code that touches the network: it streams to a temp file
next to the target, checks size and sha256, and renames into place, so a wrong or truncated download stores nothing.
``model_path`` is offline: it returns the verified location or raises ``missing_tool`` with the fetch command.
A plugin-tier model (non-permissive licence) needs ``accept_licence``. If upstream removes a file the entry is
``unavailable`` and engines report it (DESIGN section 19).

The **core set** (``core_set: true`` in the registry; `core_ids`) is the permissively licensed models a default run
uses (face finding, face landmarks, the MediaPipe segmenters: 21 MB; the CTC word aligner the built-in profiles' filler
cuts need: 378 MB): ``rushes models fetch --core`` fetches them all, and
``rushes doctor`` names that command while any is missing. A run never downloads on its own: when a stage degrades
for a missing model, `degraded` logs one WARNING per run with the command and emits a ``notice`` event (``fix``) for
the GUI. With ``models.auto_fetch_core = true`` in the profile it fetches the model instead, on first need, with
progress events.
"""

from __future__ import annotations

import copy
import hashlib
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from .cache import atomic_write
from .contract import RushesError
from .util import log, user_cache_dir

if TYPE_CHECKING:
    from .pipeline import Ctx

CHUNK = 1 << 20
TIMEOUT_S = 60
CORE_CMD = "rushes models fetch --core"
# progress(model id, file name, bytes so far, file size): called per chunk while a file downloads
Progress = Callable[[str, str, int, int], None]


def models_dir() -> Path:
    """``RUSHES_MODELS``, else ``<user cache>/models`` (``$XDG_CACHE_HOME/rushes/models`` on Linux)."""
    env = os.environ.get("RUSHES_MODELS")
    return Path(env) if env else user_cache_dir() / "models"


_LOAD_CACHE: dict[tuple[str, int, int], list[dict]] = {}


def load(path: Path | None = None) -> list[dict]:
    """The registry's ``models:`` list. The parse (about 100 ms: the file holds every component too) is cached per
    file version (path, size, mtime); each call returns its own copy."""
    from .deps import registry_path  # noqa: PLC0415

    p = path or registry_path()
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key not in _LOAD_CACHE:
        _LOAD_CACHE.clear()
        _LOAD_CACHE[key] = list(yaml.safe_load(p.read_text()).get("models") or [])
    return copy.deepcopy(_LOAD_CACHE[key])


def _entry(id: str, registry: list[dict] | None) -> dict:
    reg = load() if registry is None else registry
    for m in reg:
        if m["id"] == id:
            return m
    raise RushesError("usage", f"no model {id!r} in the registry", fix="rushes models list")


def _files(m: dict) -> list[Path]:
    root = models_dir() / m["id"]
    return [root / f["name"] for f in m["files"]]


def _stamp(p: Path) -> Path:
    return p.with_name(p.name + ".sha256")


def _intact(p: Path, f: dict, *, deep: bool) -> bool:
    """Right size and a stamp (written only after a verified fetch) that matches the pin; ``deep`` re-hashes the file."""
    if not p.is_file() or p.stat().st_size != f["size"]:
        return False
    try:
        if _stamp(p).read_text().strip() != f["sha256"]:
            return False
    except OSError:
        return False
    return not deep or _sha256(p) == f["sha256"]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def status(m: dict) -> str:
    """``fetched`` (right size on disk), ``unavailable`` (upstream removed it) or ``missing``."""
    if all(_intact(p, f, deep=False) for p, f in zip(_files(m), m["files"], strict=True)):
        return "fetched"
    return "unavailable" if m.get("unavailable") else "missing"


def listing(registry: list[dict] | None = None) -> list[dict]:
    return [
        {
            "id": m["id"],
            "name": m.get("name", m["id"]),
            "licence": m["licence"],
            "tier": m["tier"],
            "size": sum(f["size"] for f in m["files"]),
            "status": status(m),
        }
        for m in (load() if registry is None else registry)
    ]


def model_path(id: str, *, registry: list[dict] | None = None) -> Path:
    """The verified local file (the folder for a multi-file model); offline."""
    m = _entry(id, registry)
    if status(m) != "fetched":
        raise RushesError("missing_tool", f"model {id} is not downloaded", fix=f"rushes models fetch {id}")
    files = _files(m)
    return files[0] if len(files) == 1 else files[0].parent


def _check_url(url: str) -> None:
    u = urllib.parse.urlparse(url)
    loopback = u.hostname in {"127.0.0.1", "localhost", "::1"}
    if u.scheme != "https" and not (u.scheme == "http" and loopback):
        raise RushesError("usage", f"refusing non-https model url {url}", fix="registry urls must be https")


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    """Every redirect target goes through the same scheme check as the registry url."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ANN201
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(f: dict, dest: Path, mid: str, progress: Progress | None = None) -> None:
    _check_url(f["url"])
    req = urllib.request.Request(f["url"], headers={"user-agent": "rushes-models"})
    try:
        with urllib.request.build_opener(_HttpsOnly).open(req, timeout=TIMEOUT_S) as r, atomic_write(dest) as tmp:
            h, n = hashlib.sha256(), 0
            with open(tmp, "wb") as out:
                while chunk := r.read(CHUNK):
                    h.update(chunk)
                    n += len(chunk)
                    out.write(chunk)
                    if n > f["size"]:
                        break
                    if progress is not None:
                        progress(mid, f["name"], n, f["size"])
            if n != f["size"]:
                raise RushesError(
                    "stage_failed",
                    f"{mid}: {f['name']} is {'more than ' if n > f['size'] else ''}{n} bytes, the registry pins {f['size']}; nothing stored",
                    fix=f"retry `rushes models fetch {mid}`; if it persists upstream changed the file, run `rushes deps check`",
                )
            if h.hexdigest() != f["sha256"]:
                raise RushesError(
                    "stage_failed",
                    f"{mid}: {f['name']} sha256 {h.hexdigest()} does not match the pinned {f['sha256']}; nothing stored",
                    fix="retry; if it persists upstream replaced the file, so the registry pin needs a reviewed update",
                )
        dest.with_name(dest.name + ".sha256").write_text(f["sha256"] + "\n")
    except RushesError:
        raise
    except urllib.error.HTTPError as e:
        if e.code in (404, 410):
            raise RushesError(
                "engine_unavailable",
                f"{mid}: upstream no longer serves {f['url']} (HTTP {e.code})",
                fix="the registry entry is unavailable; use another model or the cpu fallback engine",
            ) from e
        raise RushesError("stage_failed", f"{mid}: download failed, HTTP {e.code}", fix="retry later") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise RushesError("stage_failed", f"{mid}: download failed: {e}", fix="check the network and retry") from e


def fetch(id: str, *, accept_licence: bool = False, registry: list[dict] | None = None, progress: Progress | None = None) -> Path:
    """Download and verify a model (the only network use); returns :func:`model_path`. Safe to repeat."""
    m = _entry(id, registry)
    if m["tier"] != "core" and not accept_licence:
        raise RushesError(
            "licence_blocked",
            f"{id} is {m['licence']} (tier {m['tier']}): not a permissive licence",
            fix=f"read the licence, then run `rushes models fetch {id} --accept-licence`",
        )
    if m.get("unavailable"):
        raise RushesError(
            "engine_unavailable", f"{id}: upstream removed this file; the registry marks it unavailable", fix="use another model"
        )
    for p, f in zip(_files(m), m["files"], strict=True):
        if not _intact(p, f, deep=True):
            _download(f, p, id, progress)
    return model_path(id, registry=registry)


# ------------------------------------------------------------------------------------------------- the core set
def core_ids(registry: list[dict] | None = None) -> list[str]:
    """The core set: entries flagged ``core_set: true`` that are permissive (``tier: core``) and still available."""
    reg = load() if registry is None else registry
    return [m["id"] for m in reg if m.get("core_set") and m.get("tier") == "core" and not m.get("unavailable")]


def missing_core(registry: list[dict] | None = None) -> list[str]:
    """Core-set models that are not fetched (offline)."""
    reg = load() if registry is None else registry
    return [i for i in core_ids(reg) if status(_entry(i, reg)) != "fetched"]


def fetch_core(*, registry: list[dict] | None = None, progress: Progress | None = None) -> list[dict]:
    """Fetch every missing core-set model (verified, as `fetch`); ``[{id, path}]`` of what was fetched."""
    reg = load() if registry is None else registry
    return [{"id": i, "path": str(fetch(i, registry=reg, progress=progress))} for i in missing_core(reg)]


def fix_for(ids: list[str], registry: list[dict] | None = None) -> str:
    """The one command that fetches ``ids``: ``rushes models fetch --core`` when they are all in the core set."""
    core = set(core_ids(registry))
    if ids and all(i in core for i in ids):
        return CORE_CMD
    return "; ".join(f"rushes models fetch {i}" for i in ids) or CORE_CMD


def degraded(ctx: Ctx, ids: list[str], what: str, *, fix: str | None = None) -> bool:
    """A stage is about to degrade (``what``) because models ``ids`` are not downloaded.

    With ``models.auto_fetch_core`` on, fetch them now (permissive models only; progress events) and return True: the
    caller tries again. Otherwise (or when the fetch fails) log one WARNING per run naming the command, emit a
    ``notice`` event with the fix (``fix``, default `fix_for`), and return False. Never touches the network unless the
    profile asked for it."""
    ids = [i for i in dict.fromkeys(ids) if i]
    if not ids:
        return False
    fix = fix or fix_for(ids)
    problem = ""
    failed = [i for i in ids if f"fetch-failed:{i}" in ctx.model_notices]
    if ctx.p("models.auto_fetch_core", False) and failed:
        problem = " (models.auto_fetch_core: the fetch failed earlier in this run)"
    elif ctx.p("models.auto_fetch_core", False):
        try:
            reg = load()
            for mid in ids:
                if _entry(mid, reg).get("tier") != "core":
                    raise RushesError("licence_blocked", f"{mid} is not a permissive model", fix=fix)
                last = [-1.0]

                def tell(m: str, name: str, done: int, total: int, _last: list[float] = last) -> None:
                    frac = done / total if total else 1.0
                    if frac - _last[0] >= 0.05 or done >= total:
                        _last[0] = frac
                        ctx.events.progress(message=f"fetching {m} ({name}): {frac:.0%} of {total / 1e6:.1f} MB")

                fetch(mid, registry=reg, progress=tell)
                log(f"models: fetched {mid} (models.auto_fetch_core)")
            return True
        except RushesError as e:
            problem = f" (models.auto_fetch_core: {e.message})"
            ctx.model_notices.update(f"fetch-failed:{i}" for i in ids)  # one try per model and run (no network)
    seen = ctx.model_notices  # one notice per subject (what) and fix: analyze's face models and transcribe's aligner
    names = ", ".join(ids)  # share `rushes models fetch --core` but are different news
    msg = f"{what}: {'core model' if fix == CORE_CMD else 'model'}{'s' if len(ids) > 1 else ''} {names} "
    msg += f"{'are' if len(ids) > 1 else 'is'} not downloaded{problem}"
    if f"{what}\n{fix}" not in seen:
        seen.add(f"{what}\n{fix}")
        log(f"WARNING: {msg}; run: {fix}")
        ctx.events.notice("warning", msg, fix=fix, models=ids)
    return False
