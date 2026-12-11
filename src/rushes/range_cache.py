"""Per-piece range cache for heavy engines (ADR 0005, DESIGN 8.4).

A ``unit = "range"`` engine (matte, depth, ...) is asked for one **Piece** at a time. ``BoundEngine.run`` pads the
request by the engine's ``overlap_s`` on each side (clamped at frame 0), runs only ranges the cache does not hold,
trims the result back to exactly ``f1 - f0`` frames and stores it content-addressed under
``<user cache>/rushes/range/<engine>/<key><ext>``. The key covers the full rush hash, the unpadded source frame range,
the engine fingerprint for the backend class that produced it (CPU and GPU kernels may differ, ADR 0011), the engine
params, the padding and every other request field. Editing one sentence therefore re-runs only the pieces whose source
range changed.

Contract for range engines:

* the request is a dataclass with ``rush`` (a file), ``f0``/``f1`` (**source** frame indices, end exclusive) and
  ``fps``; other fields, including a delay-aware ``tail_clone``, survive overlap padding and are part of the key
  (``Path`` fields by a cheap content fingerprint);
* the engine clamps ``f1`` to the end of the rush and reports the frames it produced in ``res.frames``;
* the result is a dataclass holding its frames in one file (or folder) named by the class variable ``range_field``,
  with ``trim(lead, keep, dst) -> result`` writing frames ``[lead, lead + keep)`` to ``dst``; its other fields are
  JSON values.

Every entry has a small record ``<key>.rec`` (JSON) next to its data with the last-use time, so least-recently-used
pruning never depends on file access times (often disabled by ``noatime``). ``rushes cache gc`` prunes to
``cache.range_max_gb`` (default 20 GB); every store also prunes to that cap; ``rushes cache info`` only reads. An
entry pruned by another process between lookup and use is a miss (the range runs again), never an error.

Not yet in the key (ADR 0005 lists it for stage keys): the external tool fingerprint an engine reports (for example
``ffmpeg -version``). ``Manifest`` has no tool-version field yet; until it does, an engine whose output depends on an
external program's version must fold that version into its ``version`` (or a param) to invalidate old ranges. Results handed back to a stage are hard
links (copies across file systems) in ``<run folder>/work/ranges/``, so pruning never pulls a file from under a run.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .cache import atomic_write, hashes_memo, rush_hash
from .util import fhash, log, user_cache_dir

if TYPE_CHECKING:
    from .engines.ports import BoundEngine
    from .pipeline import Ctx
    from .timeline import Piece

DEFAULT_MAX_GB = 20.0
GB = 1_000_000_000
GRACE_S = 600  # unrecorded data and temp files younger than this may belong to a store in progress
_KEY = re.compile(r"^[A-Za-z0-9_.-]+/[0-9a-f]{32}$")
_REC = ".rec"
_last_ns = 0


def default_root() -> Path:
    return user_cache_dir() / "range"


def piece_range(piece: Piece, fps: float, out_fps: float | None = None, offset: float = 0.0) -> tuple[int, int]:
    """A piece's **source** frame range at the rush's ``fps``: what a range engine is asked for and keyed on.

    ``offset`` is the rush's VIDEO offset from :func:`rushes.timeline.video_offset_s` (rush picture time = Take time +
    audio sync offset + picture delay), the same shift render applies.

    Output frame indices (``piece.f0``/``f1``) shift whenever an earlier piece changes; source frames do not, so an
    edit elsewhere leaves this piece's cache entry valid. At the output rate the count is exactly ``piece.frames``
    (the frames render cuts, carry-F7); at another rate it is the piece's duration in source frames.
    """
    s0 = max(0, round((piece.src0 + offset) * fps))  # render clamps the same way
    if out_fps is None or abs(out_fps - fps) < 1e-9:
        return s0, s0 + piece.frames
    return s0, s0 + max(1, round((piece.src1 - piece.src0) * fps))


def _now_ns() -> int:
    """Wall-clock nanoseconds, strictly increasing within the process (ties would make LRU order arbitrary)."""
    global _last_ns
    _last_ns = max(time.time_ns(), _last_ns + 1)
    return _last_ns


def _size(p: Path) -> int:
    """Bytes of a file or folder; 0 for what vanishes meanwhile (another process may be pruning)."""
    try:
        if p.is_dir():
            return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        return p.stat().st_size
    except OSError:
        return 0


def _remove(p: Path) -> None:
    if p.is_dir() and not p.is_symlink():
        shutil.rmtree(p, ignore_errors=True)
    else:
        p.unlink(missing_ok=True)


class RangeCache:
    """Content-addressed store of range results, pruned least-recently-used first to ``max_gb`` (1 GB = 10^9 bytes)."""

    def __init__(self, root: Path, max_gb: float):
        self.root = Path(root)
        self.max_gb = float(max_gb)

    def key(self, rush_hash: str, f0: int, f1: int, engine_fp: str, params: dict, *, engine: str = "") -> str:
        """``<engine>/<32 hex>``: the engine id names the folder; the hash covers everything that changes the frames."""
        blob = {"rush": rush_hash, "f0": int(f0), "f1": int(f1), "engine_fp": engine_fp, "params": params}
        digest = hashlib.blake2b(json.dumps(blob, sort_keys=True, default=str).encode(), digest_size=16).hexdigest()
        slug = re.sub(r"[^A-Za-z0-9_.-]", "-", engine) or "_"
        return f"{slug}/{digest}"

    def _rec_path(self, key: str) -> Path:
        if not _KEY.match(key):
            raise ValueError(f"not a range cache key: {key!r}")
        slug, digest = key.split("/")
        return self.root / slug / (digest + _REC)

    def _read(self, key: str) -> tuple[str, dict] | None:
        try:
            raw = self._rec_path(key).read_text()
            rec = json.loads(raw)
        except (OSError, ValueError):
            return None
        return (raw, rec) if isinstance(rec, dict) and isinstance(rec.get("file"), str) else None

    def record(self, key: str) -> dict | None:
        got = self._read(key)
        return got[1] if got else None

    def get(self, key: str) -> Path | None:
        """The stored data for ``key`` (and its last use is recorded), or None.

        The returned path may still be pruned by another process before it is used: callers treat a vanished file as
        a miss. The last-use rewrite is skipped when the record changed on disk meanwhile (a newer store or a prune
        wins over a touch, so a pruned entry is never resurrected as a record without data).
        """
        got = self._read(key)
        if got is None:
            return None
        raw, rec = got
        rec_path = self._rec_path(key)
        data = rec_path.parent / Path(rec["file"]).name
        if not data.exists():
            return None
        rec["used"] = _now_ns()
        try:
            with atomic_write(rec_path) as tmp:
                tmp.write_text(json.dumps(rec))
                if rec_path.read_text() != raw:
                    raise _Changed
        except (OSError, _Changed):
            pass  # changed meanwhile, pruned, or a read-only cache: the hit is still served
        return data

    def put(self, key: str, src: Path, meta: dict | None = None) -> Path:
        """Move ``src`` (a file or folder) into the cache under ``key``; the record is written last."""
        rec_path = self._rec_path(key)
        d = rec_path.parent
        d.mkdir(parents=True, exist_ok=True)
        src = Path(src)
        digest = key.split("/")[1]
        dst = d / (digest + "".join(src.suffixes[-1:]))
        tmp = d / f".{dst.name}.{os.getpid()}.tmp"
        _remove(tmp)
        shutil.move(str(src), tmp)
        _remove(dst)
        os.replace(tmp, dst)
        t = _now_ns()
        rec = {"key": key, "file": dst.name, "bytes": _size(dst), "created": t, "used": t, "meta": meta or {}}
        with atomic_write(rec_path) as w:
            w.write_text(json.dumps(rec))
        return dst

    def _scan(self, prune: bool) -> tuple[list[tuple[int, int, Path, Path]], int]:
        """Live entries ``(used, bytes, record, data)``; with ``prune``, stale leftovers are removed (bytes freed)."""
        entries: list[tuple[int, int, Path, Path]] = []
        freed = 0
        if not self.root.is_dir():
            return entries, freed
        old = time.time() - GRACE_S
        for d in sorted(p for p in self.root.iterdir() if p.is_dir()):
            try:
                names = {p.name: p for p in d.iterdir()}
            except OSError:
                continue
            owned: set[str] = set()
            for name, p in names.items():
                if not name.endswith(_REC):
                    continue
                try:
                    rec = json.loads(p.read_text())
                    data = d / Path(rec["file"]).name
                    used = int(rec.get("used", 0))
                except (OSError, ValueError, KeyError, TypeError):
                    if prune:
                        p.unlink(missing_ok=True)
                    continue
                if not data.exists():
                    if prune:
                        p.unlink(missing_ok=True)  # data pruned or lost: the record alone is useless
                    continue
                owned |= {name, data.name}
                entries.append((used, _size(data), p, data))
            for name, p in names.items():
                if not prune or name in owned or name.endswith(_REC):
                    continue
                try:
                    stale = p.lstat().st_mtime < old
                except OSError:
                    continue
                if stale:  # a partial store or data whose record never got written
                    freed += _size(p)
                    _remove(p)
        return entries, freed

    def info(self, prune: bool = False) -> dict[str, Any]:
        """Entries and bytes per engine folder. Read-only unless ``prune`` (then stale leftovers go, as in gc)."""
        entries, _ = self._scan(prune)
        engines: dict[str, dict[str, int]] = {}
        for _u, n, rec, _data in entries:
            e = engines.setdefault(rec.parent.name, {"entries": 0, "bytes": 0})
            e["entries"] += 1
            e["bytes"] += n
        return {
            "root": str(self.root),
            "entries": len(entries),
            "bytes": sum(n for _u, n, _r, _d in entries),
            "max_gb": self.max_gb,
            "engines": engines,
        }

    def gc(self, max_gb: float | None = None) -> int:
        """Remove stale leftovers, then least-recently-used entries until the total is at most the cap. Bytes freed."""
        cap = (self.max_gb if max_gb is None else float(max_gb)) * GB
        entries, freed = self._scan(prune=True)
        total = sum(n for _u, n, _r, _d in entries)
        for _used, n, rec, data in sorted(entries, key=lambda e: e[0]):
            if total <= cap:
                break
            rec.unlink(missing_ok=True)  # record first: a concurrent reader then sees a miss, not a missing file
            _remove(data)
            total -= n
            freed += n
        return freed


class _Changed(Exception):
    """The record changed on disk while a last-use touch was being written."""


# -- BoundEngine integration ------------------------------------------------------------------------------------------

_REQ_FIELDS = ("rush", "f0", "f1", "fps")


def _req_extras(req: Any) -> dict[str, Any]:
    """Request fields other than the range itself, as key material (existing files by content fingerprint)."""
    out: dict[str, Any] = {}
    for f in dataclasses.fields(req):
        if f.name in ("rush", "f0", "f1"):
            continue
        v = getattr(req, f.name)
        if isinstance(v, Path):
            out[f.name] = {"file": fhash([v])}
        else:
            out[f.name] = v
    return out


def _result_meta(res: Any, backend: str, engine: str) -> dict[str, Any]:
    field = getattr(type(res), "range_field", None)
    if not (dataclasses.is_dataclass(res) and isinstance(field, str) and callable(getattr(res, "trim", None))):
        raise TypeError("result is not a range result")
    fields = {f.name: getattr(res, f.name) for f in dataclasses.fields(res) if f.init and f.name != field}
    json.dumps(fields)  # TypeError when a field is not a JSON value
    cls = type(res)
    return {"module": cls.__module__, "qualname": cls.__qualname__, "fields": fields, "backend": backend, "engine": engine}


def _rebuild(meta: dict, path: Path) -> Any | None:
    """A cached result as its class, only from a module already imported (a cache file never triggers an import)."""
    obj: Any = sys.modules.get(str(meta.get("module")))
    for part in str(meta.get("qualname", "")).split("."):
        obj = getattr(obj, part, None) if part != "<locals>" else None
    field = getattr(obj, "range_field", None)
    if obj is None or not dataclasses.is_dataclass(obj) or not isinstance(field, str):
        return None
    try:
        return obj(**meta.get("fields", {}), **{field: path})
    except TypeError:
        return None


def _hand_out(src: Path, ctx: Ctx, folder: str, name: str) -> Path | None:
    """Link (or copy) a result into ``<run>/work/ranges/<folder>/<name>`` so pruning never removes a file a stage uses.

    None when ``src`` vanished first (another process pruned the entry between ``get`` and here): the caller treats
    that as a miss.
    """
    dst = ctx.work / "ranges" / folder / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    _remove(tmp)
    try:
        if src.is_dir():
            shutil.copytree(src, tmp, copy_function=_link_or_copy)
        else:
            _link_or_copy(src, tmp)
    except (OSError, shutil.Error):
        _remove(tmp)
        return None
    _remove(dst)
    os.replace(tmp, dst)
    return dst


def _link_or_copy(src: Any, dst: Any) -> Any:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return dst


def run_range(bound: BoundEngine, req: Any, ctx: Ctx) -> Any:
    """``BoundEngine.run`` for ``unit = "range"`` engines: pad, serve hits, run misses, trim exactly, store."""
    from .engines.ports import PORTS, EngineCtx, EngineError  # noqa: PLC0415

    m = bound.manifest
    if not dataclasses.is_dataclass(req) or not all(hasattr(req, f) for f in _REQ_FIELDS):
        raise EngineError(
            "failed",
            f"{m.id} is a range engine: its request must be a dataclass with rush, f0, f1 and fps",
            stage=ctx.stage,
        )
    f0, f1, fps, rush = int(req.f0), int(req.f1), float(req.fps), Path(req.rush)
    if f0 < 0 or f1 <= f0 or fps <= 0:
        raise EngineError("bad_input", f"{m.id}: bad range {f0}..{f1} at {fps} fps", stage=ctx.stage)
    if not rush.is_file():
        raise EngineError("bad_input", f"{m.id}: rush not found: {rush}", stage=ctx.stage)
    pad = math.ceil(m.overlap_s * fps - 1e-9) if m.overlap_s > 0 else 0
    p0, p1 = max(0, f0 - pad), f1 + pad
    lead, keep = f0 - p0, f1 - f0
    rh = rush_hash(rush, hashes_memo(ctx.outdir))
    extras = _req_extras(req)
    cap = ctx.p("cache.range_max_gb")
    cache = RangeCache(default_root(), DEFAULT_MAX_GB if cap is None else float(cap))
    rec = bound.record(ctx)
    counts = rec.setdefault("range_cache", {"hits": 0, "misses": 0})

    port_key = getattr(PORTS.get(m.family), "key", None)

    def key_for(backend: str) -> str:
        params = bound.params(ctx, backend)  # resolved for this backend
        material: dict[str, Any] = {"params": params, "req": extras, "pad": pad}
        if port_key is not None:  # what the port's prepare step adds to the request (a matte seed mask)
            ectx = EngineCtx(
                backend=backend,
                scratch=ctx.work,
                params=params,
                log=log,
                take=getattr(ctx, "take", None),
                threads=ctx.compute_threads(),
                utilization=getattr(ctx, "remote_utilization", None),
            )
            more = port_key(dataclasses.replace(req, f0=p0, f1=p1), ectx, m)
            if more:
                material["prepared"] = more
        return cache.key(rh, f0, f1, bound.fingerprint(backend, ctx=ctx, req=req), material, engine=m.id)

    def lookup(backend: str) -> Any | None:
        k = key_for(backend)
        path = cache.get(k)
        entry = cache.record(k) if path is not None else None
        if path is None or entry is None:
            return None
        meta = entry.get("meta") or {}
        res = _rebuild(meta, path)
        if res is None:
            return None
        mine = _hand_out(path, ctx, path.parent.name, path.name)
        if mine is None:
            log(f"{m.id}: cache entry {k} was pruned while being read; running the range again")
            return None
        counts["hits"] += 1
        bound.note_engine(ctx, str(meta.get("backend", backend)), req)
        return dataclasses.replace(res, **{type(res).range_field: mine})

    res, backend, scratch = bound.attempt(dataclasses.replace(req, f0=p0, f1=p1), ctx, lookup=lookup)
    if scratch is None:
        return res
    try:
        try:
            meta = _result_meta(res, backend, m.id)
        except TypeError as e:
            raise EngineError(
                "protocol",
                f"{m.id}: a range engine's result must be a dataclass with range_field, trim() and JSON fields ({e})",
                stage=ctx.stage,
            ) from e
        got = int(res.frames)
        if got < lead + keep:
            raise EngineError(
                "failed",
                f"{m.id} returned {got} frames for {p0}..{p1}; {lead + keep} needed (is {f1} past the end of the rush?)",
                stage=ctx.stage,
            )
        field = type(res).range_field
        src = Path(getattr(res, field))
        trimmed = res.trim(lead, keep, scratch / ("range" + "".join(src.suffixes[-1:])))
        if int(trimmed.frames) != keep:
            raise EngineError("failed", f"{m.id}: trim kept {trimmed.frames} frames, not {keep}", stage=ctx.stage)
        meta["fields"] = _result_meta(trimmed, backend, m.id)["fields"]
        k = key_for(backend)
        tsrc = Path(getattr(trimmed, field))
        slug, digest = k.split("/")
        mine = _hand_out(tsrc, ctx, slug, digest + "".join(tsrc.suffixes[-1:]))  # before the store: ours, cannot vanish
        if mine is None:
            raise EngineError("failed", f"{m.id}: trimmed result {tsrc} is missing", stage=ctx.stage)
        cache.put(k, tsrc, meta=meta)
        counts["misses"] += 1
        out = dataclasses.replace(trimmed, **{field: mine})
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    cache.gc()
    return out
