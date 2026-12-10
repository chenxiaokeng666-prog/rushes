"""Staged sign-off gates (review loop, design point 5): ``cut``, then ``look``, then ``package``.

Each sign-off records the stage keys (``state.json``) of the stages it approves. A later change re-keys the stages it
touches (keys cascade through the files a stage reads), so a sign-off goes stale exactly when one of its own stages'
keys changed; the others stay signed. With ``review.signoff = true`` the runner refuses to start the render (the
final, expensive pass) until all three are signed for the current keys; ``rushes run --no-signoff`` overrides it.

The record is ``<run>/signoff.json`` (``rushes.signoff/1``). Title/description drafts and thumbnails are made after the
master in the stage order (they read qa.json and meta.json), so the package sign-off records their keys as ``drafts``
when they exist and reports a change, but they never hold the render that produces them.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import __version__
from .artifacts import read_artifact, schema_id, write_artifact
from .contract import RushesError

if TYPE_CHECKING:
    from .pipeline import Ctx

ORDER: tuple[str, ...] = ("cut", "look", "package")
GROUPS: dict[str, tuple[str, ...]] = {
    # everything up to and including the EDL and its chapters (plan, cut); scan rewrites edl.json (redactions)
    "cut": ("ingest", "analyze", "transcribe", "retakes", "plan", "cut", "scan"),
    # look and sound: grade/picture plan, the mix (audio; its key holds the qa loudness thresholds it checks), matte,
    # skin, bokeh, camera overlay
    "look": ("picture", "audio", "matte", "skin", "bokeh", "camoverlay"),
    # what is packaged before the master: graphics, the chapter strip and captions
    "package": ("graphics", "chapterstrip", "captions"),
}
DRAFTS: dict[str, tuple[str, ...]] = {"package": ("package", "thumbnails")}  # after the master: recorded, not gating
GATED_STAGE = "render"
FILE = "signoff.json"
HISTORY_MAX = 200


def path(outdir: Path) -> Path:
    return Path(outdir) / FILE


def load(outdir: Path) -> dict:
    """The run's sign-off record, or an empty one."""
    p = path(outdir)
    if not p.exists():
        return {"signoffs": {}, "history": []}
    doc = read_artifact(p, "signoff")  # a user file: bad JSON, a wrong schema id or shape is a usage error
    if not isinstance(doc, dict) or doc.get("schema") != schema_id("signoff"):
        # read_artifact passes a file without "schema" through as it is (old cache files); a sign-off record must have it
        raise RushesError(
            "usage",
            f"{p.name}: not a rushes.signoff record (no schema, or not a JSON object)",
            fix=f"delete {p} to clear every sign-off, then sign again",
            file=p.name,
        )
    doc.setdefault("signoffs", {})
    doc.setdefault("history", [])
    return doc


def save(outdir: Path, doc: dict) -> None:
    write_artifact(path(outdir), "signoff", doc)


def fingerprints(stages: dict) -> dict[str, str | None]:
    """Fingerprint of every grouped and draft stage from a ``state.json`` ``stages`` map: the recorded key of a done
    stage, ``"skipped"`` for a skipped one, None for anything else (never run, failed, running)."""
    out: dict[str, str | None] = {}
    for g in ORDER:
        for n in (*GROUPS[g], *DRAFTS.get(g, ())):
            s = stages.get(n) or {}
            if s.get("status") == "done" and s.get("key"):
                out[n] = str(s["key"])
            elif s.get("status") == "skipped":
                out[n] = "skipped"
            else:
                out[n] = None
    return out


def _one(rec: dict | None, group: str, fps: dict) -> dict:
    stages = GROUPS[group]
    missing = [n for n in stages if fps.get(n) is None]
    row: dict[str, Any] = {"group": group, "stages": list(stages), "missing": missing}
    if not rec:
        return {**row, "state": "unsigned", "changed": [], "drafts_changed": [], "at": None, "note": "", "sample": ""}
    signed = rec.get("stages") or {}
    changed = [n for n in stages if signed.get(n) != fps.get(n)]
    drafts = rec.get("drafts") or {}
    drafts_changed = [n for n in DRAFTS.get(group, ()) if n in drafts and drafts[n] != fps.get(n)]
    return {
        **row,
        "state": "stale" if changed else "signed",
        "changed": changed,
        "drafts_changed": drafts_changed,
        "at": rec.get("at"),
        "note": rec.get("note", ""),
        "sample": rec.get("sample", ""),
    }


def group_status(doc: dict, fps: dict) -> list[dict]:
    """Per group, in order: ``state`` unsigned | signed | stale, the ``changed`` stages, ``missing`` (no fingerprint
    yet), ``drafts_changed`` and ``can_sign`` (members all have fingerprints and every earlier group is signed)."""
    rows, earlier_ok = [], True
    for g in ORDER:
        r = _one((doc.get("signoffs") or {}).get(g), g, fps)
        r["can_sign"] = earlier_ok and not r["missing"]
        earlier_ok = earlier_ok and r["state"] == "signed"
        rows.append(r)
    return rows


def sign(
    doc: dict,
    group: str,
    fps: dict,
    *,
    at: str,
    note: str = "",
    sample: str = "",
    review_pack: str | None = None,
    run_args: str = "<take>",
) -> dict:
    """Record ``group`` as signed for the current fingerprints (pure: returns the new record). Usage errors: an unknown
    group, an earlier group not signed for the current fingerprints, a member stage that has not run."""
    if group not in GROUPS:
        raise RushesError(
            "usage", f"unknown sign-off {group!r}; sign-offs: {', '.join(ORDER)}", fix="rushes signoff cut|look|package"
        )
    rows = {r["group"]: r for r in group_status(doc, fps)}
    for g in ORDER[: ORDER.index(group)]:
        if rows[g]["state"] != "signed":
            why = "not signed" if rows[g]["state"] == "unsigned" else f"stale ({', '.join(rows[g]['changed'])} changed)"
            raise RushesError(
                "usage",
                f"sign-offs go in order {' -> '.join(ORDER)}: {g} is {why}, so {group} cannot be signed yet",
                fix=f"review and sign {g} first: rushes signoff {g} {run_args}",
            )
    r = rows[group]
    if r["missing"]:
        last = GROUPS[group][-1]
        raise RushesError(
            "usage",
            f"{group} covers stages that have not finished: {', '.join(r['missing'])}",
            fix=f"rushes run {run_args} --to {last}, review it, then sign",
        )
    rec: dict[str, Any] = {
        "at": at,
        "stages": {n: fps[n] for n in GROUPS[group]},
        "drafts": {n: fps[n] for n in DRAFTS.get(group, ()) if fps.get(n) is not None},
        "note": note,
        "sample": sample,
        "rushes": __version__,
    }
    if review_pack:
        rec["review_pack"] = review_pack
    out = {**doc, "signoffs": {**(doc.get("signoffs") or {}), group: rec}}
    out["history"] = [*(doc.get("history") or []), {"at": at, "group": group, "action": "sign"}][-HISTORY_MAX:]
    return out


def review_pack_hash(outdir: Path) -> str | None:
    """``sha256:<hex>`` of R2's review pack (``work/draft/review.json``) when the run has one, else None."""
    p = Path(outdir) / "work" / "draft" / "review.json"
    return "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def where(ctx: Ctx) -> str:
    """``<take> --profile <name> [--out <run>]``: the arguments that name this run in a fix line."""
    w = f"{ctx.take} --profile {ctx.profile.name}"
    default = Path(ctx.take) / "_rushes" / ctx.profile.name
    return w if Path(ctx.outdir).resolve() == default.resolve() else f"{w} --out {ctx.outdir}"


def enforced(ctx: Ctx) -> bool:
    return bool(ctx.p("review.signoff", False))


def holding(ctx: Ctx) -> list[dict]:
    """The sign-offs that are not signed for the current stage keys (enforcement and ``--no-signoff`` aside)."""
    from .pipeline import load_state  # noqa: PLC0415

    rows = group_status(load(ctx.outdir), fingerprints(load_state(ctx)["stages"]))
    return [r for r in rows if r["state"] != "signed"]


def describe(bad: list[dict]) -> str:
    """``look (not signed); package (stale: captions changed)``."""
    return "; ".join(
        r["group"] + (" (not signed)" if r["state"] == "unsigned" else f" (stale: {', '.join(r['changed'])} changed)")
        for r in bad
    )


def gate(ctx: Ctx, *, override: bool = True) -> RushesError | None:
    """Why the render may not start, or None: enforcement off (``review.signoff``), overridden (``--no-signoff``, unless
    ``override=False``), or all three signed for the current stage keys."""
    if not enforced(ctx) or (override and getattr(ctx, "no_signoff", False)):
        return None
    bad = holding(ctx)
    if not bad:
        return None
    first = bad[0]["group"]
    at = where(ctx)
    return RushesError(
        "gate_failed",
        f"review.signoff is on and the final render needs cut, look and package signed for the current stage keys: "
        f"{describe(bad)}",
        stage=GATED_STAGE,
        fix=f"review, then `rushes signoff {first} {at}` (see `rushes signoff status {at}`), or pass --no-signoff",
    )
