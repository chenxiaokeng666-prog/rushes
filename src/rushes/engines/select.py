"""Engine selection: the profile picks the engine, the licence gate filters, hardware picks the backend (ADR 0011).

``<family>.engine`` names an engine id, or ``auto`` for the first registered engine (registration order is the fixed,
documented order) that passes the licence gate and has a backend whose probe passes. ``hardware.accel`` set to a
model-runtime backend (``ENGINE_BACKENDS``: cpu, cuda, rocm, ...) restricts engines to that one plus CPU; encoder-only
values (vaapi, qsv, ...) do not. Subprocess (plugin) engines run only when listed in ``plugins.allow``. The selected
engine's own params schema checks ``<family>.params`` (``profile_invalid`` on a bad or unknown key).
"""

from __future__ import annotations

import difflib
from typing import TYPE_CHECKING

import jsonschema

from ..contract import RushesError
from ..util import log
from .ports import ENGINE_BACKENDS, PORTS, BoundEngine, Engine, EngineError, Port

if TYPE_CHECKING:
    from ..pipeline import Ctx


def allowed(engine: Engine, allow: set[str]) -> bool:
    """In-process engines are permissive by construction; plugins need an explicit opt-in (ADR 0003)."""
    return engine.manifest.isolation == "inproc" or engine.manifest.id in allow


def probed_backends(engine: Engine, accel: str = "auto") -> tuple[str, ...]:
    prefs = list(engine.manifest.backends)
    if accel in ENGINE_BACKENDS:
        kept = [b for b in prefs if b in (accel, "cpu")]
        if kept != prefs:
            log(f"{engine.manifest.id}: hardware.accel = {accel} restricts backends to {', '.join(kept) or 'none'}")
        prefs = kept
    ok = [b for b in prefs if engine.probe(b)]
    return tuple([b for b in ok if b != "cpu"] + [b for b in ok if b == "cpu"])


def select(family: str, ctx: Ctx) -> BoundEngine:
    allow = set(ctx.p("plugins.allow") or [])
    if allow:
        from .subprocess_adapter import discover  # noqa: PLC0415

        discover(allow)
    port = PORTS.get(family)
    if port is None or not port.engines():
        raise EngineError(
            "unavailable",
            f"no engines registered for {family}",
            fix="install the extra or plugin that provides one, or skip the stage",
            stage=ctx.stage,
        )
    engines = port.engines()
    choice = ctx.p(f"{family}.engine", "auto") or "auto"
    if choice == "auto":
        cands = list(engines.values())
    elif choice in engines:
        cands = [engines[choice]]
    else:
        raise RushesError(
            "profile_invalid",
            f"{family}.engine = {choice!r} is not a known engine",
            fix=f"use auto or one of: {', '.join(engines)}",
            stage=ctx.stage,
        )
    accel = ctx.p("hardware.accel", "auto") or "auto"
    blocked, unavailable = [], []
    for eng in cands:
        if not allowed(eng, allow):
            blocked.append(eng.manifest)
            continue
        backends = probed_backends(eng, accel)
        if backends:
            bound = BoundEngine(eng, backends)
            check_params(port, bound, ctx)
            return bound
        unavailable.append(eng.manifest.id)
    if blocked and not unavailable:
        ids = ", ".join(f"{m.id} ({m.licence})" for m in blocked)
        raise RushesError(
            "licence_blocked",
            f"{family}: plugin engine(s) not opted in: {ids}",
            fix=f'add the engine id to plugins.allow in the profile, e.g. plugins.allow = ["{blocked[0].id}"], after reading its licence',
            stage=ctx.stage,
        )
    raise EngineError(
        "unavailable",
        f"{family}: no backend passed its probe for {', '.join(unavailable)} (hardware.accel = {accel})"
        + (f"; not opted in: {', '.join(m.id for m in blocked)}" if blocked else ""),
        fix="set hardware.accel = auto or cpu, or install the engine's runtime",
        stage=ctx.stage,
    )


def check_params(port: Port, bound: BoundEngine, ctx: Ctx) -> None:
    """Unknown ``<family>.params`` keys (declared by no engine) and values the engine's schema rejects are profile errors."""
    fam = port.family
    section = ctx.profile.section(f"{fam}.params")
    known = set(port.params_schema()["properties"])
    for k in section:
        if k not in known:
            hint = difflib.get_close_matches(k, sorted(known), n=1)
            raise RushesError(
                "profile_invalid",
                f"{fam}.params.{k}: no {fam} engine declares this parameter",
                fix=(f"did you mean {fam}.params.{hint[0]}?" if hint else f"known: {', '.join(sorted(known)) or 'none'}"),
                stage=ctx.stage,
            )
    m = bound.manifest
    errs = sorted(jsonschema.Draft202012Validator(m.params_schema).iter_errors(bound.params(ctx)), key=str)
    if errs:
        e = errs[0]
        where = ".".join(str(x) for x in e.absolute_path)
        raise RushesError(
            "profile_invalid",
            f"{fam}.params{'.' + where if where else ''}: {e.message} (engine {m.id})",
            fix=f"fix the value in the profile; {m.id} accepts: {', '.join(sorted((m.params_schema.get('properties') or {}))) or 'no params'}",
            stage=ctx.stage,
        )


class Engines:
    """``ctx.engines``: what stages call."""

    def __init__(self, ctx: Ctx):
        self._ctx = ctx

    def select(self, family: str) -> BoundEngine:
        return select(family, self._ctx)
