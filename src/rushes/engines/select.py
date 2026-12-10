"""Engine selection: the profile picks the engine, the licence gate filters, hardware picks the backend (ADR 0011).

``<family>.engine`` names an engine id (or its short name without the family, ``birefnet`` for ``matte/birefnet``),
or ``auto`` for the first registered engine (registration order is the fixed,
documented order) that passes the licence gate and has a backend whose probe passes. ``hardware.accel`` set to a
model-runtime backend (``ENGINE_BACKENDS``: cpu, cuda, rocm, ...) restricts engines to that one plus CPU; encoder-only
values (vaapi, qsv, ...) do not. Subprocess (plugin) engines run only when listed in ``plugins.allow``. The selected
engine's own params schema checks ``<family>.params`` (``profile_invalid`` on a bad or unknown key).
"""

from __future__ import annotations

import difflib
import importlib
import shutil
from collections.abc import Callable
from typing import TYPE_CHECKING

import jsonschema

from ..contract import RushesError
from ..hardware import available_backends, model_backend
from ..util import log
from .ports import ENGINE_BACKENDS, PORTS, BoundEngine, Engine, EngineError, Port

if TYPE_CHECKING:
    from ..pipeline import Ctx


def allowed(engine: Engine, allow: set[str]) -> bool:
    """In-process engines are permissive by construction; plugins need an explicit opt-in (ADR 0003)."""
    return engine.manifest.isolation == "inproc" or engine.manifest.id in allow


def probed_backends(engine: Engine, accel: str = "auto") -> tuple[str, ...]:
    prefs = list(engine.manifest.backends)
    accel = model_backend(accel)
    if accel in ENGINE_BACKENDS:
        kept = [b for b in prefs if b in (accel, "cpu")]
        if kept != prefs:
            log(f"{engine.manifest.id}: hardware.accel = {accel} restricts backends to {', '.join(kept) or 'none'}")
        prefs = kept
    ok = [b for b in prefs if engine.probe(b)]
    return tuple([b for b in ok if b != "cpu"] + [b for b in ok if b == "cpu"])


def _refuse_installed_plugin(family: str, choice: str, allow: set[str], engines: dict, stage: str | None) -> None:
    """``<family>.engine`` names an installed plugin (``rushes-engine-<name>`` on PATH) the profile did not opt in to:
    ``licence_blocked``. The plugin is never started, so its manifest is not read."""
    if choice == "auto" or choice in engines or f"{family}/{choice}" in engines:
        return
    eid = choice if "/" in choice else f"{family}/{choice}"
    exe = f"rushes-engine-{eid.split('/')[-1]}"
    if eid not in allow and shutil.which(exe):
        raise RushesError(
            "licence_blocked",
            f"{family}.engine = {choice!r} is an installed plugin engine that is not opted in",
            fix=f'read its licence ({exe} --licence), then add plugins.allow = ["{eid}"] to the profile',
            stage=stage,
        )


def _resolve(  # noqa: ANN202
    port: Port,
    choice: str,
    allow: set[str],
    accel: str,
    stage: str | None,
    caps: dict | None = None,
    offered: Callable[[Engine], bool] | None = None,
):
    """The one resolver: (engine, probed backends) for a family, or a RushesError saying why not. ``offered(engine)``
    (a configured remote worker advertises it, `remote.offers`) makes an engine with no local backend a candidate too;
    its local backends are then ``()``."""
    family = port.family
    engines = port.engines()
    _refuse_installed_plugin(family, choice, allow, engines, stage)
    if not engines:
        raise EngineError(
            "unavailable",
            f"no engines registered for {family}",
            fix="install the extra or plugin that provides one, or skip the stage",
            stage=stage,
        )
    if choice == "auto":
        cands = list(engines.values())
    elif choice in engines:
        cands = [engines[choice]]
    elif "/" not in choice and f"{family}/{choice}" in engines:  # short name: matte.engine = "birefnet"
        cands = [engines[f"{family}/{choice}"]]
    else:
        raise RushesError(
            "profile_invalid",
            f"{family}.engine = {choice!r} is not a known engine",
            fix=f"use auto or one of: {', '.join(engines)}",
            stage=stage,
        )
    blocked, unavailable = [], []
    for eng in cands:
        if not allowed(eng, allow):
            blocked.append(eng.manifest)
            continue
        backends = probed_backends(eng, accel)
        if caps is not None:  # doctor: also honour what detection found on this machine
            have = set(available_backends(caps))
            backends = tuple(b for b in backends if b in have or b not in ENGINE_BACKENDS)
        if backends or (offered is not None and offered(eng)):
            return eng, backends
        unavailable.append(eng.manifest.id)
    if blocked and not unavailable:
        ids = ", ".join(f"{m.id} ({m.licence})" for m in blocked)
        raise RushesError(
            "licence_blocked",
            f"{family}: plugin engine(s) not opted in: {ids}",
            fix=f'add the engine id to plugins.allow in the profile, e.g. plugins.allow = ["{blocked[0].id}"], after reading its licence',
            stage=stage,
        )
    raise EngineError(
        "unavailable",
        f"{family}: no backend passed its probe for {', '.join(unavailable)} (hardware.accel = {accel})"
        + (f"; not opted in: {', '.join(m.id for m in blocked)}" if blocked else ""),
        fix="set hardware.accel = auto or cpu, or install the engine's runtime",
        stage=stage,
    )


def plan_family(port: Port, profile, caps: dict | None = None, offered: Callable[[Engine], bool] | None = None):  # noqa: ANN001, ANN201
    """(engine id, probed backends, manifest) a run would use for this port: what `rushes doctor` reports.

    Same licence gate, ``plugins.allow``, ``<family>.engine`` and ``hardware.accel`` rules as `select`; with ``caps``
    (from `hardware.detect`) backends the machine does not offer are dropped too. ``offered``: as in `_resolve` (an
    engine a healthy remote worker advertises counts even with no local backend).
    """
    allow = set(profile.get("plugins.allow") or [])
    choice = profile.get(f"{port.family}.engine", "auto") or "auto"
    accel = profile.get("hardware.accel", "auto") or "auto"
    eng, backends = _resolve(port, choice, allow, accel, None, caps, offered)
    return eng.manifest.id, backends, eng.manifest


def select(family: str, ctx: Ctx, *, remote: str | None = None, probe: bool = False) -> BoundEngine:
    """The engine for ``family`` with its probed backends. ``remote`` overrides ``hardware.remote`` (``"off"``: never
    ask a remote worker, for a use the profile did not switch on, such as the thumbnails cut-out with matte off).
    ``probe`` is for cache keys: a busy remote worker is neither waited for nor failed on, and stays in front."""
    allow = set(ctx.p("plugins.allow") or [])
    if allow:
        from .subprocess_adapter import discover  # noqa: PLC0415

        discover(allow)
    port = PORTS.get(family)
    if port is None:
        near = difflib.get_close_matches(family, list(PORTS), n=1)
        raise EngineError(
            "unavailable",
            f"no engines registered for {family}",
            fix=(f"did you mean '{near[0]}'? (a profile section named {family!r} holds only engine and params keys)")
            if near
            else "install the extra or plugin that provides one, or skip the stage",
            stage=ctx.stage,
        )
    choice = ctx.p(f"{family}.engine", "auto") or "auto"
    accel = ctx.p("hardware.accel", "auto") or "auto"
    # Transport code is loaded only when selection runs.  Keeping the import out of the static stage-code graph means
    # an HTTP/lease change does not invalidate cached stage pixels.
    remote_api = importlib.import_module("rushes.engines.remote")

    remote = remote or ctx.p("hardware.remote", "auto") or "auto"
    families = ctx.p("hardware.remote_families") or None
    eng, backends = _resolve(
        port,
        choice,
        allow,
        accel,
        ctx.stage,
        offered=lambda e: remote_api.offers(e, accel, remote=remote, families=families),
    )
    worker_only = not backends
    notices: list[dict] = []
    eng, backends = remote_api.wrap(
        eng,
        backends,
        accel,
        remote=remote,
        families=families,
        policy=remote_api.policy_from(ctx.p),  # busy policy changes where/when work runs, not its result
        notify=lambda s: ctx.events.progress(message=s),
        notices=notices,
        probe=probe,
    )
    if not backends:  # chosen for the worker only, and the worker is not usable now: the local choice after all
        eng, backends = _resolve(port, choice, allow, accel, ctx.stage)
        for n in notices:  # the busy notice could not name where the work goes: another engine, on this machine
            if n.get("to") == "a local engine":
                n["to"] = f"{eng.manifest.id} on {backends[0]}"
    bound = BoundEngine(eng, backends)
    bound.notices = notices
    check_params(port, bound, ctx)
    if worker_only and backends and not probe:  # the worker may still refuse at run time: keep the local choice
        try:
            leng, lbackends = _resolve(port, choice, allow, accel, ctx.stage)
            local = BoundEngine(leng, lbackends)
            check_params(port, local, ctx)
            bound.local = local
        except RushesError:
            pass  # nothing runs here: a refusal fails the stage, as before
    return bound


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
    errs = sorted(jsonschema.Draft202012Validator(m.params_schema).iter_errors(bound.params(ctx, record=False)), key=str)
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

    def select(self, family: str, *, remote: str | None = None, probe: bool = False) -> BoundEngine:
        return select(family, self._ctx, remote=remote, probe=probe)
