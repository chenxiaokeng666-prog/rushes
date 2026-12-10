"""Structured feedback on a draft (review-loop.md point 3): ``<take>/feedback.json`` (``rushes.feedback/1``).

A reviewer (a person, or the agent driving Rushes) answers the review pack (``rushes review-pack``) decision by
decision: ``approve``, ``reject`` or ``change``, each by its decision ``id``, optionally pinned to the ``rev`` they saw
(and the ``key``). ``rushes feedback apply`` maps those entries to the take's ``edits.json`` (and its per-take
``profile`` values) deterministically:

==================  ===================================================  ===============================================
decision            reject                                               change
==================  ===================================================  ===============================================
``cut:``            its sentences into ``cut`` (out of ``keep``)         (not supported)
``removed:``        its sentence into ``keep`` (out of ``cut``)          (not supported)
``chapter:``        the chapter list without it (none left: chapters     its title in the chapter list (``title``)
                    off, ``plan.chapters = false``)
``caption:``        ``captions`` ``{t, hide}``                           ``captions`` ``{t, text}`` (``text``)
``graphic:<kind>:`` ``graphics`` ``{kind, <anchor>, hide}``              ``params`` merged, ``hold``, ``place``
``overlay:<kind>:`` ``profile["<owner>.enabled"] = false`` (every        ``profile["<owner>.<key>"]`` (``params``)
                    overlay of that owner)
``move:``           ``moves`` ``{kind, t, hide}`` (the moves stage       (not supported)
                    leaves that move out)
``sfx:``            ``profile["sound.sfx_mute"]`` gets the id            (not supported)
``music:``          ``profile["sound.music"] = "none"`` (every section)  (not supported: swap with ``sound.music``)
``ambience:``       ``profile["sound.ambience"] = "none"``               (not supported: ``sound.ambience``)
``broll:``          ``broll`` ``{insert, t, hide}`` (the broll stage     (not supported)
                    leaves that span out)
``layout:``         ``layout`` ``{t, hide}`` (the beat stays on the      ``move`` ``{out0, out1}`` (output s): the
                    screen)                                              veto plus a pin ``{t0, t1, layout: face}``
                                                                         in take time (the beat moves there)
==================  ===================================================  ===============================================

Notes at output times and free text are never applied: they are listed for the agent driving Rushes (``for_agent``),
each note with the decisions on screen at its time. ``propose`` (only on request, ``--propose``) asks the LLM port
for decision entries from them; every proposal is validated like a feedback entry and returned, never applied
(ADR 0002). Every operation is a set operation, so applying the same feedback twice changes nothing. ``apply`` is
pure; the CLI writes ``edits.json`` and the applied-log ``<run>/feedback_log.json`` (``rushes.feedback_log/1``).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from .artifacts import read_artifact
from .contract import RushesError
from .review_pack import KINDS, canon, digest, ms

FILE = "feedback.json"
LOG_FILE = "feedback_log.json"
SECTION = {"cut": "cuts", "removed": "removed", "chapter": "chapters", "caption": "captions", "graphic": "graphics"}
SECTION["overlay"] = "overlays"
SECTION["move"] = "moves"
SECTION |= {"music": "sound", "ambience": "sound", "sfx": "sound"}
SECTION["broll"] = "broll"
SECTION["layout"] = "layout"
CHANGE_FIELDS = {
    "cuts": (),
    "removed": (),
    "chapters": ("title",),
    "captions": ("text",),
    "graphics": ("params", "hold", "place"),
    "overlays": ("params",),
    "moves": (),
    "sound": (),
    "broll": (),
    "layout": ("move",),
}
ALL_CHANGE_FIELDS = ("text", "title", "params", "hold", "place", "move")
CONFLICT = "changed since you reviewed it"


def path(take: Path) -> Path:
    return Path(take) / FILE


def load(take: Path) -> dict:
    """``<take>/feedback.json``; a missing file is a usage error with the fix."""
    p = path(take)
    if not p.exists():
        raise RushesError(
            "usage",
            f"no feedback to apply: {p} not found",
            fix='write it from the review pack ids: {"schema": "rushes.feedback/1", "decisions": [{"id": "...", '
            '"action": "reject"}]} (docs/how-to/feedback.md)',
            file=str(p),
        )
    return read_artifact(p, "feedback")


def entry_fp(entry: dict) -> str:
    """The applied-log key of one feedback entry: a hash of its canonical JSON (the same entry, the same key)."""
    return digest(entry)[:16]


def _section(e_id: str) -> str | None:
    return SECTION.get(e_id.split(":", 1)[0])


def _usage(msg: str, fix: str, where: str = FILE) -> RushesError:
    return RushesError("usage", msg, fix=fix, file=where)


def check_entry(entry: dict, index: dict[str, tuple[str, dict]]) -> list[str]:
    """What is wrong with one decision entry against the pack (empty when it can be applied): an unknown id, a pinned
    key that no longer matches, a change field the decision does not take. Also used to validate LLM proposals."""
    i = str(entry.get("id", ""))
    if i not in index:
        return [f"unknown decision id {i!r}"]
    sec, e = index[i]
    errs = []
    if "key" in entry and entry["key"] != e["key"]:
        errs.append(f"decision {i}: key {canon(entry['key'])} no longer matches the pack's {canon(e['key'])}")
    act = entry.get("action")
    given = [f for f in ALL_CHANGE_FIELDS if f in entry]
    if act == "change":
        allowed = CHANGE_FIELDS[sec]
        if not allowed:
            errs.append(f"decision {i}: a {sec} decision takes approve or reject, not change")
        bad = [f for f in given if f not in allowed]
        if bad:
            errs.append(f"decision {i}: {', '.join(bad)} cannot change a {sec} decision (it takes {', '.join(allowed)})")
        elif allowed and not given:
            errs.append(f"decision {i}: change names nothing to change (give {', '.join(allowed)})")
    elif given:
        errs.append(f"decision {i}: {', '.join(given)} only go with action 'change'")
    if sec == "overlays" and act == "change":
        from .setkeys import is_safe_set_key  # noqa: PLC0415

        owner = e.get("owner", "")
        bad = [k for k in entry.get("params") or {} if not is_safe_set_key(f"{owner}.{k}")]
        if bad:
            errs.append(
                f"decision {i}: {', '.join(f'{owner}.{k}' for k in bad)}: not a profile key a take may set "
                "(rushes.setkeys.SAFE_SET_KEYS)"
            )
    return errs


def _index(pack: dict) -> dict[str, tuple[str, dict]]:
    return {e["id"]: (sec, e) for sec in KINDS for e in pack.get(sec) or []}


def _set(ed: dict, field: str, add: set[int] | tuple = (), drop: set[int] | tuple = ()) -> None:
    """Sentence-id list ``field`` with ``add`` in and ``drop`` out (a set assignment: applying it twice is a no-op)."""
    cur = {int(x) for x in ed.get(field) or []}
    new = (cur | set(add)) - set(drop)
    if new != cur or field in ed:
        ed[field] = sorted(new)


def _upsert(items: list[dict], match: dict, update: dict, drop: tuple[str, ...] = ()) -> list[dict]:
    """``items`` with the one item whose ``match`` fields equal ``match`` updated (or appended), sorted canonically."""
    out, hit = [], False
    for it in items:
        if {k: it.get(k) for k in match} == match and not hit:
            it = {k: v for k, v in {**it, **update}.items() if k not in drop}
            hit = True
        out.append(it)
    if not hit:
        out.append({k: v for k, v in {**match, **update}.items() if k not in drop})
    return sorted(out, key=canon)


def _graphic_anchor(a: dict | None) -> dict | None:
    if not a:
        return None
    if a.get("end"):
        return {"end": True}
    if "sid" in a:
        return {"sid": int(a["sid"]), **({"k": int(a["k"])} if "k" in a else {})}
    if "t" in a:
        return {"t": round(float(a["t"]), 6)}
    return None


def _map(sec: str, e: dict, entry: dict, ed: dict, pack: dict, graphics_anchors: dict) -> tuple[list[dict], str | None]:
    """Apply one reject/change to ``ed`` in place. Returns the changes (``path``, ``op``, ``value``) or, when the
    decision has nothing in take time to hold an edit, ``([], reason)``."""
    act = entry["action"]
    if sec == "cuts":
        sids = {int(s) for s in e.get("sids") or []}
        if not sids:
            return [], "the piece holds no sentence (silence or auto-editor engine): cut it by sentence ids"
        _set(ed, "cut", add=sids)
        _set(ed, "keep", drop=sids)
        return [
            {"path": "cut", "op": "add", "value": sorted(sids)},
            {"path": "keep", "op": "remove", "value": sorted(sids)},
        ], None
    if sec == "removed":
        sid = int(e["sid"])
        _set(ed, "keep", add={sid})
        _set(ed, "cut", drop={sid})
        return [{"path": "keep", "op": "add", "value": [sid]}, {"path": "cut", "op": "remove", "value": [sid]}], None
    if sec == "chapters":
        psid = e.get("plan_sid")
        if psid is None:
            return [], "the chapter has no planned sentence to anchor an edit"
        if not ed.get("chapters") and any(c.get("plan_sid") is None for c in pack.get("chapters") or []):
            return [], (
                "another chapter in the pack has no planned sentence, so the chapter list cannot be written to "
                "edits.json without losing it; write edits.json chapters by hand"
            )
        base = ed.get("chapters") or [{"id": int(c["plan_sid"]), "title": c["title"]} for c in pack.get("chapters") or []]
        chs = [dict(c) for c in base]
        if act == "reject":
            chs = [c for c in chs if int(c["id"]) != int(psid)]
            ed["chapters"] = chs
            ch = [{"path": "chapters", "op": "remove", "value": {"id": int(psid)}}]
            if not chs:
                ed.setdefault("profile", {})["plan.chapters"] = False
                ch.append({"path": "profile.plan.chapters", "op": "set", "value": False})
            return ch, None
        title = str(entry["title"])
        if any(int(c["id"]) == int(psid) for c in chs):
            chs = [{**c, "title": title} if int(c["id"]) == int(psid) else c for c in chs]
        else:
            chs = sorted([*chs, {"id": int(psid), "title": title}], key=lambda c: int(c["id"]))
        ed["chapters"] = chs
        return [{"path": "chapters", "op": "set", "value": {"id": int(psid), "title": title}}], None
    if sec == "captions":
        if e.get("src") is None:
            return [], "the caption has no take-time anchor (it sits outside every kept piece)"
        t = round(float(e["src"]), 3)
        items = [c for c in ed.get("captions") or [] if ms(float(c["t"])) != ms(t)]
        new = {"t": t, "hide": True} if act == "reject" else {"t": t, "text": str(entry["text"])}
        ed["captions"] = sorted([*items, new], key=lambda c: (float(c["t"]), canon(c)))
        return [{"path": "captions", "op": "set", "value": new}], None
    if sec == "graphics":
        anchor = _graphic_anchor(graphics_anchors.get(str(e.get("ref", ""))))
        if anchor is None:
            return [], "the graphic has no anchor in take time (graphics.json from an older run): re-run graphics first"
        match = {"kind": e["kind"], **anchor}
        if act == "reject":
            upd: dict[str, Any] = {"hide": True}
            ed["graphics"] = _upsert(ed.get("graphics") or [], match, upd)
        else:
            upd = {}
            old = next((g for g in ed.get("graphics") or [] if {k: g.get(k) for k in match} == match), {})
            if "params" in entry:
                upd["params"] = {**(old.get("params") or {}), **entry["params"]}
            for f in ("hold", "place"):
                if f in entry:
                    upd[f] = entry[f]
            ed["graphics"] = _upsert(ed.get("graphics") or [], match, upd, drop=("hide",))
        return [{"path": "graphics", "op": "set", "value": {**match, **upd}}], None
    if sec == "moves":  # a veto in take time: the moves stage leaves out the move of that kind starting there
        if e.get("src") is None:
            return [], "the move has no take-time anchor"
        new = {"kind": str(e["kind"]), "t": round(float(e["src"]), 3), "hide": True}
        items = [m for m in ed.get("moves") or [] if not (m.get("kind") == new["kind"] and ms(float(m["t"])) == ms(new["t"]))]
        ed["moves"] = sorted([*items, new], key=lambda m: (float(m["t"]), canon(m)))
        return [{"path": "moves", "op": "set", "value": new}], None
    if sec == "sound":  # profile values the audio / sfx stages read: a veto re-runs only audio or sfx and the render
        prof = ed.setdefault("profile", {})
        if e["kind"] == "sfx":
            k, v, scope = "sound.sfx_mute", sorted({*(prof.get("sound.sfx_mute") or []), e["id"]}), "this sound"
        elif e["kind"] == "music":
            k, v, scope = "sound.music", "none", "the music under every section"
        else:
            k, v, scope = "sound.ambience", "none", "the ambience bed"
        prof[k] = v
        ed["profile"] = dict(sorted(prof.items()))
        return [{"path": f"profile.{k}", "op": "set", "value": v, "scope": scope}], None
    if sec == "broll":  # a veto in take time: the broll stage leaves out that insert's span anchored there
        if act != "reject":
            return [], "a B-roll span takes only approve or reject"
        new = {"insert": str(e["insert"]), "t": round(float(e["src"]), 3), "hide": True}
        items = [b for b in ed.get("broll") or [] if not (b.get("insert") == new["insert"] and ms(float(b["t"])) == ms(new["t"]))]
        ed["broll"] = sorted([*items, new], key=lambda b: (float(b["t"]), canon(b)))
        return [{"path": "broll", "op": "set", "value": new}], None
    if sec == "layout":  # a veto in take time (the beat stays on the screen); a move = the veto plus a pin there
        veto = {"t": round(float(e["src"]), 3), "hide": True}
        items = [x for x in ed.get("layout") or [] if not ("t" in x and ms(float(x["t"])) == ms(veto["t"]))]
        changes = [{"path": "layout", "op": "set", "value": veto}]
        if act == "change":
            pl = entry.get("move") or {}
            try:
                o0, o1 = float(pl["out0"]), float(pl["out1"])
            except (KeyError, TypeError, ValueError):
                return [], "move takes {out0, out1}: where the beat should be, in output seconds"
            t0, t1 = _to_take(pack, o0), _to_take(pack, max(o0, o1 - 1e-3))
            if t0 is None or t1 is None or t1 < t0:
                return [], f"move {o0:g}-{o1:g} s is not inside the kept edit"
            pin = {"t0": round(t0, 3), "t1": round(t1 + 1e-3, 3), "layout": "face"}
            items = [x for x in items if not ("t0" in x and ms(float(x["t0"])) == ms(pin["t0"]))] + [pin]
            changes.append({"path": "layout", "op": "set", "value": pin})
        ed["layout"] = sorted([*items, veto], key=lambda x: (float(x.get("t", x.get("t0", 0.0))), canon(x)))
        return changes, None
    # overlays: profile values of the owner stage (they apply to every overlay of that owner)
    owner = str(e.get("owner") or "")
    prof = ed.setdefault("profile", {})
    vals = {f"{owner}.enabled": False} if act == "reject" else {f"{owner}.{k}": v for k, v in entry["params"].items()}
    prof.update(vals)
    ed["profile"] = dict(sorted(prof.items()))
    return [{"path": f"profile.{k}", "op": "set", "value": v, "scope": f"every {owner} overlay"} for k, v in vals.items()], None


def _to_take(pack: dict, t: float) -> float | None:
    """Output time ``t`` -> take time, through the pack's kept pieces (``cuts``), or None between them."""
    for c in pack.get("cuts") or []:
        if float(c["out0"]) - 1e-6 <= t < float(c["out1"]) + 1e-6:
            return float(c["src0"]) + (t - float(c["out0"]))
    return None


def _near(pack: dict, t: float) -> list[str]:
    """Ids of the decisions on screen at output time ``t`` (for a note)."""
    out = []
    for sec in ("cuts", "captions", "graphics", "overlays", "moves", "broll", "layout"):
        for e in pack.get(sec) or []:
            a, b = (e.get("t0"), e.get("t1")) if sec == "captions" else (e.get("out0"), e.get("out1"))
            if a is not None and b is not None and a <= t < b:
                out.append(e["id"])
    chs = [c for c in pack.get("chapters") or [] if c["t"] <= t]
    if chs:
        out.append(chs[-1]["id"])
    return out


def apply(
    pack: dict,
    feedback: dict,
    edits: dict | None,
    *,
    graphics_anchors: dict[str, dict] | None = None,
    log: dict | None = None,
    force: bool = False,
    where: str = FILE,
) -> dict:
    """Map ``feedback`` (``rushes.feedback/1``) onto ``edits`` (pure). ``graphics_anchors``: the graphics stage's
    anchor per cue ``ref`` (``graphics.json``); ``log``: the applied-log, whose entries are skipped as ``already``.

    Usage errors (nothing is applied): an unknown id, a pinned ``key`` that differs from the pack's (the error names
    the decision), the same id twice, a change field the decision does not take. A pinned ``rev`` that differs from
    the pack's is a conflict, reported and not applied unless ``force``. ``where`` names the feedback file in errors."""
    index = _index(pack)
    done = {r["entry"]: r for r in (log or {}).get("applied") or []}
    decisions = list(feedback.get("decisions") or [])
    seen: dict[str, int] = {}
    for n, entry in enumerate(decisions):
        i = str(entry["id"])
        if i in seen:
            raise _usage(
                f"{where}: decision {i} appears twice (decisions {seen[i]} and {n})",
                fix="keep one entry per decision id",
                where=where,
            )
        seen[i] = n
        if entry_fp(entry) in done:
            continue
        errs = check_entry(entry, index)
        if errs:
            unknown = i not in index
            raise _usage(
                f"{where}: decisions/{n}: " + "; ".join(errs),
                where=where,
                fix=(
                    "use the ids of the current pack: rushes review-pack <take> (an id from an older pack whose decision "
                    "changed no longer exists)"
                    if unknown
                    else "re-read the decision in the current pack (rushes review-pack <take>) and update the entry"
                ),
            )
    ed = copy.deepcopy(edits or {})
    ga = graphics_anchors or {}
    applied, approved, already, conflicts, unmapped, warnings, changes = [], [], [], [], [], [], []
    for entry in decisions:
        i, fp = str(entry["id"]), entry_fp(entry)
        if fp in done:
            already.append({"id": i, "action": entry["action"], "entry": fp, "rev": done[fp].get("rev")})
            continue
        sec, e = index[i]
        if "rev" in entry and entry["rev"] != e["rev"]:
            c = {"id": i, "action": entry["action"], "pinned": entry["rev"], "now": e["rev"], "message": CONFLICT}
            if not force:
                conflicts.append({**c, "fix": "look at it again in the current pack and update the rev, or apply with --force"})
                continue
            warnings.append(f"{i}: {CONFLICT} (rev {entry['rev']} -> {e['rev']}); applied anyway (--force)")
        if e.get("stale"):
            warnings.append(f"{i}: its stage has not re-run since the cut changed (stale in the pack)")
        rec = {"id": i, "action": entry["action"], "entry": fp, "rev": e["rev"], "section": sec}
        if entry["action"] == "approve":
            approved.append({**rec, "changes": []})
            continue
        ch, why = _map(sec, e, entry, ed, pack, ga)
        if why:
            unmapped.append({"id": i, "action": entry["action"], "reason": why, "entry": entry})
            continue
        for c in ch:
            c["source"] = i
        applied.append({**rec, "changes": ch})
        changes += ch
    notes = [{**n, "near": _near(pack, float(n["t"]))} for n in feedback.get("notes") or []]
    text = feedback.get("text") or None
    return {
        "edits": ed,
        "applied": applied,
        "approved": approved,
        "already": already,
        "conflicts": conflicts,
        "changes": changes,
        "profile_changes": {c["path"].removeprefix("profile."): c["value"] for c in changes if c["path"].startswith("profile.")},
        "for_agent": {"notes": notes, "text": text, "unmapped": unmapped},
        "warnings": warnings,
    }


# ------------------------------------------------------------------------------------------------ the LLM port
def proposal_schema() -> dict:
    """The reply the LLM port must give: ``{"decisions": [...]}``, each item the feedback file's own decision schema
    plus an optional ``why`` (a proposal is checked like a feedback entry)."""
    from .artifacts import _schema  # noqa: PLC0415

    item = copy.deepcopy(_schema("feedback")["properties"]["decisions"]["items"])
    item["properties"]["why"] = {"type": "string"}
    return {
        "type": "object",
        "required": ["decisions"],
        "properties": {"decisions": {"type": "array", "maxItems": 50, "items": item}},
    }


def propose(provider: Any, pack: dict, for_agent: dict) -> tuple[list[dict], list[str]]:
    """Proposals from the LLM port for the notes and free text (``--propose`` only): decision entries in the
    feedback format, each validated against the pack like a feedback entry (``check_entry``); never applied. Returns
    (proposals, warnings). Without a provider, or when no reply validates: no proposals and the reason."""
    from .llm import LLMError, ask_json  # noqa: PLC0415

    if not (for_agent.get("notes") or for_agent.get("text")):
        return [], []
    if not getattr(provider, "enabled", False):
        return [], ['--propose: no LLM provider configured ([llm] provider = "none"); notes and text are listed only']
    index = _index(pack)
    lines = []
    for sec in KINDS:
        for e in pack.get(sec) or []:
            what = e.get("text") or e.get("title") or e.get("params") or e.get("owner") or ""
            t = e.get("t0", e.get("out0", e.get("t", e.get("src0"))))
            lines.append(f"{e['id']} [{sec}] at {t}: {what}")
    asks = [f"note at {n['t']} s (on screen: {', '.join(n['near'])}): {n['text']}" for n in for_agent.get("notes") or []]
    if for_agent.get("text"):
        asks.append(f"free text: {for_agent['text']}")
    system = (
        "You turn a reviewer's notes on a video edit into structured decisions. Use only decision ids from the list. "
        "action is approve, reject or change; change takes text (captions), title (chapters), params/hold/place "
        "(graphics), params (overlays) or move {out0, out1} (face beats, layout: ids). Cuts, removed sentences, camera moves and B-roll spans take only approve or reject. Reply with JSON only: "
        '{"decisions": [{"id": "...", "action": "...", "why": "..."}]}'
    )
    schema = proposal_schema()

    def check(d: dict) -> list[str]:
        errs = []
        for p in d["decisions"]:
            errs += check_entry({k: v for k, v in p.items() if k != "why"}, index)
        return errs

    try:
        r = ask_json(provider, system, "Decisions:\n" + "\n".join(lines) + "\n\nReviewer:\n" + "\n".join(asks), schema, check)
    except LLMError as e:
        return [], [f"--propose: no valid proposal ({e}); notes and text are listed only"]
    return [{**p, "proposed": True} for p in r["decisions"]], []


# ------------------------------------------------------------------------------------------------ files
def graphics_anchors(run: Path) -> dict[str, dict | None]:
    """The graphics stage's anchor per cue id (``work/graphics.json``), which graphic overrides match on."""
    gp = Path(run) / "work" / "graphics.json"
    cues = ((read_artifact(gp, "graphics") or {}).get("cues") or []) if gp.exists() else []
    return {str(c.get("id", "")): c.get("anchor") for c in cues}


def apply_to_run(ctx: Any, base_profile: Any, *, force: bool = False, dry_run: bool = False, llm: bool = False) -> dict:
    """``rushes feedback apply``: read ``<take>/feedback.json``, build the current review pack of the run, apply,
    check the per-take profile values, then write ``<take>/edits.json`` (only when it changed) and append the
    applied-log ``<run>/feedback_log.json`` (nothing is written with ``dry_run``). ``base_profile`` is the profile
    without the take's own values (they are checked again on top of it). Returns the command's data."""
    from . import review_pack  # noqa: PLC0415
    from .artifacts import _check, schema_id, write_artifact  # noqa: PLC0415
    from .cache import RunLock  # noqa: PLC0415
    from .overlays import live  # noqa: PLC0415
    from .profiles import with_take_values  # noqa: PLC0415
    from .signoff import where  # noqa: PLC0415
    from .util import now  # noqa: PLC0415

    take, run = Path(ctx.take), Path(ctx.outdir)
    doc = load(take)
    with RunLock(run):
        pack = review_pack.build(
            run,
            take=take,
            max_chars=int(ctx.p("captions.max_chars", 32)),
            lines=int(ctx.p("captions.lines", 1)),
            live=lambda owner: live(ctx, owner),
        )
        anchors = graphics_anchors(run)
        lp = run / LOG_FILE
        log = read_artifact(lp, "feedback_log") if lp.exists() else {"applied": []}
        ep = take / "edits.json"
        edits = read_artifact(ep, "edits") if ep.exists() else {}
        res = apply(pack, doc, edits, graphics_anchors=anchors, log=log, force=force, where=str(path(take)))
        new = {"schema": schema_id("edits"), **{k: v for k, v in res["edits"].items() if k != "schema"}}
        changed = {k: v for k, v in new.items() if k != "schema"} != {k: v for k, v in edits.items() if k != "schema"}
        if changed:
            _check("edits", new, "edits.json")
            with_take_values(base_profile, new.get("profile") or {}, "edits.json")
        proposals, pwarn = ([], [])
        if llm:
            from .llm import Provider  # noqa: PLC0415

            # the base profile's [llm], never the take layer: edits.json must not choose where notes are sent
            proposals, pwarn = propose(Provider(base_profile.section("llm")), pack, res["for_agent"])
        recs = [
            {k: r[k] for k in ("entry", "id", "action", "rev", "section", "changes")} | {"at": now()}
            for r in res["applied"] + res["approved"]
        ]
        if not dry_run:
            if changed:
                write_artifact(ep, "edits", new)
            if recs:
                write_artifact(lp, "feedback_log", {"applied": [*(log.get("applied") or []), *recs]})
    conflicts = [f"{c['id']}: {c['message']} (rev {c['pinned']} -> {c['now']}); not applied" for c in res["conflicts"]]
    return {
        "applied": res["applied"],
        "approved": res["approved"],
        "already": res["already"],
        "conflicts": res["conflicts"],
        "changes": res["changes"],
        "profile_changes": res["profile_changes"],
        "for_agent": res["for_agent"],
        "proposals": proposals,
        "edits_changed": changed,
        "edits": str(ep),
        "log": str(lp),
        "dry_run": dry_run,
        "next": f"rushes run {where(ctx)}" if changed else None,
        "warnings": res["warnings"] + conflicts + pwarn,
    }
