"""sfx: subtle sound design on picture events, mixed after the picture layers exist (PLAN v0.3 SC3).

The audio stage runs before moves and graphics (and the draft tier shares it), so it cannot hear their events. This
pass runs after captions: it reads the events the run placed (graphic entrances in ``work/graphics.json``, screen
transitions as camera-overlay entrances in ``work/camoverlay.json``, punch-ins and other moves in
``work/moves.json`` when the moves stage wrote one), keeps the ones the style sounds and the cap allows
(``soundscape.cap_events``), places each SFX centred under the voice and re-applies the master's true-peak limiter,
and writes ``work/mix_sfx.wav``. ``work/sfx.json`` (``rushes.sfx/1``) records every SFX with its R2 decision id
(``sfx:<h>``: event kind + rush + the take time of the event), the asset with its licence, and ``mix``: the master
audio the render muxes. With nothing placed ``mix`` is ``work/mix.wav`` itself, so ``sound.sfx = "off"`` delivers
exactly the audio of a run without this stage. Plain cuts never get a sound.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from ..artifacts import artifact_names, read_artifact, write_artifact
from ..audio import soundrun
from ..audio import soundscape as ss
from ..audio.chain import master_limit
from ..decision_id import assign_ids, ms, rev_of
from ..pipeline import Ctx, stage
from ..timeline import from_dicts, output_fps
from ..util import jload, log

OUT = "mix_sfx.wav"


def _opt(ctx: Ctx, name: str, key: str) -> list[dict]:
    p = ctx.w(f"{name}.json")
    if not p.exists():
        return []
    doc = read_artifact(p, name) if name in artifact_names() else jload(p)  # moves.json: the moves stage's schema
    return list((doc or {}).get(key) or [])


def _inputs(ctx: Ctx) -> list[Path]:
    fixed = ["mix.wav", "audio.json", "edl.json", "graphics.json", "camoverlay.json", "moves.json"]
    return [ctx.w(f) for f in fixed] + soundrun.library_files(ctx, kinds=("sfx",))


def _anchor(pieces: list, t: float) -> tuple[str, int] | None:
    for i, p in enumerate(pieces):
        last = i == len(pieces) - 1
        if p.out0 - 1e-6 <= t and (t < p.out1 or (last and t <= p.out1 + 1e-6)):
            return p.rush, ms(min(p.src1, max(p.src0, p.src0 + (t - p.out0))))
    return None


@stage(
    "sfx",
    reads=["sound.sfx", "sound.sfx_max_per_min", "sound.sfx_mute", "sound.library", "plugins.allow", "audio.true_peak"],
    inputs=_inputs,
    outputs=["work/sfx.json"],  # and work/mix_sfx.wav when SFX are placed (state "made": missing = re-run)
    needs=[f"work/{f}" for f in ("mix.wav", "audio.json", "edl.json", "graphics.json", "camoverlay.json", "moves.json")],
    writes=["work/mix_sfx.wav"],
)
def sfx(ctx: Ctx) -> None:
    """Subtle SFX on graphic entrances, screen transitions and moves (``sound.sfx``), capped per minute; never on a plain cut."""
    style = str(ctx.p("sound.sfx", "off") or "off")
    ctx.w(OUT).unlink(missing_ok=True)
    ctx.state.setdefault("stages", {}).setdefault("sfx", {})["made"] = []  # set when the SFX master is written
    doc: dict = {"style": style, "cap": 0, "mix": "work/mix.wav", "reason": None, "events": [], "skipped": [], "assets": []}
    if style not in ss.SFX_STYLES:
        write_artifact(ctx.w("sfx.json"), "sfx", doc | {"reason": f"sound.sfx = {style}"})
        log(f"sfx: off (sound.sfx = {style})")
        return
    P = ss.SFX_STYLES[style]
    cap = int(ctx.p("sound.sfx_max_per_min", 0) or 0) or int(P["cap"])
    doc["cap"] = cap
    edl = read_artifact(ctx.w("edl.json"), "edl")
    pieces = from_dicts(edl["pieces"], output_fps(edl))
    cams = [o for o in _opt(ctx, "camoverlay", "overlays") if float(o["out0"]) > 0.05]  # an entrance, not the opening
    cands = ss.sfx_candidates(_opt(ctx, "graphics", "cues"), cams, _opt(ctx, "moves", "moves"), style)
    for e in cands:
        at = _anchor(pieces, e["t"])
        e["key"] = [e["kind"], at[0], at[1]] if at else [e["kind"], "out", ms(e["t"])]
        e["rev"] = rev_of([e["kind"], e["ref"]])
        e["_ord"] = [e["t"], e["ref"]]
    assign_ids(cands, lambda e: "sfx")
    mute = {str(x) for x in ctx.p("sound.sfx_mute") or []}
    live = [e for e in cands if e["id"] not in mute]
    kept, dropped = ss.cap_events(live, cap)
    dropped += [{**e, "reason": "muted (sound.sfx_mute)"} for e in cands if e["id"] in mute]
    ctx.events.considering(
        f"sounds on {len(cands)} picture event(s), at most {cap} a minute",
        [{"id": e["id"], "kind": e["kind"], "t": round(e["t"], 3)} for e in cands],
        criteria=[
            "a picture event (never a plain cut)",
            "priority graphic > transition > punch-in > move",
            f"{ss.SFX_SPACING:g} s apart",
        ],
    )
    cat = {a.id: a for a in soundrun.catalogue(ctx) if a.kind == "sfx"} if kept else {}
    placed = []
    for e in kept:
        aid = P["kinds"][e["kind"]]
        a = cat.get(aid)
        if a is None:
            dropped.append({**e, "reason": f"no {aid} sound in the pack or the library"})
            continue
        placed.append({**e, "asset": aid})
    clean = [{k: v for k, v in e.items() if k not in ("_ord", "rev")} for e in placed]
    doc["skipped"] = sorted(({k: v for k, v in e.items() if k not in ("_ord", "rev")} for e in dropped), key=lambda e: e["t"])
    if not placed:
        doc["reason"] = "no picture event to sound" if not cands else "every event was capped or muted"
        write_artifact(ctx.w("sfx.json"), "sfx", doc)
        log(f"sfx: nothing placed ({doc['reason']})")
        return
    mix, sr = sf.read(str(ctx.w("mix.wav")), dtype="float32", always_2d=True)
    aj = read_artifact(ctx.w("audio.json"), "audio") if ctx.w("audio.json").exists() else {}
    ref = ((aj.get("stages") or {}).get("voice_bus") or {}).get("M_p95")
    ref = float(ref) if ref is not None else float(np.percentile(ss.momentary(mix, sr), 95))
    sounds = {aid: sf.read(str(cat[aid].path), dtype="float32", always_2d=True)[0] for aid in {e["asset"] for e in clean}}
    out, recs = ss.mix_sfx(mix, sr, clean, sounds, ref, float(P["under_db"]))
    y, gr = master_limit(out, sr, float(ctx.p("audio.true_peak", -1.5)))
    sf.write(str(ctx.w(OUT)), y, sr, subtype="FLOAT")
    for r in recs:
        ctx.events.decided(
            f"{r['asset']} on the {r['kind']} at {r['t']:.2f} s",
            f"a {style} sound on a {r['kind']} ({r['ref'] or 'event'})",
            chosen=r["asset"],
            decision_id=r["id"],
            rejected=["none"],
            confidence=0.8,
        )
    doc |= {
        "mix": f"work/{OUT}",
        "events": [{**r, "t": round(r["t"], 4)} for r in recs],
        "assets": [cat[aid].record() for aid in sorted({e["asset"] for e in clean})],
        "limiter_max_db": round(float(gr.max()), 2),
        "ref_m": round(ref, 1),
        "under_db": float(P["under_db"]),
    }
    write_artifact(ctx.w("sfx.json"), "sfx", doc)
    ctx.state.setdefault("stages", {}).setdefault("sfx", {})["made"] = [f"work/{OUT}"]  # missing later = a re-run
    log(f"sfx: {len(recs)} sound(s) placed ({style}, cap {cap}/min), {len(doc['skipped'])} skipped")
