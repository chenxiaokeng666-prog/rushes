"""The soundscape inside a run: profile keys (``[sound]``) -> the audio stage's beds and the sfx stage's events,
decision records with R2 ids (``music:``, ``ambience:``, ``sfx:``), the agent-mind events and the asset provenance.

Pure planning lives in ``soundscape``; this module reads the run's profile and files.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..decision_id import decision_key
from . import soundpack
from . import soundscape as ss

if TYPE_CHECKING:
    from ..pipeline import Ctx

ROOMTONE_RECORD = {
    "id": "roomtone",
    "kind": "ambience",
    "origin": "take",
    "file": None,
    "sha256": None,
    "licence": "the take's own recording",
    "source": "the take's pauses (chain.room_tone)",
    "author": None,
    "title": "Room tone",
    "licensed": True,
}


def section(ctx: Ctx) -> dict:
    try:
        return dict(ctx.profile.section("sound") or {})
    except Exception:  # noqa: BLE001 - a profile without the section: everything off
        return {}


def allowed_plugins(ctx: Ctx) -> set[str]:
    return {str(x) for x in (ctx.p("plugins.allow") or [])}


def library(ctx: Ctx) -> Path | None:
    lib = str(section(ctx).get("library") or "").strip()
    return Path(lib).expanduser() if lib else None


def wants_assets(S: dict) -> bool:
    return (
        S.get("music", "none") != "none" or S.get("ambience", "none") not in ("none", "roomtone") or S.get("sfx", "off") != "off"
    )


def library_files(ctx: Ctx, kinds: tuple[str, ...] = ("music", "ambience")) -> list[Path]:
    """The library files a stage depends on (audio and licence files), for its input fingerprint."""
    S = section(ctx)
    lib = library(ctx)
    files: list[Path] = []
    if lib and lib.is_dir() and wants_assets(S):
        files += sorted(
            p for p in lib.rglob("*") if p.is_file() and (p.suffix.lower() in ss.AUDIO_EXT or p.name.endswith(".licence.json"))
        )
    if "music" in kinds and ctx.p("audio.music"):
        mp = Path(str(ctx.p("audio.music"))).expanduser()
        files += [p for p in (mp, ss.licence_file(mp)) if p.exists()]
    return files


def catalogue(ctx: Ctx) -> list[ss.Asset]:
    return ss.catalogue(soundpack.materialise(), library(ctx), allowed_plugins(ctx))


def did(kind: str, key: list) -> str:
    return decision_key(kind, key)


# ------------------------------------------------------------------------------------------------ beds (audio stage)
def plan_beds(ctx: Ctx, A: dict, words: list[tuple[float, float]], edl: dict) -> tuple[Any, dict]:
    """``(beds_fn or None, report)`` for ``chain.finish``. None when music and ambience are off (the mix is then
    bit-identical to a run without the soundscape). Emits the music ``considering`` / ``decided`` events."""
    from . import chain  # noqa: PLC0415

    S = section(ctx)
    music, amb = str(S.get("music", "none")), str(S.get("ambience", "none"))
    rep: dict = {"music": music, "ambience": amb, "decisions": [], "assets": [], "skipped": []}
    if ctx.p("audio.music"):  # the PF8 explicit bed: used as it is, its licence recorded and gated
        a = ss.read_asset(Path(str(ctx.p("audio.music"))).expanduser(), "path", allowed_plugins(ctx), kind="music")
        rep["assets"].append(a.record())
        if music != "none":
            rep["skipped"].append("sound.music: audio.music is set, that bed is used")
            music = "none"
    if music == "none" and amb == "none":
        return None, rep
    cat = catalogue(ctx)
    by_id = {a.id: a for a in cat}
    runtime = float(edl.get("runtime") or 0.0)
    chapters = [float(c["t"]) for c in edl.get("chapters") or []]
    picks: list[dict] = []
    if music != "none":
        where = str(S.get("music_where", "all"))
        book = where == "bookends"
        split = book or bool(S.get("music_sections", True))
        secs = ss.sections(runtime, words, chapters, split=split, max_end=float(S.get("bookend_max_s", 20.0)) if book else None)
        picks = ss.choose(cat, secs, str(S.get("music_mood", "auto")), None if music == "auto" else music, where=where)
        for p in picks:
            p["id"] = did("music", p["key"])
            cands = [c["id"] for c in p["candidates"]]
            ctx.events.considering(
                f"music for the {p['section']} ({p['t0']:.1f}-{p['t1']:.1f} s)",
                cands,
                criteria=[f"mood {p['mood']}", "tempo for the section", "licence on file", "continuity with the body"],
                scores=[c["score"] for c in p["candidates"]],
            )
            ctx.events.decided(
                f"music for the {p['section']}",
                p["reason"],
                chosen=p["chosen"] or "none",
                decision_id=p["id"],
                rejected=[c for c in cands if c != (p["chosen"] or "none")],
                confidence=p["confidence"],
            )
            rep["decisions"].append(
                {"kind": "music", **{k: v for k, v in p.items() if k != "candidates"}, "candidates": p["candidates"]}
            )
        for aid in dict.fromkeys(p["chosen"] for p in picks if p["chosen"]):
            rep["assets"].append(by_id[aid].record())
    under_db, gap_db = float(S.get("music_under_db", 20.0)), float(S.get("music_gap_db", 12.0))
    if under_db < gap_db:  # the duck would raise the bed under speech: clamp, say so
        rep.setdefault("notices", []).append(
            f"sound.music_gap_db {gap_db:g} is more than sound.music_under_db {under_db:g}: the gap level is clamped to "
            f"{under_db:g} dB (no duck); set music_under_db >= music_gap_db"
        )
        gap_db = under_db
    pack_amb = next((a for a in cat if a.kind == "ambience" and a.licensed), None)
    level = float(S.get("ambience_db", -48.0))

    def beds_fn(vbus: np.ndarray, sr: int, w: list[tuple[float, float]]) -> tuple[list[np.ndarray], dict]:
        out: list[np.ndarray] = []
        info: dict = {}
        if any(p["chosen"] for p in picks):
            loaded = {p["chosen"]: chain._load_stereo(by_id[p["chosen"]].path, sr) for p in picks if p["chosen"]}
            act = chain.speech_activity(vbus, sr, w)
            bed, info["music"] = ss.music_bed(
                picks,
                loaded,
                by_id,
                vbus,
                sr,
                act,
                w,
                under_db=under_db,
                gap_db=gap_db,
                attack=float(A.get("duck_attack", 0.05)),
                release=float(A.get("duck_release", 0.5)),
                hold=float(A.get("duck_hold", 1.2)),
                beat_align=bool(S.get("beat_align", False)),
            )
            out.append(bed)
        if amb != "none":
            pa = chain._load_stereo(pack_amb.path, sr) if pack_amb is not None and amb in ("auto", "pack") else None
            b, info["ambience"] = ss.ambience_bed(amb, vbus, sr, w, level, pa)
            if b is not None:
                out.append(b)
        return out, info

    rep["pack_ambience"] = pack_amb.record() if pack_amb is not None and amb in ("auto", "pack") else None
    return beds_fn, rep


def finish_report(ctx: Ctx, rep: dict, stages_sound: dict | None) -> dict:
    """Fill the beds' measurements and the ambience decision (resolved while mixing) into the sound report."""
    info = stages_sound or {}
    rep["levels"] = {k: v for k, v in info.items()}
    am = info.get("ambience")
    pack_rec = rep.pop("pack_ambience", None)
    if rep.get("ambience", "none") != "none":
        src = (am or {}).get("source")
        if src == "roomtone":
            rep["assets"].append(dict(ROOMTONE_RECORD))
        elif src == "pack" and pack_rec:
            rep["assets"].append(pack_rec)
        if am is None:
            why = "no ambience was made"
        elif src == "roomtone":
            why = f"the take's own room tone, raised {am.get('roomtone_gain_db')} dB to {am.get('level_db')} dBFS"
        elif src == "pack":
            why = am.get("fallback") or "sound.ambience = pack"
            why = f"the pack's room air ({why})"
        else:
            why = "no licensed ambience in the pack or the library"
        d = {
            "kind": "ambience",
            "id": did("ambience", ["ambience"]),
            "key": ["ambience"],
            "chosen": src or "none",
            "candidates": [{"id": c, "score": None} for c in ("roomtone", "pack", "none")],
            "reason": why,
            "confidence": 0.9 if src else 0.5,
            "t0": 0.0,
            "t1": None,
        }
        rep["decisions"].append(d)
        ctx.events.considering(
            "room ambience under the voice",
            ["roomtone", "pack", "none"],
            criteria=["the take's own room first", "level reachable"],
        )
        ctx.events.decided(
            "room ambience",
            why,
            chosen=d["chosen"],
            decision_id=d["id"],
            rejected=[c for c in ("roomtone", "pack", "none") if c != d["chosen"]],
            confidence=d["confidence"],
        )
    return rep
