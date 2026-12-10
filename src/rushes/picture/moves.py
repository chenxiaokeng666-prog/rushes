"""Plan the camera moves on the base picture (DESIGN 10.10b; PF1 hide jump cuts). Pure: no files, no ffmpeg.

Three kinds, all on the output frame grid, rendered by ``rushes.render.camera``, each placed only on a moment the
speaker stresses (intentional, driven by the content, and few). A moment is a sentence whose salience
(``work/salience.json``) plus up to ``prosody.LIFT_WEIGHT`` for how it is said (a pause before it, a loudness or pitch
peak: ``rushes.picture.prosody``) reaches the style's ``min_salience``:

- **punch-in** (cut-in, PF1): a salient sentence starts within ``OPEN_S`` of a jump cut (a piece start): that piece is
  framed tight (a style scale, the larger for a strong moment) and the cut back to wide is covered by the same change.
  Two punch-ins are never neighbours; a chapter start resets to wide. A cut after a retake / filler / false start with
  nothing salient is still covered, ranked after every real moment.
- **push-in**: on a face piece long enough for it, a slow eased push (``ease-in-out``) toward the face that starts at
  least ``PUSH_LEAD_S`` before a salient sentence and ends on the piece's last frame (it resets at the cut). Its end
  scale stays ``MIN_STEP`` below the next punch-in, so the cut after it still changes framing.
- **ken-burns**: the same slow push, centred, on screen pieces (a face track that shows no face) while a salient
  sentence is said, capped where on-screen text would go soft (``text_cap``, from OCR line heights); without that
  evidence only lossless moves (scale up to the headroom), so an equal-size screen gets none.

A jump cut no move changes the framing across gets a **cut cover** (the quiet category, ``COVER_KINDS``, id prefix
``cover:``; never animated, no SFX, outside ``max_per_min`` and ``min_gap_s``). A visible face jump gets a static
reframe (alternating wide and ``Style.cover``) or, for a small jump or no room, a short dissolve. Screen-main cuts
alternate a subtle screen reframe and, when visible, pulse the camera overlay; without safe scale headroom they
crossfade. A jump the face does not make (under ``SEE_PX``) stays as it is, with the reason in ``cuts``. qa's
``moves_jump_cuts`` only checks cuts with no exemption and no dissolve. Each move's ``reason`` quotes the moment
("punch-in on a key point: 'The key thing to take away...'", "push-in before the number '1.5 degrees'") and carries a
``moment`` record. Without salience no decorative move is placed; screen-main cut coverage does not need a face
engine.

The subject is the piece's median face box (analyze track, main rush, Take time); the crop puts the eye line on the
upper third of the crop, clamped inside the picture. Moves are accepted best first (highest moment score) while every
60 s window holds at most ``max_per_min`` of them (all kinds) and starts are at least ``min_gap_s`` apart.

Headroom = source pixels per output pixel. Effective upscale = scale / headroom. ``over_headroom = "cap"`` limits the
scale to ``headroom x max_upscale``; ``"warn"`` keeps it (qa then fails above ``max_upscale``). Every move gets an R2
decision id ``move:<hash>`` over its Take-time anchor (``review_pack.assign_ids``).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from ..render.camera import Seg, clamp_centre, move_segments, sample
from .prosody import LIFT_WEIGHT, SAL_FLOOR

MIN_STEP = 0.04  # the smallest scale change that reads as a new framing at a jump cut
NO_COVER = "no room for a cut cover here"  # a visible jump nothing could cover (a one-frame piece, no neighbour room)
COVER_KINDS = ("cut-cover", "dissolve")  # the quiet category: never animated, no SFX, outside max_per_min / min_gap_s
SEE_PX = 6.0  # a face that moves less than this across a cut (px at 1080p) makes an invisible jump: left as it is
STATIC_PX = 30.0  # from this much a jump gets a static reframe; between SEE_PX and this, a short dissolve
DISSOLVE_FRAMES = 2  # the two frames around the cut are mixed (a morph cut): no frame is added or lost
CAM_POP_SCALE = 1.06  # the presenter's corner card briefly grows this much at a covered screen cut
CAM_POP_S = 0.30  # full 1.00 -> CAM_POP_SCALE -> 1.00 pulse, centred on the cut
EDGE_S = 1.0  # the face is compared over this long before and after the cut
OPEN_S = 2.5  # a cut-in lands on a salient sentence that starts within this many seconds of the piece start
PUSH_LEAD_S = 1.0  # a push-in starts at least this long before the salient sentence it builds toward
STRONG = 0.75  # a moment at least this strong takes the larger punch-in scale
PUNCH_GAP = 0.02  # two punch-in scales differ by at least this
EYE_LINE = 0.4  # eyes sit this far down the face box
THIRD = 1 / 3  # where the eye line lands in the crop
JITTER_RATIO = 0.5  # largest second difference / largest first difference of a smooth path
WINDOW_S = 60.0
VETO_TOL = 0.0015  # a veto's take time (3 decimals in edits.json) matches the move starting within this
CUT_FLAGS = {"retake", "filler", "false_start", "fragment"}


@dataclass(frozen=True)
class Style:
    push: tuple[float, float]  # push-in end scale range
    push_dur: tuple[float, float]  # push-in length range, seconds (shorter pieces get no push)
    punch: tuple[float, float]  # the two punch-in scales (smaller, larger)
    kb: float  # Ken Burns end scale
    max_per_min: float  # moves (all kinds) per 60 s window
    min_gap_s: float  # least seconds between the starts of two moves
    min_salience: float  # least salience (plus delivery lift) a moment needs to get a move
    max_upscale: float  # effective upscale allowed past the headroom
    cover: float = 1.07  # the static reframe of a cut cover (alternates with 1.00)


STYLES: dict[str, Style] = {
    "subtle": Style(
        push=(1.03, 1.05),
        push_dur=(6.0, 12.0),
        punch=(1.08, 1.10),
        kb=1.04,
        max_per_min=3,
        min_gap_s=12.0,
        min_salience=0.5,
        max_upscale=1.10,
    ),
    "energetic": Style(
        push=(1.05, 1.08),
        push_dur=(4.0, 8.0),
        punch=(1.11, 1.15),
        kb=1.06,
        max_per_min=6,
        min_gap_s=6.0,
        min_salience=0.4,
        max_upscale=1.15,
    ),
}


@dataclass
class Plan:
    style: str
    cfg: dict
    fps: float
    frames: int
    moves: list[dict] = field(default_factory=list)
    cuts: list[dict] = field(default_factory=list)
    considered: list[dict] = field(default_factory=list)  # agent-mind records (``considering`` / ``decided``)
    warnings: list[str] = field(default_factory=list)
    dissolves: list[dict] = field(default_factory=list)  # cut covers by a short dissolve (applied by render)

    def doc(self) -> dict:
        """The body of ``work/moves.json`` (``rushes.moves/1``)."""
        c = self.cfg
        return {
            "style": self.style,
            "over_headroom": c.get("over_headroom", "cap"),
            "max_upscale": float(c.get("_max_upscale", 1.0)),
            "max_per_min": float(c.get("_max_per_min", 0.0)),
            "min_gap_s": float(c.get("_min_gap_s", 0.0)),
            "min_salience": float(c.get("_min_salience", 0.0)),
            "headroom": round(float(c.get("headroom", 1.0)), 6),
            "fps": self.fps,
            "frames": self.frames,
            "moves": self.moves,
            "cuts": self.cuts,
            "dissolves": self.dissolves,
            "warnings": self.warnings,
        }


# ------------------------------------------------------------------------------------------------ helpers


def headroom(src: tuple[int, int], out: tuple[int, int], fit: str) -> float:
    """Source pixels per output pixel through the picture fit (``crop`` fills, the others fit inside)."""
    sw, sh = src
    W, H = out
    if not (sw and sh and W and H):
        return 1.0
    s = max(W / sw, H / sh) if fit == "crop" else min(W / sw, H / sh)
    return 1.0 / s


def _face(faces: list[dict], t0: float, t1: float) -> tuple[list[float] | None, float]:
    """Median face box over ``[t0, t1)`` (Take time) when most samples have one, and the frontal share."""
    inside = [s for s in faces if t0 <= float(s["t"]) < t1]
    if not inside and faces:
        inside = [min(faces, key=lambda s: abs(float(s["t"]) - (t0 + t1) / 2))]
    boxes = [s["box"] for s in inside if s.get("box")]
    if not inside or 2 * len(boxes) <= len(inside):
        return None, 0.0
    med = [sorted(b[i] for b in boxes)[len(boxes) // 2] for i in range(4)]
    frontal = sum(bool(s.get("frontal")) for s in inside if s.get("box")) / len(boxes)
    return med, frontal


def _target(box: list[float] | None) -> tuple[float, float]:
    """Crop centre that puts the eye line on the upper third (before clamping); the picture centre without a face."""
    if not box:
        return 0.5, 0.5
    x, y, w, h = box
    return x + w / 2, y + EYE_LINE * h


def _centre(box: list[float] | None, s: float) -> tuple[float, float]:
    cx, eye = _target(box)
    return clamp_centre((cx, eye + (0.5 - THIRD) / s), s)


def _round(x: float) -> float:
    return round(float(x), 6)


# ------------------------------------------------------------------------------------------------ planning


def plan(
    pieces: list[dict],
    words: list[dict],
    faces: list[dict] | None,
    fps: float,
    cfg: dict,
    *,
    chapters: list[dict] | None = None,
    flags: dict | None = None,
    sentences: list[dict] | None = None,
    cut_sids: list[int] | None = None,
    salience: list[dict] | None = None,
    prosody: dict | None = None,
) -> Plan:
    """Plan the moves of one edit. ``cfg``: ``style``, ``max_per_min`` (0 = style), ``max_upscale`` (0 = style),
    ``over_headroom``, ``headroom``, ``min_gap_s`` / ``min_salience`` (None = style) and optionally ``text_cap``
    (largest legible Ken Burns scale). ``salience`` is work/salience.json's sentences, ``prosody`` the delivery cues
    per sentence id (``rushes.picture.prosody``)."""
    from ..review_pack import assign_ids, ms, rev_of  # noqa: PLC0415 (ids follow R2's decision-id scheme)

    style = str(cfg.get("style", "subtle"))
    frames = int(pieces[-1]["f1"]) if pieces else 0
    out = Plan(style, dict(cfg), fps, frames)
    if not pieces or (style == "off" and not (cfg.get("cover_screen_cuts", True) and cfg.get("screen_main"))):
        return out
    # ``off`` disables decorative moves. Screen cut coverage has its own switch and uses the quiet subtle framing.
    S = STYLES["subtle"] if style == "off" else STYLES[style]
    per_min = float(cfg.get("max_per_min") or 0) or S.max_per_min
    max_up = float(cfg.get("max_upscale") or 0) or S.max_upscale
    gap_s = S.min_gap_s if cfg.get("min_gap_s") is None else float(cfg["min_gap_s"])
    thr = S.min_salience if cfg.get("min_salience") is None else float(cfg["min_salience"])
    out.cfg["_max_per_min"], out.cfg["_max_upscale"] = per_min, max_up
    out.cfg["_min_gap_s"], out.cfg["_min_salience"] = gap_s, thr
    # floored to the 6 decimals moves.json stores: the gate sees the same cap, and it never exceeds the true headroom
    head = math.floor(float(cfg.get("headroom") or 1.0) * 1e6) / 1e6
    out.cfg["headroom"] = head
    # floored to the artifact's 6 decimals: a stored (rounded) scale never lands above the cap
    cap = math.floor(head * max_up * 1e6) / 1e6 if cfg.get("over_headroom", "cap") == "cap" else math.inf
    if faces is None and not (cfg.get("cover_screen_cuts", True) and cfg.get("screen_main")):
        out.warnings.append("no face track (no face engine): no subject is known, so no moves were placed")
        out.cuts = [
            {"f": int(p["f0"]), "out": _round(p["out0"]), "exempt": "no face track (no face engine)"} for p in pieces[1:]
        ]  # every cut keeps a recorded reason
        return out
    if faces is None:
        out.warnings.append(
            "no face track (no face engine): decorative subject moves were skipped; screen cuts are still covered"
        )
        faces = []
    if salience is None:
        out.warnings.append("no salience (work/salience.json): moves follow what is said, so none were placed")
    sal = {int(x["id"]): x for x in salience or []} if style != "off" else {}
    pro = {int(k): v for k, v in (prosody or {}).items()}

    def capped(s: float) -> float:
        return min(s, cap)

    # the two punch-in scales after the headroom cap, kept apart; none when they cannot be told apart from wide
    lo_p, hi_p = capped(S.punch[0]), capped(S.punch[1])
    if hi_p - lo_p < PUNCH_GAP:
        lo_p = hi_p - PUNCH_GAP
    punch_ok = lo_p >= 1.0 + MIN_STEP - 1e-9
    if not punch_ok:
        out.warnings.append(f"no headroom for punch-ins (scale cap {cap:.3f}); visible jump cuts get a dissolve")

    # edits.json moves: review rejects (hide) and framings (a crop centre and / or scale a reviewer set in the studio)
    vetoes = [(str(v["kind"]), float(v["t"])) for v in cfg.get("vetoes") or [] if v.get("hide")]
    framings = [v for v in cfg.get("vetoes") or [] if not v.get("hide") and ("centre" in v or "scale" in v)]

    def vetoed(kind: str, src: float) -> bool:
        return any(k == kind and abs(t - src) < VETO_TOL for k, t in vetoes)

    chap_t = sorted(float(c["t"]) for c in chapters or [])
    flags = {int(k): set(v) for k, v in (flags or {}).items()}
    S_of = {int(s["id"]): s for s in sentences or []}
    cut = [int(x) for x in cut_sids or []]
    W = sorted(words or [], key=lambda w: float(w["t0"]))

    info = []
    for k, p in enumerate(pieces):
        a, b = float(p["src0"]), float(p["src1"])
        box, frontal = _face(faces, a, b)
        kind = "face" if box else "screen"
        edge0 = _face(faces, a, min(b, a + EDGE_S))[0] or box  # the face just after the cut / just before the next one
        edge1 = _face(faces, max(a, b - EDGE_S), b)[0] or box
        pw = [w for w in W if a - 1e-6 <= float(w["t0"]) < b]
        after = None
        if k > 0:
            gap0, gap1 = float(pieces[k - 1]["src1"]), a
            for sid in cut:
                s = S_of.get(sid)
                if s and gap0 - 1e-6 <= float(s["t0"]) and float(s["t1"]) <= gap1 + 1e-6 and flags.get(sid, set()) & CUT_FLAGS:
                    after = sorted(flags[sid] & CUT_FLAGS)[0].replace("_", " ")
                    break
        o0, o1 = float(p["out0"]), float(p["out1"])
        chapter = k > 0 and any(o0 - 1e-6 <= t < o1 for t in chap_t)
        info.append({"k": k, "box": box, "frontal": frontal, "kind": kind, "after": after, "chapter": chapter, "words": pw,
                     "a": a, "b": b, "o0": o0, "o1": o1, "edge0": edge0, "edge1": edge1})  # fmt: skip

    # what is said (salience) and how (prosody): every scored sentence is a moment; the salient ones drive the moves
    moments = _moments(S_of, sal, pro)
    salient = [m for m in moments if m["score"] >= thr]

    def opening(i: dict) -> dict | None:  # a salient sentence the cut lands on: it starts within OPEN_S of the piece start
        c = [m for m in salient if m["t0"] <= i["a"] + OPEN_S and m["t1"] > i["a"] + 0.3 and m["t0"] < i["b"]]
        return max(c, key=lambda m: m["score"], default=None)

    def inside(i: dict) -> dict | None:  # a salient sentence that starts inside the piece, early enough to build toward
        c = [m for m in salient if i["a"] - 1e-6 <= m["t0"] < i["b"] - 1.0]
        return max(c, key=lambda m: m["score"], default=None)

    def over(i: dict) -> dict | None:
        c = [m for m in salient if m["t0"] < i["b"] and m["t1"] > i["a"]]
        return max(c, key=lambda m: m["score"], default=None)

    # candidates, one per piece and kind
    cands: list[dict] = []
    for k, i in enumerate(info):
        p = pieces[k]
        dur = i["o1"] - i["o0"]
        if i["kind"] == "face":
            if k > 0 and not i["chapter"] and punch_ok and info[k - 1]["kind"] == "face":
                mo = opening(i)
                if mo:
                    cands.append({"kind": "punch-in", "k": k, "score": mo["score"], "mo": mo, "t": i["o0"]})
            mo = inside(i)
            if mo and dur >= S.push_dur[0]:
                t_m = i["o0"] + (mo["t0"] - i["a"])
                length = max(S.push_dur[0], min(dur, i["o1"] - (t_m - PUSH_LEAD_S)))
                if length > S.push_dur[1] + 1e-9:
                    out.considered.append(
                        _skip(
                            p, "push-in", f"the point ({_quote(mo['text'])}) comes more than {S.push_dur[1]:g} s before the cut"
                        )
                    )
                else:
                    cands.append({"kind": "push-in", "k": k, "score": mo["score"], "mo": mo, "t": i["o1"] - length,
                                  "length": length})  # fmt: skip
        else:
            mo = over(i)
            if mo and dur >= S.push_dur[0]:  # the push starts just before the sentence (or its part in this piece)
                t_m = i["o0"] + max(0.0, mo["t0"] - i["a"])
                length = max(S.push_dur[0], min(dur, i["o1"] - (t_m - PUSH_LEAD_S)))
                cands.append({"kind": "ken-burns", "k": k, "score": mo["score"], "mo": mo, "t": i["o1"] - length,
                              "length": length})  # fmt: skip

    # accepted best first under: moves.max_per_min in any 60 s, the minimum gap, one move per piece, no two punch-ins
    # side by side (a punch-in is covered back to wide by the next cut), a push-in keeps room under the next punch-in
    taken: list[float] = []
    chosen: dict[int, dict] = {}
    used: set[int] = set()  # one move per moment
    push_room = S.push[0] <= lo_p - MIN_STEP + 1e-9
    for c in sorted(cands, key=lambda c: (-c["score"], c["t"])):
        k, kd = c["k"], c["kind"]
        why = None
        trial = sorted([*taken, c["t"]])
        if k in chosen:
            why = "another move already covers this piece"
        elif kd == "punch-in" and any(j in chosen and chosen[j]["kind"] == "punch-in" for j in (k - 1, k + 1)):
            why = "a punch-in right next to it already covers the cut"
        elif kd == "punch-in" and k - 1 in chosen and chosen[k - 1]["kind"] == "push-in" and not push_room:
            why = "no room for a push-in before the punch-in"
        elif kd == "push-in" and k + 1 in chosen and chosen[k + 1]["kind"] == "punch-in" and not push_room:
            why = "no room for a push-in before the next punch-in"
        elif c["mo"] is not None and c["mo"]["sid"] in used:
            why = "that moment already has a move"
        elif any(abs(c["t"] - u) < gap_s - 1e-9 for u in taken):
            why = f"closer than {gap_s:g} s to another move"
        elif not all(sum(a <= b < a + WINDOW_S for b in trial) <= per_min for a in trial):
            why = f"over moves.max_per_min ({per_min:g} per minute)"
        if why:
            if c["mo"] is not None:
                out.considered.append(_skip(pieces[k], kd, why))
            continue
        taken = trial
        chosen[k] = c
        if c["mo"] is not None:
            used.add(c["mo"]["sid"])

    # framing per piece: a punch scale on the chosen punch-in pieces, wide elsewhere
    scale = [1.0] * len(pieces)
    last_tight = None
    for k in sorted(chosen):
        c = chosen[k]
        if c["kind"] != "punch-in":
            continue
        want = hi_p if (c["score"] >= STRONG or info[k]["after"]) else lo_p
        alt = lo_p if want == hi_p else hi_p
        scale[k] = want if last_tight is None or abs(want - last_tight) > 1e-9 else alt
        last_tight = scale[k]

    text_cap = cfg.get("text_cap")
    moves: list[dict] = []
    for k in sorted(chosen):
        c, i, p = chosen[k], info[k], pieces[k]
        mo = c["mo"]
        dur = i["o1"] - i["o0"]
        f1 = int(p["f1"])
        span = (dur - S.push_dur[0]) / max(1e-9, S.push_dur[1] - S.push_dur[0])
        if c["kind"] == "punch-in":
            ctr = _centre(i["box"], scale[k])
            why = _say("punch-in", mo, W)
            m = _move("punch-in", k, p, int(p["f0"]), f1, scale[k], scale[k], ctr, ctr, "hold", why, c["score"], head)
            m["cands"] = [{"scale": round(lo_p, 4), "score": round(1 - c["score"], 3)}, {"scale": round(hi_p, 4), "score": round(c["score"], 3)}]  # fmt: skip
        elif c["kind"] == "push-in":
            f0 = max(int(p["f0"]), f1 - round(c["length"] * fps))
            nxt = scale[k + 1] if k + 1 < len(pieces) and scale[k + 1] > 1.0 else math.inf  # room under a next punch-in
            s1 = min(S.push[0] + (S.push[1] - S.push[0]) * min(1.0, span), nxt - MIN_STEP, capped(S.push[1]))
            if s1 < S.push[0] - 1e-9:
                out.considered.append(_skip(p, "push-in", f"no room for a push-in (scale cap {min(cap, nxt - MIN_STEP):.3f})"))
                continue
            c0, c1 = _centre(i["box"], 1.0), _centre(i["box"], s1)
            why = _say("push-in", mo, W, (f1 - f0) / fps, s1)
            m = _move("push-in", k, p, f0, f1, 1.0, s1, c0, c1, "ease-in-out", why, c["score"], head)
        else:
            f0 = max(int(p["f0"]), f1 - round(c["length"] * fps))
            # no OCR line heights known: lossless only (a 4K or 1440p screen still moves; an equal-size one does not)
            legible = float(text_cap) if text_cap else max(1.0, head)
            lim = min(S.kb, legible, capped(S.kb))
            if lim < 1.01:
                out.considered.append(_skip(p, "ken-burns", f"text would go soft (cap {lim:.3f})"))
                continue
            s1 = 1.0 + (lim - 1.0) * max(0.5, min(1.0, span))
            why = _say("ken-burns", mo, W, (f1 - f0) / fps, s1, lim)
            m = _move("ken-burns", k, p, f0, f1, 1.0, s1, (0.5, 0.5), (0.5, 0.5), "ease-in-out", why, c["score"], head)
        if mo:
            m["moment"] = {key: mo[key] for key in ("sid", "score", "reason", "cues", "text", "delivery", "source")}
        moves.append(m)

    covers, dissolves, seen = _plan_covers(out, pieces, info, moves, fps, frames, S, cap, head)
    moves += covers
    moves.sort(key=lambda m: m["f0"])
    for m in moves:
        _move_anchor(m, pieces[m["piece"]], fps, ms)
        m["_ord"] = [m["f0"]]
    for d in dissolves:
        _anchor(d, pieces[d["piece"]], fps, rev_of, ms)
    # Covered ranges come off after selection, so alternation, end scales and per-minute slots stay as planned. B-roll
    # and face beats remove a wholly hidden move; source-card crossings split it while preserving its sampled path.
    opaque = opaque_ranges(cfg.get("covered") or [])
    visible = []
    for m in moves:
        under = next((i for a, b, i in opaque if not i.startswith("card:") and a < m["f0"] and m["f1"] < b), None)
        if under is not None:
            what = "a face beat" if under.startswith("layout:") else "a B-roll span"
            out.considered.append(_skip(pieces[m["piece"]], m["kind"], f"under {what} ({under})"))
            continue
        parts = split_around_cards(m, opaque, fps)
        if not parts:
            card = next((i for a, b, i in opaque if i.startswith("card:") and a < m["f1"] and m["f0"] < b), "card")
            out.considered.append(_skip(pieces[m["piece"]], m["kind"], f"under a source card ({card})"))
            continue
        for part in parts:
            _move_anchor(part, pieces[part["piece"]], fps, ms)
        visible.extend(parts)
    moves = visible
    for m in moves:
        fr = next((v for v in framings if v["kind"] == m["kind"] and abs(float(v["t"]) - m["src0"]) < VETO_TOL), None)
        if fr is not None and m["kind"] not in COVER_KINDS:  # a cut cover is vetoed, never reframed
            reframe(m, fr, cap, head)
        m["rev"] = rev_of([m["scale0"], m["scale1"], m["ease"], m["f1"] - m["f0"], m["centre"], m.get("path")])
    assign_ids([m for m in moves if m["kind"] not in COVER_KINDS], lambda m: "move")
    assign_ids([m for m in moves if m["kind"] in COVER_KINDS], lambda m: "cover")
    assign_ids(dissolves, lambda m: "cover")

    # Review vetoes come off last: the plan and all other deterministic ids stay unchanged.
    kept = []
    vetoed_punch: set[int] = set()
    vetoed_dissolve: set[int] = set()
    for m in moves:
        if not vetoed(m["kind"], m["src0"]):
            kept.append(m)
            continue
        out.considered.append(_skip(pieces[m["piece"]], m["kind"], f"vetoed in review ({m['id']})"))
        if m["kind"] in ("punch-in", "cut-cover"):  # the vetoed piece shows wide, and so does the next: no cut reframes
            vetoed_punch.add(m["piece"])
    moves = kept
    opaque_cut = lambda f: hidden_cut(opaque, f)  # noqa: E731
    kept_d = []
    for d in dissolves:
        hid = opaque_cut(d["f"])
        if hid is not None:
            owner = (
                "a source card" if hid.startswith("card:") else "a face beat" if hid.startswith("layout:") else "a B-roll span"
            )
            out.considered.append(_skip(pieces[d["piece"]], "dissolve", f"under {owner} ({hid})"))
        elif vetoed("dissolve", d["src0"]):
            out.considered.append(_skip(pieces[d["piece"]], "dissolve", f"vetoed in review ({d['id']})"))
            vetoed_dissolve.add(d["piece"])
        else:
            kept_d.append(d)
    dissolves = kept_d
    dis_at = {d["f"] for d in dissolves}

    # the jump cuts: covered when the framing changes by MIN_STEP across the cut (qa's moves_jump_cuts), else the
    # reason it is left as it is. Most cuts have nothing salient to land on; that is by design, not a failure.
    total = max([frames, *(g.f1 for g in segments(moves))]) if moves else frames
    sc, _, _ = sample(segments(moves), total) if moves and total else ([], [], [])
    starts = {int(m["f0"]) for m in moves if m["kind"] == "punch-in"}
    for k in range(1, len(pieces)):
        i, prev, f = info[k], info[k - 1], int(pieces[k]["f0"])
        step = abs(sc[f] - sc[f - 1]) if sc and 0 < f < len(sc) else 0.0
        why = None
        screen_cut = i["kind"] == "screen" and prev["kind"] == "screen"
        hidden = hidden_cut(opaque, f)
        if i["chapter"] and not screen_cut:
            why = "chapter start"
        elif k in vetoed_punch:
            why = "vetoed in review"
        elif k - 1 in vetoed_punch:
            why = "after a vetoed punch-in"
        elif k in vetoed_dissolve:
            why = "vetoed in review"
        elif hidden is not None and f not in starts:  # never seen; a kept punch-in covers its own
            owner = (
                "a source card"
                if hidden.startswith("card:")
                else "a face beat"
                if hidden.startswith("layout:")
                else "a B-roll span"
            )
            why = f"hidden under {owner} ({hidden})"
        elif f in dis_at:
            pass  # a dissolve covers it
        elif screen_cut and not cfg.get("cover_screen_cuts", True):
            why = "screen cut coverage disabled"
        elif screen_cut:
            why = seen.get(k, NO_COVER) if step < MIN_STEP - 1e-9 else None
        elif i["kind"] != "face" or prev["kind"] != "face":
            why = "no face"
        elif step < MIN_STEP - 1e-9:
            why = seen.get(k, NO_COVER)
        cut = {"f": f, "out": _round(pieces[k]["out0"]), "exempt": why, **({"screen": True} if screen_cut else {})}
        if i["kind"] == "face" and prev["kind"] == "face":
            cut["jump_px"] = round(_face_jump(prev["edge1"], i["edge0"]), 1)
        if f in dis_at and why is None:
            cut["cover"] = "dissolve"
            cut["coverage"] = "crossfade" if screen_cut else "dissolve"
        elif screen_cut and why is None:
            if f in {int(x) for x in cfg.get("cam_cuts") or []}:
                cut["coverage"] = "cam-overlay-pop+screen-zoom"
                cut["overlay_pop"] = {"scale": CAM_POP_SCALE, "duration_s": CAM_POP_S}
            else:
                cut["coverage"] = "screen-zoom"
        elif why is None:
            cut["coverage"] = "framing-change"
        card = next((str(c[2]) for c in cfg.get("cards") or [] if int(c[0]) < f < int(c[1])), None)
        if card and why is None:
            cut["card"] = card  # the presenter card shows the A-roll here, without the camera moves: camoverlay dissolves it
        out.cuts.append(cut)
        if why is not None and why != NO_COVER and k not in seen:
            _record_uncovered(out, pieces[k], why, lo_p)
    for m in moves:
        m.pop("_ord", None)
        crit = (
            ["what is said at the cut (salience)", "how it is said (pause, loudness, pitch)", "minimum gap and per-minute cap",
             "differs from the previous punch-in", "within the headroom cap"]
            if m["kind"] == "punch-in"
            else ["screen cut coverage", "alternates wide and a subtle screen reframe", "headroom cap", "camera overlay visibility"]
            if m["kind"] == "cut-cover" and m.get("cover") == "screen-zoom"
            else ["the face jumps across the cut", "room for a static reframe (neighbouring framing)", "headroom cap", "B-roll opaque part"]
            if m["kind"] == "cut-cover"
            else ["what is said (salience)", "how it is said (pause, loudness, pitch)", "per-minute cap and minimum gap",
                  "headroom / legibility cap"]
        )  # fmt: skip
        cands_ = m.pop("cands", None) or [
            {"scale": 1.0, "score": round(1 - m["score"], 3)},
            {"scale": m["scale1"], "score": m["score"]},
        ]
        out.considered.append(
            {
                "subject": f"{m['kind']} at {m['out0']:.2f} s",
                "candidates": cands_,
                "criteria": crit,
                "scores": [x["score"] for x in cands_],
                "chosen": {"kind": m["kind"], "scale0": m["scale0"], "scale1": m["scale1"]},
                "reason": m["reason"],
                "rejected": [x for x in cands_ if abs(x["scale"] - m["scale1"]) > 1e-9],
                "confidence": round(min(1.0, 0.5 + m["score"] / 2), 3),
                "decision_id": m["id"],
            }
        )
    for d in dissolves:
        for key in ("_ord",):
            d.pop(key, None)
        out.considered.append(
            {
                "subject": f"dissolve at {d['out0']:.2f} s",
                "candidates": [{"scale": 1.0, "score": 0.0}, {"scale": 1.0, "score": round(d["score"], 3)}],
                "criteria": [
                    "the face jumps across the cut",
                    "no room for a static reframe",
                    "B-roll opaque part",
                    "review vetoes",
                ],
                "scores": [0.0, round(d["score"], 3)],
                "chosen": {"kind": "dissolve", "frames": d["frames"]},
                "reason": d["reason"],
                "rejected": [{"kind": "static reframe"}],
                "confidence": round(min(1.0, 0.5 + d["score"] / 2), 3),
                "decision_id": d["id"],
            }
        )
    out.moves = moves
    out.dissolves = dissolves
    return out


def reframe(m: dict, fr: dict, cap: float, head: float) -> None:
    """A reviewer's framing (edits.json moves ``centre`` / ``scale``) on a planned move, in place: a punch-in holds the
    new scale and centre, a push-in or Ken Burns ends on them (its start stays as planned). The scale is kept within
    1..``cap`` (the headroom cap the plan used) and the centre is clamped so the crop stays inside the picture."""
    m.pop("path", None)  # an explicit sampled path would override the reviewed scale and centre in the renderer
    s1 = min(max(1.0, float(fr.get("scale", m["scale1"]))), max(1.0, cap))
    c1 = fr.get("centre", m["centre"][1])
    c1 = clamp_centre((float(c1[0]), float(c1[1])), s1)
    if m["kind"] == "punch-in":
        m["scale0"] = m["scale1"] = _round(s1)
        m["centre"] = [[_round(c1[0]), _round(c1[1])], [_round(c1[0]), _round(c1[1])]]
    else:
        m["scale1"] = _round(max(s1, float(m["scale0"])))
        c0 = clamp_centre((float(m["centre"][0][0]), float(m["centre"][0][1])), float(m["scale0"]))
        m["centre"] = [[_round(c0[0]), _round(c0[1])], [_round(c1[0]), _round(c1[1])]]
    m["upscale"] = _round(max(float(m["scale0"]), float(m["scale1"])) / head)
    m["reason"] = f"{m['reason']}; framed in review"


# ------------------------------------------------------------------------------------------------ cut covers


def _face_jump(a: list[float] | None, b: list[float] | None) -> float:
    """How far the face moves across a cut, in pixels at 1080p (the largest of the eye-line position, the horizontal
    centre and the width change); 0 without a face on both sides."""
    if not a or not b:
        return 0.0
    (ax, ay), (bx, by) = _target(a), _target(b)
    return max(abs(ax - bx) * 1920, abs(ay - by) * 1080, abs(a[2] - b[2]) * 1920)


def _anchor(d: dict, p: dict, fps: float, rev_of, ms) -> None:  # noqa: ANN001
    """The R2 anchor of a dissolve: its kind and the Take time of the cut frame."""
    src = float(p["src0"])
    d["rush"] = str(p.get("rush", "main"))
    d["src0"] = _round(src)
    d["key"] = [d["kind"], d["rush"], ms(src)]
    d["rev"] = rev_of([d["kind"], d["frames"], d["f"]])
    d["_ord"] = [d["f0"]]


def _move_anchor(d: dict, p: dict, fps: float, ms) -> None:  # noqa: ANN001
    """Anchor a move or source-card fragment on the Take time of its first output frame."""
    src = float(p["src0"]) + (int(d["f0"]) - int(p["f0"])) / fps
    d["rush"] = str(p.get("rush", "main"))
    d["src0"] = _round(src)
    d["key"] = [d["kind"], d["rush"], ms(src)]


def _plan_covers(out, pieces, info, moves, fps, frames, S, cap, head):  # noqa: ANN001, ANN202, PLR0913
    """Cut covers, the quiet category (never animated, no SFX, not counted in ``max_per_min`` / ``min_gap_s``): at a
    jump cut the moves leave unchanged, where the face visibly jumps (``_face_jump``), a static reframe alternates the
    piece between wide and ``S.cover`` (centred on the face, no animation); where the room for that is missing, or the
    jump is small, a short dissolve (``DISSOLVE_FRAMES``); under ``SEE_PX`` the jump is invisible and stays as it is.
    Returns ``(static cover moves, dissolves, {piece: why a cut stays as it is})``."""
    n = len(pieces)
    total = max([frames, *(g.f1 for g in segments(moves))]) if frames else 0
    sc, _, _ = sample(segments(moves), total) if moves and total else ([1.0] * total, [], [])
    start = [sc[int(p["f0"])] if int(p["f0"]) < len(sc) else 1.0 for p in pieces]
    end = [sc[int(p["f1"]) - 1] if 0 < int(p["f1"]) <= len(sc) else 1.0 for p in pieces]
    fixed = {m["piece"] for m in moves}
    cov = min(S.cover, cap)
    static_ok = cov >= 1.0 + MIN_STEP - 1e-9
    covers: list[dict] = []
    dissolves: list[dict] = []
    seen: dict[int, str] = {}
    for k in range(1, n):
        i, prev = info[k], info[k - 1]
        screen_cut = i["kind"] == "screen" and prev["kind"] == "screen"
        if screen_cut:
            cfg = out.cfg
            if not cfg.get("cover_screen_cuts", True):
                continue
            if abs(start[k] - end[k - 1]) >= MIN_STEP - 1e-9:
                continue
            p = pieces[k]
            screen_cov = min(S.kb, cap)
            room = screen_cov >= 1.0 + MIN_STEP - 1e-9 and k not in fixed
            if room:
                centre = tuple((cfg.get("screen_centres") or {}).get(k, (0.5, 0.5)))
                why = f"screen reframe {screen_cov:.2f}x: alternates the framing across the edit cut"
                if int(p["f0"]) in {int(x) for x in cfg.get("cam_cuts") or []}:
                    why += f"; camera overlay pops to {CAM_POP_SCALE:.2f}x for {CAM_POP_S:.2f} s"
                m = _move(
                    "cut-cover",
                    k,
                    p,
                    int(p["f0"]),
                    int(p["f1"]),
                    screen_cov,
                    screen_cov,
                    centre,
                    centre,
                    "hold",
                    why,
                    1.0,
                    head,
                )
                m["cover"] = "screen-zoom"
                covers.append(m)
                fixed.add(k)
                start[k] = end[k] = screen_cov
                continue
            want = max(DISSOLVE_FRAMES, round(float(cfg.get("transition_s") or 0.0) * fps))
            side = max(1, min(want // 2, int(p["f1"]) - int(p["f0"]), int(pieces[k - 1]["f1"]) - int(pieces[k - 1]["f0"])))
            if side < 1:
                seen[k] = NO_COVER
                continue
            f, o = int(p["f0"]), float(p["out0"])
            total_frames = side * 2
            dissolves.append(
                {
                    "kind": "dissolve",
                    "piece": k,
                    "f": f,
                    "f0": f - side,
                    "f1": f + side,
                    "frames": total_frames,
                    "out0": _round(o - side / fps),
                    "out1": _round(o + side / fps),
                    "reason": f"{total_frames}-frame crossfade: no safe screen zoom fits within moves.max_upscale",
                    "score": 1.0,
                    "screen": True,
                }
            )
            continue
        if i["chapter"] or i["kind"] != "face" or prev["kind"] != "face":
            continue
        if abs(start[k] - end[k - 1]) >= MIN_STEP - 1e-9:
            continue  # the framing already changes across this cut
        delta = _face_jump(prev["edge1"], i["edge0"])
        forced = i["after"]  # a retake / filler / false start was cut here: covered whatever the jump
        if delta < SEE_PX and not forced:
            seen[k] = f"no visible jump (the face moves {delta:.0f} px at 1080p)"
            continue
        p = pieces[k]
        nxt_clash = k + 1 < n and k + 1 in fixed and abs(start[k + 1] - cov) < MIN_STEP - 1e-9
        room = static_ok and k not in fixed and not nxt_clash and abs(cov - end[k - 1]) >= MIN_STEP - 1e-9
        score = min(1.0, delta / (2 * STATIC_PX))
        if delta >= STATIC_PX and room:
            c = _centre(i["box"], cov)
            why = f"static reframe {cov:.2f}x: the face jumps {delta:.0f} px at the cut (1080p)" + (
                f"; a {forced} was cut here" if forced else ""
            )
            m = _move("cut-cover", k, p, int(p["f0"]), int(p["f1"]), cov, cov, c, c, "hold", why, score, head)
            m["cover"], m["jump_px"] = "static", round(delta, 1)
            covers.append(m)
            fixed.add(k)
            start[k] = end[k] = cov
            continue
        f = int(p["f0"])
        if int(p["f1"]) - f < 3 or int(pieces[k - 1]["f1"]) - int(pieces[k - 1]["f0"]) < 3:  # a run too short to mix
            seen[k] = NO_COVER
            continue
        why = f"{DISSOLVE_FRAMES}-frame dissolve: the face jumps {delta:.0f} px at the cut (1080p)" + (
            f"; a {forced} was cut here" if forced else ""
        )
        if delta >= STATIC_PX:
            why += ", no room for a static reframe next to the neighbouring framing"
        o = float(p["out0"])
        dissolves.append(
            {"kind": "dissolve", "piece": k, "f": f, "f0": f - 1, "f1": f + 1, "frames": DISSOLVE_FRAMES,
             "out0": _round(o - 1 / fps), "out1": _round(o + 1 / fps), "reason": why, "score": round(score, 3),
             "jump_px": round(delta, 1)}
        )  # fmt: skip
    return covers, dissolves, seen


# ------------------------------------------------------------------------------------------------ moments + reasons


def _moments(S_of: dict[int, dict], sal: dict[int, dict], pro: dict[int, dict]) -> list[dict]:
    """Every scored sentence as a moment: its salience, plus a delivery lift when it is already a candidate."""
    out = []
    for sid, s in S_of.items():
        r = sal.get(sid)
        if r is None:
            continue
        base = float(r.get("score") or 0.0)
        pr = pro.get(sid) or {}
        lift = float(pr.get("lift") or 0.0) if base >= SAL_FLOOR else 0.0
        out.append(
            {
                "sid": sid,
                "t0": float(s["t0"]),
                "t1": float(s["t1"]),
                "text": str(s.get("text") or ""),
                "score": round(min(1.0, base + LIFT_WEIGHT * lift), 3),
                "reason": str(r.get("reason") or "none"),
                "cues": [str(c) for c in r.get("cues") or []],
                "delivery": [str(c) for c in pr.get("cues") or []] if lift > 0 else [],
                "source": str(r.get("source") or "rules"),
            }
        )
    return sorted(out, key=lambda m: m["t0"])


def _quote(text: str, n: int = 6) -> str:
    """The first ``n`` words of a sentence for a reason, ``...`` when cut short."""
    w = text.split()
    s = " ".join(w[:n]).rstrip(",;:.!?-")
    return s + ("..." if len(w) > n else "")


def _norm(w: str) -> str:
    return re.sub(r"^[^\w]+|[^\w]+$", "", w.lower())


_BIG = {"hundred", "hundreds", "thousand", "thousands", "million", "millions", "billion", "billions", "dozen", "half",
        "twice", "double", "triple"}  # fmt: skip


def _figure(mo: dict, words: list[dict]) -> tuple[str, str]:
    """What a ``number`` sentence is about as said, with its noun: ``("number", "1.5 degrees")`` for a figure (the first
    digit cue, with the next word when that is another cue, a unit), ``("quantity", "decades")`` for a quantity word."""
    cues = [c.split(":", 1)[1].strip().lower() for c in mo["cues"] if c.startswith("number:")]
    if not cues:
        return "number", _quote(mo["text"], 3)
    pick = next((c for c in cues if any(ch.isdigit() for ch in c) or c in _BIG), cues[0])
    noun = "number" if any(ch.isdigit() for ch in pick) or pick in _BIG else "quantity"
    ws = [w for w in words if mo["t0"] - 1e-6 <= float(w["t0"]) < mo["t1"] + 1e-6]
    for j, w in enumerate(ws):
        said = _norm(str(w.get("w", "")))
        if said == pick or (pick.isdigit() and said.replace(",", "").startswith(pick) and said[0].isdigit()):
            if said != pick:
                pick = said  # '2,000' is one word for the speaker, two cues for the rules
            nxt = _norm(str(ws[j + 1].get("w", ""))) if j + 1 < len(ws) else ""
            if nxt and nxt != pick and nxt in cues:
                return noun, f"{pick} {nxt}"
            break
    return noun, pick


_LABEL = {
    "key_point": "a key point",
    "emphasis": "an emphasis line",
    "punchline": "the punchline",
    "turn": "a turn in the argument",
    "number": "a number",
    "none": "a point",
}


def _say(kind: str, mo: dict, words: list[dict], secs: float = 0.0, s1: float = 1.0, lim: float = 0.0) -> str:
    """The human reason of a move: what it is on, in the speaker's words, and the delivery that backs it."""
    q = _quote(mo["text"])
    label = _LABEL.get(mo["reason"], "a point")
    if mo["reason"] == "number":
        noun, n = _figure(mo, words)
        text = f"push-in before the {noun} '{n}'" if kind == "push-in" else f"{kind} on the {noun} '{n}'"
    elif kind == "push-in":
        text = f"push-in toward {label}: '{q}'"
    elif kind == "ken-burns":
        text = f"ken-burns on the screen during {label}: '{q}'"
    else:
        text = f"punch-in on {label}: '{q}'"
    if mo["delivery"]:
        text += f" ({', '.join(mo['delivery'])})"
    if kind == "push-in":
        text += f"; {(s1 - 1) * 100:.0f}% over {secs:.1f} s toward the face"
    elif kind == "ken-burns":
        text += f"; {(s1 - 1) * 100:.0f}% over {secs:.1f} s (text-legibility cap {lim:.2f}x)"
    return text


def opaque_ranges(covered: list) -> list[tuple[int, int, str]]:
    """B-roll spans ``[f0, f1, id(, fade_frames)]`` -> their opaque output frames ``[f0 + fade, f1 - fade)`` with the id
    (the crossfades show the A-roll; empty when the fades meet)."""
    out = []
    for c in covered:
        a, b, i = int(c[0]), int(c[1]), str(c[2])
        fade = int(c[3]) if len(c) > 3 else 0
        if b - fade > a + fade:
            out.append((a + fade, b - fade, i))
    return out


def split_around_cards(move: dict, opaque: list[tuple[int, int, str]], fps: float) -> list[dict]:
    """Return the portions of ``move`` outside opaque source-card ranges, preserving its sampled path exactly."""
    blocked = sorted(
        (max(int(move["f0"]), a), min(int(move["f1"]), b), i)
        for a, b, i in opaque
        if i.startswith("card:") and a < int(move["f1"]) and int(move["f0"]) < b
    )
    if not blocked:
        return [move]
    visible = []
    cursor = int(move["f0"])
    for a, b, _i in blocked:
        if cursor < a:
            visible.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < int(move["f1"]):
        visible.append((cursor, int(move["f1"])))
    source = move_segments([move])[0]
    parts = []
    ids = ", ".join(dict.fromkeys(i for _a, _b, i in blocked))
    for n, (a, b) in enumerate(visible):
        if b <= a:
            continue
        path = []
        for frame in range(a, b):
            scale, cx, cy = source.at(frame)
            path.append([frame, _round(scale), _round(cx), _round(cy)])
        part = dict(move)
        part.update(
            {
                "f0": a,
                "f1": b,
                "out0": _round(float(move["out0"]) + (a - int(move["f0"])) / fps),
                "out1": _round(float(move["out0"]) + (b - int(move["f0"])) / fps),
                "scale0": path[0][1],
                "scale1": path[-1][1],
                "centre": [path[0][2:], path[-1][2:]],
                **({"path": path, "ease": "linear"} if len(path) > 1 else {"ease": "hold"}),
                "reason": f"{move['reason']}; split around source card ({ids})",
                "_ord": [int(move["_ord"][0]), n],
            }
        )
        parts.append(part)
    return parts


def hidden_cut(opaque: list[tuple[int, int, str]], f: int) -> str | None:
    """The span hiding the cut into output frame ``f``: both frames ``f - 1`` and ``f`` in its opaque part, else None."""
    return next((i for a, b, i in opaque if a <= f - 1 and f < b), None)


def _record_uncovered(out: Plan, piece: dict, why: str, lo_p: float) -> None:
    """Record a jump cut left uncovered for a structural reason as a decision (no move, no id). A cut with nothing
    salient to land on is no longer a reason: cut covers handle those cuts (``_plan_covers``)."""
    out.considered.append(
        {
            "subject": f"jump cut at {float(piece['out0']):.2f} s",
            "candidates": [{"scale": 1.0, "score": 1.0}, {"scale": round(lo_p, 4), "score": 0.0}],
            "criteria": ["chapter start", "a face on both sides", "headroom for a punch-in", "review vetoes"],
            "scores": [1.0, 0.0],
            "chosen": None,
            "reason": f"jump cut left uncovered: {why}",
            "rejected": [{"kind": "punch-in"}],
            "confidence": 1.0,
            "decision_id": None,
        }
    )


def _move(kind, k, p, f0, f1, s0, s1, c0, c1, ease_, reason, score, head) -> dict:  # noqa: ANN001, PLR0913
    fps = (int(p["f1"]) - int(p["f0"])) / max(1e-9, float(p["out1"]) - float(p["out0"]))
    out0 = float(p["out0"]) + (f0 - int(p["f0"])) / fps if fps else float(p["out0"])
    out1 = float(p["out0"]) + (f1 - int(p["f0"])) / fps if fps else float(p["out1"])
    return {
        "kind": kind,
        "piece": k,
        "out0": _round(out0),
        "out1": _round(out1),
        "f0": int(f0),
        "f1": int(f1),
        "scale0": _round(s0),
        "scale1": _round(s1),
        "centre": [[_round(c0[0]), _round(c0[1])], [_round(c1[0]), _round(c1[1])]],
        "ease": ease_,
        "reason": reason,
        "score": round(float(score), 3),
        "upscale": _round(max(s0, s1) / head),
    }


def _skip(p: dict, kind: str, why: str, m: dict | None = None) -> dict:
    return {
        "subject": f"{kind} at {float(p['out0']):.2f} s",
        "candidates": [{"scale": 1.0, "score": 1.0}] + ([{"scale": m["scale1"], "score": m["score"]}] if m else []),
        "criteria": ["per-minute cap", "headroom / legibility cap", "framing change at the next cut"],
        "scores": [1.0] + ([m["score"]] if m else []),
        "chosen": None,
        "reason": f"no {kind}: {why}",
        "rejected": [{"kind": kind}],
        "confidence": 1.0,
        "decision_id": None,
    }


# ------------------------------------------------------------------------------------------------ rendering + gates


segments = move_segments  # the renderer's segments for a move list (rushes.render.camera)


def _jitter(values: list[float]) -> float:
    """Largest second difference over the largest first difference (0 for a still path); > JITTER_RATIO is stepped."""
    d = [b - a for a, b in zip(values, values[1:])]
    big = max((abs(x) for x in d), default=0.0)
    if big < 1e-9:
        return 0.0
    dd = [b - a for a, b in zip(d, d[1:])]
    return max((abs(x) for x in dd), default=0.0) / big


def _monotonic(values: list[float]) -> bool:
    d = [b - a for a, b in zip(values, values[1:])]
    return all(x >= -1e-12 for x in d) or all(x <= 1e-12 for x in d)


def gates(doc: dict) -> tuple[dict[str, bool], dict]:
    """qa gates on ``work/moves.json``: ``moves_smooth`` (per move the sampled scale and centre are monotonic and not
    stepped), ``moves_softness`` (effective upscale at most ``max_upscale``; any upscale above 1.0 is reported in
    ``info``), ``moves_jump_cuts`` (PF1: every jump cut that is not exempt changes the scale by ``MIN_STEP``)."""
    moves = doc.get("moves") or []
    head = float(doc.get("headroom") or 1.0)
    max_up = float(doc.get("max_upscale") or 1.0)
    jitter: dict[str, float] = {}
    smooth = True
    for m in moves:
        segs = segments([m])
        f0, f1 = min(g.f0 for g in segs), max(g.f1 for g in segs)
        sc, cx, cy = sample([Seg(g.f0 - f0, g.f1 - f0, g.s0, g.s1, g.c0, g.c1, g.ease) for g in segs], f1 - f0)
        j = max(_jitter(sc), _jitter(cx), _jitter(cy))
        ok = all(_monotonic(v) for v in (sc, cx, cy)) and j <= JITTER_RATIO
        if not ok:
            jitter[str(m.get("id"))] = round(j, 4)
            smooth = False
    # Screen captures use screen.max_zoom and their own resolution clamp. Camera softness remains governed by
    # moves.max_upscale; mixing the caps would make an intentional 4K UI crop fail the camera gate.
    camera_moves = [m for m in moves if m.get("kind") != "screen-reframe"]
    peak = max((max(g.s0, g.s1) for m in camera_moves for g in segments([m])), default=None)
    up = peak / head if peak is not None else 1.0  # the upscale a move adds; the fit's own is not a move's
    total = max([int(doc.get("frames") or 0), *(g.f1 for m in moves for g in segments([m]))])
    sc, _, _ = sample(segments(moves), total) if total else ([], [], [])
    drawn = {int(d["f"]) for d in doc.get("dissolves") or []}  # a dissolve cut counts only with its record behind it
    same = [
        c["f"]
        for c in doc.get("cuts") or []
        if c.get("exempt") is None
        and not (c.get("cover") == "dissolve" and c["f"] in drawn)
        and abs(sc[c["f"]] - sc[c["f"] - 1]) < MIN_STEP - 1e-9
    ]
    liars = [  # a cut recorded as invisible must be one: no cut with a visible face jump may hide behind that reason
        c["f"]
        for c in doc.get("cuts") or []
        if str(c.get("exempt") or "").startswith("no visible jump")
        and not float(c.get("jump_px", math.inf)) < SEE_PX  # no measurement is no proof
    ]
    drawn_card = {int(d["f"]) for d in (doc.get("_camoverlay") or {}).get("dissolves") or []}
    bare_card = [c["f"] for c in doc.get("cuts") or [] if c.get("card") and c["f"] not in drawn_card]  # card cut, no dissolve
    same = sorted({*same, *liars, *bare_card})
    g = {"moves_smooth": smooth, "moves_softness": up <= max_up + 1e-9, "moves_jump_cuts": not same}
    info = {
        "moves": {
            "count": len(moves),
            "screen_reframes": sum(m.get("kind") == "screen-reframe" for m in moves),
            "max_upscale": round(up, 4),
            "upscaled": up > 1.0 + 1e-9,
            "allowed_upscale": max_up,
            "jitter": jitter,
            "same_framing_cuts": same,
        }
    }
    return g, info


def notices(doc: dict) -> list[str]:
    """qa notices: an effective upscale above 1.0 (softer than the source) with its value, and planning warnings."""
    _g, info = gates(doc)
    out = [f"moves: {w}" for w in doc.get("warnings") or []]
    if info["moves"]["upscaled"]:
        out.append(f"moves: effective upscale {info['moves']['max_upscale']:.3f}x past the source resolution")
    return out
