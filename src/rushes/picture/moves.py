"""Plan the camera moves on the base picture (DESIGN 10.10b; PF1 hide jump cuts). Pure: no files, no ffmpeg.

Three kinds, all on the output frame grid, rendered by ``rushes.render.camera``:

- **punch-in** (PF1): inside a chapter the framing alternates wide (1.00x) and tight at every jump cut (each boundary
  between two kept pieces), starting wide; chapter starts reset to wide. The tight scale is the style's larger one
  when the piece opens on an emphasis word or is a sentence start right after a cut retake / filler / false start,
  else the smaller; two tight pieces in a row never share a scale. Punch-ins are cut cover, bounded by the cut's own
  ``cut.max_cuts_per_min``, not by ``moves.max_per_min``.
- **push-in**: a slow eased push (``ease-in-out``) toward the face on a wide piece long enough for it, ending on the
  piece's last frame (it resets at the cut). Its end scale stays ``MIN_STEP`` below the next tight scale, so the cut
  after it still changes framing.
- **ken-burns**: the same slow push, centred, on screen pieces (a face track that shows no face), capped where
  on-screen text would go soft (``text_cap``, from OCR line heights); without that evidence only lossless moves
  (scale up to the headroom), so an equal-size screen gets none.

The subject is the piece's median face box (analyze track, main rush, Take time); the crop puts the eye line on the
upper third of the crop, clamped inside the picture. Without a face engine nothing is placed (no subject is known).
Push-ins and Ken Burns are accepted best first while every 60 s window holds at most ``max_per_min`` of them.

Headroom = source pixels per output pixel. Effective upscale = scale / headroom. ``over_headroom = "cap"`` limits the
scale to ``headroom x max_upscale``; ``"warn"`` keeps it (qa then fails above ``max_upscale``). Every move gets an R2
decision id ``move:<hash>`` over its Take-time anchor (``review_pack.assign_ids``).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from ..render.camera import Seg, clamp_centre, move_segments, sample

MIN_STEP = 0.04  # the smallest scale change that reads as a new framing at a jump cut
PUNCH_GAP = 0.02  # two punch-in scales differ by at least this
EYE_LINE = 0.4  # eyes sit this far down the face box
THIRD = 1 / 3  # where the eye line lands in the crop
JITTER_RATIO = 0.5  # largest second difference / largest first difference of a smooth path
WINDOW_S = 60.0
VETO_TOL = 0.0015  # a veto's take time (3 decimals in edits.json) matches the move starting within this
CUT_FLAGS = {"retake", "filler", "false_start", "fragment"}
# A short, neutral list of words speakers lean on; numbers and superlatives count too.
EMPHASIS = {
    "never", "always", "every", "only", "most", "least", "best", "worst", "key", "important", "really", "huge",
    "exactly", "must", "nothing", "everything", "all", "no", "first", "last", "why", "how", "actually", "secret",
    "zero", "one", "two", "three", "ten", "hundred", "thousand", "million", "billion",
}  # fmt: skip


@dataclass(frozen=True)
class Style:
    push: tuple[float, float]  # push-in end scale range
    push_dur: tuple[float, float]  # push-in length range, seconds (shorter pieces get no push)
    punch: tuple[float, float]  # the two punch-in scales (smaller, larger)
    kb: float  # Ken Burns end scale
    max_per_min: float  # push-ins + Ken Burns per 60 s window
    max_upscale: float  # effective upscale allowed past the headroom


STYLES: dict[str, Style] = {
    "subtle": Style(push=(1.03, 1.05), push_dur=(6.0, 12.0), punch=(1.08, 1.10), kb=1.04, max_per_min=3, max_upscale=1.10),
    "energetic": Style(push=(1.05, 1.08), push_dur=(4.0, 8.0), punch=(1.11, 1.15), kb=1.06, max_per_min=8, max_upscale=1.15),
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

    def doc(self) -> dict:
        """The body of ``work/moves.json`` (``rushes.moves/1``)."""
        c = self.cfg
        return {
            "style": self.style,
            "over_headroom": c.get("over_headroom", "cap"),
            "max_upscale": float(c.get("_max_upscale", 1.0)),
            "max_per_min": float(c.get("_max_per_min", 0.0)),
            "headroom": round(float(c.get("headroom", 1.0)), 6),
            "fps": self.fps,
            "frames": self.frames,
            "moves": self.moves,
            "cuts": self.cuts,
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


def _word_text(w: dict) -> str:
    return re.sub(r"[^\w]", "", str(w.get("w", "")).lower())


def _emphatic(text: str) -> bool:
    return bool(text) and (text in EMPHASIS or text.isdigit() or (len(text) > 4 and text.endswith("est")))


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
) -> Plan:
    """Plan the moves of one edit. ``cfg``: ``style``, ``max_per_min`` (0 = style), ``max_upscale`` (0 = style),
    ``over_headroom``, ``headroom`` and optionally ``text_cap`` (largest legible Ken Burns scale)."""
    from ..review_pack import assign_ids, ms, rev_of  # noqa: PLC0415 (ids follow R2's decision-id scheme)

    style = str(cfg.get("style", "subtle"))
    frames = int(pieces[-1]["f1"]) if pieces else 0
    out = Plan(style, dict(cfg), fps, frames)
    if style == "off" or not pieces:
        return out
    S = STYLES[style]
    per_min = float(cfg.get("max_per_min") or 0) or S.max_per_min
    max_up = float(cfg.get("max_upscale") or 0) or S.max_upscale
    out.cfg["_max_per_min"], out.cfg["_max_upscale"] = per_min, max_up
    # floored to the 6 decimals moves.json stores: the gate sees the same cap, and it never exceeds the true headroom
    head = math.floor(float(cfg.get("headroom") or 1.0) * 1e6) / 1e6
    out.cfg["headroom"] = head
    # floored to the artifact's 6 decimals: a stored (rounded) scale never lands above the cap
    cap = math.floor(head * max_up * 1e6) / 1e6 if cfg.get("over_headroom", "cap") == "cap" else math.inf
    if faces is None:
        out.warnings.append("no face track (no face engine): no subject is known, so no moves were placed")
        return out

    def capped(s: float) -> float:
        return min(s, cap)

    # the two punch-in scales after the headroom cap, kept apart; none when they cannot be told apart from wide
    lo_p, hi_p = capped(S.punch[0]), capped(S.punch[1])
    if hi_p - lo_p < PUNCH_GAP:
        lo_p = hi_p - PUNCH_GAP
    punch_ok = lo_p >= 1.0 + MIN_STEP - 1e-9
    if not punch_ok:
        out.warnings.append(f"no headroom for punch-ins (scale cap {cap:.3f}); jump cuts stay uncovered")

    vetoes = [(str(v["kind"]), float(v["t"])) for v in cfg.get("vetoes") or []]  # edits.json moves (review rejects)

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
        pw = [w for w in W if a - 1e-6 <= float(w["t0"]) < b]
        first = [_word_text(w) for w in pw[:3]]
        emph = next((t for t in first if _emphatic(t)), None)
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
        info.append({"k": k, "box": box, "frontal": frontal, "kind": kind, "emph": emph, "after": after,
                     "chapter": chapter, "words": pw})  # fmt: skip

    # PF1: framing per piece (1.0 wide, or a punch scale), and the jump cuts
    scale = [1.0] * len(pieces)
    last_tight = None
    for k, i in enumerate(info):
        if k == 0:
            continue
        prev = info[k - 1]
        exempt = None
        if i["chapter"]:
            exempt = "chapter start"
        elif i["kind"] != "face" or prev["kind"] != "face":
            exempt = "no face"
        elif not punch_ok:
            exempt = "no headroom"
        if exempt is None and scale[k - 1] == 1.0:
            score = (0.5 if i["after"] else 0.0) + (0.3 if i["emph"] else 0.0) + 0.2
            want = hi_p if score >= 0.5 else lo_p
            why = []
            if i["emph"]:
                why.append(f"emphasis '{i['emph']}'")
            if i["after"]:
                why.append(f"sentence start after a {i['after']} cut")
            alt = lo_p if want == hi_p else hi_p
            chosen = want if last_tight is None or abs(want - last_tight) > 1e-9 else alt
            if chosen != want:
                why.append(f"the previous punch-in was {last_tight:.2f}x")
            scale[k] = chosen
            last_tight = chosen
            i["punch"] = {
                "score": round(score, 3),
                "why": why or ["covers the jump cut"],
                "cands": [{"scale": round(lo_p, 4), "score": round(1 - score, 3)}, {"scale": round(hi_p, 4), "score": round(score, 3)}],
            }  # fmt: skip
        elif exempt is not None:
            scale[k] = 1.0
        out.cuts.append({"f": int(pieces[k]["f0"]), "out": _round(pieces[k]["out0"]), "exempt": None})
        if exempt is not None:
            _exempt(out, pieces[k], exempt, lo_p)

    # moves: punch-ins hold their scale over the piece
    moves: list[dict] = []
    for k, i in enumerate(info):
        p = pieces[k]
        if scale[k] > 1.0:
            c = _centre(i["box"], scale[k])
            pu = i["punch"]
            moves.append(
                _move(
                    "punch-in",
                    k,
                    p,
                    int(p["f0"]),
                    int(p["f1"]),
                    scale[k],
                    scale[k],
                    c,
                    c,
                    "hold",
                    f"{scale[k]:.2f}x punch-in at the jump cut: " + "; ".join(pu["why"]),
                    pu["score"],
                    head,
                )  # fmt: skip
            )
            i["cands"] = pu["cands"]

    # push-ins (face, wide) and Ken Burns (screen) as candidates, accepted best first under the per-minute cap
    text_cap = cfg.get("text_cap")
    cands = []
    for k, i in enumerate(info):
        p = pieces[k]
        dur = float(p["out1"]) - float(p["out0"])
        if scale[k] != 1.0 or dur < S.push_dur[0]:
            continue
        length = min(dur, S.push_dur[1])
        f1 = int(p["f1"])
        f0 = max(int(p["f0"]), f1 - round(length * fps))
        span = (dur - S.push_dur[0]) / max(1e-9, S.push_dur[1] - S.push_dur[0])
        if i["kind"] == "face":
            nxt = scale[k + 1] if k + 1 < len(pieces) and out_cut(out.cuts, pieces[k + 1]) is None else math.inf
            s1 = min(S.push[0] + (S.push[1] - S.push[0]) * min(1.0, span), nxt - MIN_STEP, capped(S.push[1]))
            if s1 < S.push[0] - 1e-9:
                out.considered.append(_skip(p, "push-in", f"no room for a push-in (scale cap {min(cap, nxt - MIN_STEP):.3f})"))
                continue
            emph = any(_emphatic(_word_text(w)) for w in i["words"])
            score = 0.5 * min(1.0, dur / S.push_dur[1]) + (0.3 if emph else 0.0) + 0.2 * i["frontal"]
            c0, c1 = _centre(i["box"], 1.0), _centre(i["box"], s1)
            why = f"{(s1 - 1) * 100:.0f}% push-in over {(f1 - f0) / fps:.1f} s toward the face" + (
                " during a key line" if emph else ""
            )
            cands.append(_move("push-in", k, p, f0, f1, 1.0, s1, c0, c1, "ease-in-out", why, score, head))
        else:
            # no OCR line heights known: lossless only (a 4K or 1440p screen still moves; an equal-size one does not)
            legible = float(text_cap) if text_cap else max(1.0, head)
            lim = min(S.kb, legible, capped(S.kb))
            if lim < 1.01:
                out.considered.append(_skip(p, "ken-burns", f"text would go soft (cap {lim:.3f})"))
                continue
            s1 = 1.0 + (lim - 1.0) * max(0.5, min(1.0, span))
            why = f"{(s1 - 1) * 100:.0f}% Ken Burns on the screen over {(f1 - f0) / fps:.1f} s (text-legibility cap {lim:.2f}x)"
            cands.append(
                _move("ken-burns", k, p, f0, f1, 1.0, s1, (0.5, 0.5), (0.5, 0.5), "ease-in-out", why, 0.5 * span + 0.3, head)
            )
    taken: list[float] = []
    for m in sorted(cands, key=lambda m: (-m["score"], m["f0"])):
        t = m["out0"]
        trial = sorted([*taken, t])
        if all(sum(a <= b < a + WINDOW_S for b in trial) <= per_min for a in trial):
            taken = trial
            moves.append(m)
        else:
            out.considered.append(_skip(pieces[m["piece"]], m["kind"], f"over moves.max_per_min ({per_min:g} per minute)", m))

    moves.sort(key=lambda m: m["f0"])
    for m in moves:  # R2 keys: the move kind and its Take-time start
        p = pieces[m["piece"]]
        src = float(p["src0"]) + (m["f0"] - int(p["f0"])) / fps
        m["rush"] = str(p.get("rush", "main"))
        m["src0"] = _round(src)
        m["key"] = [m["kind"], m["rush"], ms(src)]
        m["_ord"] = [m["f0"]]
    # Review vetoes and covered ranges come off after selection, so alternation, end scales and per-minute slots stay
    # as planned. Split source-card crossings receive deterministic ids below.
    # B-roll spans (work/broll.json) hide the A-roll only in their opaque part, inside the crossfades
    # (``cfg["covered"]``: ``[f0, f1, id, fade_frames]`` output frames). Source cards also own their opaque interval:
    # a crossing move is split around it, so no camera transform keeps running beneath the card.
    opaque = opaque_ranges(cfg.get("covered") or [])
    kept = []
    for m in moves:
        under = next((i for a, b, i in opaque if not i.startswith("card:") and a < m["f0"] and m["f1"] < b), None)
        if under is not None:
            out.considered.append(_skip(pieces[m["piece"]], m["kind"], f"under a B-roll span ({under})"))
            continue
        parts = split_around_cards(m, opaque, fps)
        if not parts:
            card = next((i for a, b, i in opaque if i.startswith("card:") and a < m["f1"] and m["f0"] < b), "card")
            out.considered.append(_skip(pieces[m["piece"]], m["kind"], f"under a source card ({card})"))
            continue
        for part in parts:
            if not vetoed(part["kind"], part["src0"]):
                kept.append(part)
                continue
            p = pieces[part["piece"]]
            out.considered.append(_skip(p, part["kind"], "vetoed in review"))
            if part["kind"] == "punch-in":  # both sides of a vetoed punch-in show wide
                _exempt(out, p, "vetoed in review", lo_p)
                if part["piece"] + 1 < len(pieces):
                    _exempt(out, pieces[part["piece"] + 1], "after a vetoed punch-in", lo_p)
    moves = kept
    for m in moves:
        m["rev"] = rev_of([m["scale0"], m["scale1"], m["ease"], m["f1"] - m["f0"], m["centre"], m.get("path")])
    assign_ids(moves, lambda m: "move")
    starts = {int(m["f0"]) for m in moves if m["kind"] == "punch-in"}
    for p in pieces:  # a jump cut the B-roll hides (both its frames opaque) is never seen; a kept punch-in covers its own
        hid = hidden_cut(opaque, int(p["f0"]))
        if hid is not None and int(p["f0"]) not in starts:
            owner = "source card" if hid.startswith("card:") else "B-roll span"
            _exempt(out, p, f"hidden under a {owner} ({hid})", lo_p)
    for m in moves:
        m.pop("_ord", None)
        crit = (
            ["covers the jump cut", "emphasis word at the start", "sentence start after a retake/filler cut",
             "differs from the previous punch-in", "within the headroom cap"]
            if m["kind"] == "punch-in"
            else ["piece length", "emphasis in the piece", "frontal face share", "per-minute cap", "headroom / legibility cap"]
        )  # fmt: skip
        i = info[m["piece"]]
        cands_ = i.get("cands") or [
            {"scale": 1.0, "score": round(1 - m["score"], 3)},
            {"scale": m["scale1"], "score": m["score"]},
        ]
        out.considered.append(
            {
                "subject": f"{m['kind']} at {m['out0']:.2f} s",
                "candidates": cands_,
                "criteria": crit,
                "scores": [c["score"] for c in cands_],
                "chosen": {"kind": m["kind"], "scale0": m["scale0"], "scale1": m["scale1"]},
                "reason": m["reason"],
                "rejected": [c for c in cands_ if abs(c["scale"] - m["scale1"]) > 1e-9],
                "confidence": round(min(1.0, 0.5 + m["score"] / 2), 3),
                "decision_id": m["id"],
            }
        )
    out.moves = moves
    return out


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


def _exempt(out: Plan, piece: dict, why: str, lo_p: float) -> None:
    """Mark the jump cut into ``piece`` uncovered (once, the first reason kept) and record it as a decision: a cut
    left uncovered is a decision too (no move, no id)."""
    for c in out.cuts:
        if c["f"] == int(piece["f0"]) and c["exempt"] is None:
            c["exempt"] = why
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


def out_cut(cuts: list[dict], piece: dict) -> str | None:
    """The exemption of the jump cut into ``piece`` (None: a covered cut, or no cut recorded)."""
    for c in cuts:
        if c["f"] == int(piece["f0"]):
            return c["exempt"]
    return None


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
    peak = max((max(g.s0, g.s1) for m in moves for g in segments([m])), default=None)
    up = peak / head if peak is not None else 1.0  # the upscale a move adds; the fit's own is not a move's
    total = max([int(doc.get("frames") or 0), *(g.f1 for m in moves for g in segments([m]))])
    sc, _, _ = sample(segments(moves), total) if total else ([], [], [])
    same = [
        c["f"] for c in doc.get("cuts") or [] if c.get("exempt") is None and abs(sc[c["f"]] - sc[c["f"] - 1]) < MIN_STEP - 1e-9
    ]
    g = {"moves_smooth": smooth, "moves_softness": up <= max_up + 1e-9, "moves_jump_cuts": not same}
    info = {
        "moves": {
            "count": len(moves),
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
