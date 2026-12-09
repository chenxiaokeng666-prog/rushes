"""``rushes review-pack``: every reviewable decision of an edit with a stable id (review-loop.md, point 2).

The pack is ``work/draft/review.json`` (``rushes.review_pack/1``) plus ``review.md``, a readable summary. It lists the
kept pieces (``cut:``), the cut sentences (``removed:``), chapters (``chapter:``), caption cues (``caption:``), graphics
(``graphic:<kind>:``) and the other overlays (``overlay:<kind>:``), each with its source and output times. Feedback
refers to decisions by these ids, so they must not move when nothing about the decision changed.

Id scheme (``rushes.decision-id/1``): ``<kind>:<h>`` where ``h`` is the first 7 hex digits of SHA-256 over the canonical
JSON of the decision's *anchor*. Anchors are taken in take (source) time or from content, never from output time or
list position, so a changed piece shifts every later output time without changing any other id:

- cut: rush, source start and end (milliseconds);
- removed: the cut sentence's source span;
- chapter: its anchor sentence id and title;
- caption: the source word it starts on and its words (case-folded, punctuation dropped, so a re-flow or the capital
  after a cut does not count as a change);
- graphic: kind, template, parameters and the source word it starts on or before (its duration follows
  ``graphics.hold`` and is not part of the id);
- overlay: owner, kind, source start and end, box (3 decimals).

Two decisions with the same anchor (a true duplicate or a hash clash) keep the first id; later ones get ``-2``,
``-3`` ... in output order. The pack reads only files a run already wrote (``work/edl.json`` and whatever else is
there); it never runs a stage. ``rushes review`` (``out/review/``: filmstrips at each cut, the gate table) is a
different artifact for checking a finished master.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Callable

from .artifacts import read_artifact, write_artifact
from .contract import RushesError
from .timeline import Piece, from_dicts, output_fps, to_take

ID_SCHEME = "rushes.decision-id/1"
HASH_LEN = 7
KINDS = ("cuts", "removed", "chapters", "captions", "graphics", "overlays")
CAPTION_TOL = 0.005  # caption starts are word starts stored to the millisecond (s); snap within 5 ms
DRAFT_DIR = "draft"  # work/draft/: where the draft tier (R1) writes, and the pack's default home


def ms(t: float) -> int:
    """Seconds -> integer milliseconds. The rounding edge sits at x.4863 ms, not x.5: frame instants of 29.97 and
    59.94 fps land on exact half milliseconds, where float noise would otherwise round either way."""
    return math.floor(t * 1000 + 0.4863)


def decision_key(kind: str, anchor: tuple | list) -> str:
    """``<kind>:<first 7 hex digits of sha256(canonical JSON of anchor)>``."""
    blob = json.dumps(list(anchor), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return f"{kind}:{hashlib.sha256(blob.encode()).hexdigest()[:HASH_LEN]}"


def text_key(text: str) -> str:
    return " ".join(re.findall(r"\w+", str(text).casefold()))


class Anchors:
    """Output frames and times -> take time, for anchoring decisions that live in output time."""

    def __init__(self, pieces: list[Piece], fps: float, words: list[dict] | None = None):
        self.pieces, self.fps = pieces, float(fps)
        self.starts = sorted(float(w["t0"]) for w in words or [])

    def _piece_of_frame(self, f: int, end: bool) -> Piece | None:
        for p in self.pieces:
            if (p.f0 < f <= p.f1) if end else (p.f0 <= f < p.f1):
                return p
        return None

    def src_of_frame(self, f: int, end: bool = False) -> tuple[str, float] | None:
        """Take time of output frame ``f`` (``end``: the frame a span ends on belongs to the piece it closes). Integer
        frame offsets inside the piece, so the value is bit-identical while that piece is unchanged."""
        p = self._piece_of_frame(int(f), end)
        return None if p is None else (p.rush, p.src0 + (int(f) - p.f0) / self.fps)

    def at_frame(self, f: int, end: bool = False) -> tuple[str, int]:
        s = self.src_of_frame(f, end)
        return ("out", int(f)) if s is None else (s[0], ms(s[1]))

    def snap(self, src: tuple[str, float] | None, tol: float, t_out: float) -> tuple[str, int]:
        """The first source word starting at or after ``src - tol`` (its start, in ms); without words, or past the
        last word, the source time itself on a 100 ms grid."""
        if src is None:
            return ("out", ms(t_out))
        rush, t = src
        i = bisect.bisect_left(self.starts, t - tol)
        if i < len(self.starts):
            return (rush, ms(self.starts[i]))
        return (rush, 100 * math.floor(t * 10 + 0.4863))

    def at_word(self, t_out: float, tol: float = CAPTION_TOL) -> tuple[str, int]:
        """A caption start (a word start in output time) -> the source word it starts on."""
        s = to_take(self.pieces, t_out)
        if not self.starts:
            return ("out", ms(t_out)) if s is None else (self._rush_at(t_out), ms(s))
        return self.snap(None if s is None else (self._rush_at(t_out), s), tol, t_out)

    def at_graphic(self, f0: int) -> tuple[str, int]:
        """A graphic's first frame -> the source word it opens on or just before (half a frame of slack: the graphics
        stage rounds its start to the output frame grid)."""
        s = self.src_of_frame(f0)
        if not self.starts:
            return ("out", int(f0)) if s is None else (s[0], ms(s[1]))
        return self.snap(s, 0.5 / self.fps + 0.001, f0 / self.fps)

    def _rush_at(self, t_out: float) -> str:
        for p in self.pieces:
            if p.out0 - 1e-6 <= t_out <= p.out1 + 1e-6:
                return p.rush
        return "main"


def caption_cues(words_out: list[list], max_chars: int, lines: int) -> list[dict]:
    """The captions stage's cues (``t0``, ``t1`` in output time, ``text`` with one line per row) from the output-time
    words, chunked exactly as the stage does (the burned ASS of the word-highlight style has one event per word)."""
    from .stages.captions import chunk_words, cue_end, split_lines  # noqa: PLC0415

    chunks = chunk_words(words_out, int(max_chars), int(lines))
    return [
        {
            "t0": c[0][0],
            "t1": cue_end(chunks, i),
            "text": "\n".join(" ".join(x[2] for x in ln) for ln in split_lines(c, int(max_chars), int(lines))),
        }
        for i, c in enumerate(chunks)
    ]


def _dedupe(entries: list[dict]) -> None:
    seen: dict[str, int] = {}
    for e in entries:
        k = e["id"]
        seen[k] = seen.get(k, 0) + 1
        if seen[k] > 1:
            e["id"] = f"{k}-{seen[k]}"


def _r(x: float) -> float:
    return round(float(x), 6)


def pack(
    edl: dict,
    *,
    words: list[dict] | None = None,
    sentences: list[dict] | None = None,
    cues: list[dict] | None = None,
    placement: list[dict] | None = None,
    graphics: list[dict] | None = None,
    overlays: list[dict] | None = None,
) -> dict:
    """The review pack of one edit (pure: no file access). ``cues`` are caption cues in output time (``caption_cues``),
    ``placement`` the captions stage's placed boxes (``captions.json`` ``placement.cues``, one per cue), ``graphics``
    the ``graphics.json`` cues, ``overlays`` the registered overlays of other stages (each with ``owner``)."""
    fps = output_fps(edl)
    pieces = from_dicts(edl["pieces"], fps)
    an = Anchors(pieces, fps, words)
    S = {int(s["id"]): s for s in sentences or []}
    warnings: list[str] = []

    cuts = []
    for p, raw in zip(pieces, edl["pieces"]):
        sids = [int(x) for x in raw.get("sids") or []]
        e = {
            "id": decision_key("cut", (p.rush, ms(p.src0), ms(p.src1))),
            "rush": p.rush,
            "src0": _r(p.src0),
            "src1": _r(p.src1),
            "out0": _r(p.out0),
            "out1": _r(p.out1),
            "f0": p.f0,
            "f1": p.f1,
            "frames": p.frames,
            "sids": sids,
        }
        if S and sids:
            e["text"] = " ".join(str(S[s].get("text", "")) for s in sids if s in S)
        cuts.append(e)

    removed = []
    for sid in sorted(int(x) for x in edl.get("cut_sentences") or []):
        s = S.get(sid)
        if s is None:
            continue
        removed.append(
            {
                "id": decision_key("removed", (ms(float(s["t0"])), ms(float(s["t1"])))),
                "sid": sid,
                "src0": _r(s["t0"]),
                "src1": _r(s["t1"]),
                "text": str(s.get("text", "")),
            }
        )
    removed.sort(key=lambda e: (e["src0"], e["sid"]))

    chapters = [
        {
            "id": decision_key("chapter", (c.get("id"), str(c["title"]))),
            "t": _r(c["t"]),
            "title": str(c["title"]),
            "sid": c.get("id"),
        }
        for c in edl.get("chapters") or []
    ]
    chapters.sort(key=lambda e: e["t"])

    cues = list(cues or [])
    placed = list(placement or [])
    if placed and len(placed) != len(cues):
        warnings.append(f"caption placement has {len(placed)} boxes for {len(cues)} cues: placement left out")
        placed = []
    captions = []
    for i, c in enumerate(cues):
        rush, at = an.at_word(float(c["t0"]))
        e = {
            "id": decision_key("caption", (rush, at, text_key(c["text"]))),
            "t0": _r(c["t0"]),
            "t1": _r(c["t1"]),
            "src": at / 1000,
            "text": str(c["text"]),
        }
        if placed:
            e["placement"] = {k: placed[i][k] for k in ("baseline", "style", "box") if k in placed[i]}
        captions.append(e)
    captions.sort(key=lambda e: e["t0"])

    gfx = []
    for g in graphics or []:
        rush, at = an.at_graphic(int(g["f0"]))
        kind = str(g["kind"])
        gfx.append(
            {
                "id": decision_key(f"graphic:{kind}", (kind, str(g.get("template", "")), g.get("params") or {}, rush, at)),
                "kind": kind,
                "template": str(g.get("template", "")),
                "params": g.get("params") or {},
                "out0": _r(g["out0"]),
                "out1": _r(g["out1"]),
                "f0": int(g["f0"]),
                "f1": int(g["f1"]),
                "src": at / 1000,
                "box": g.get("box"),
                "ref": str(g.get("id", "")),
                "clip": g.get("clip"),
            }
        )
    gfx.sort(key=lambda e: (e["f0"], e["kind"], e["id"]))

    ovs = []
    for o in overlays or []:
        f0, f1 = round(float(o["out0"]) * fps), round(float(o["out1"]) * fps)
        a0, a1 = an.at_frame(f0), an.at_frame(f1, end=True)
        box = o.get("box") or {}
        b3 = [round(float(box.get(k, 0.0)), 3) for k in ("x", "y", "w", "h")]
        kind, owner = str(o.get("kind", "overlay")), str(o.get("owner", ""))
        ovs.append(
            {
                "id": decision_key(f"overlay:{kind}", (owner, kind, a0, a1, b3)),
                "kind": kind,
                "owner": owner,
                "out0": _r(o["out0"]),
                "out1": _r(o["out1"]),
                "src0": a0[1] / 1000,
                "src1": a1[1] / 1000,
                "box": box,
                "ref": str(o.get("id", "")),
            }
        )
    ovs.sort(key=lambda e: (e["out0"], e["owner"], e["id"]))

    out = {"cuts": cuts, "removed": removed, "chapters": chapters, "captions": captions, "graphics": gfx, "overlays": ovs}
    for entries in out.values():
        _dedupe(entries)
        for n, e in enumerate(entries, 1):
            e["n"] = n
    return {
        "id_scheme": ID_SCHEME,
        "out_fps": fps,
        "runtime": _r(edl.get("runtime") or (pieces[-1].out1 if pieces else 0.0)),
        "source_duration": _r(edl.get("source_duration") or 0.0),
        "counts": {k: len(v) for k, v in out.items()},
        **out,
        "warnings": warnings,
    }


# ------------------------------------------------------------------------------------------------ files
def _opt(work: Path, name: str, artifact: str, inputs: list[str], missing: list[str], why: str):  # noqa: ANN202
    p = work / f"{name}.json"
    if not p.exists():
        missing.append(f"work/{name}.json ({why})")
        return None
    inputs.append(f"work/{name}.json")
    return read_artifact(p, artifact)


def build(
    run: Path,
    dest: Path | None = None,
    *,
    max_chars: int = 32,
    lines: int = 1,
    live: Callable[[str], bool] | None = None,
) -> dict:
    """Read a run folder's work files, write ``<dest>/review.json`` and ``<dest>/review.md`` (``dest`` defaults to
    ``<run>/work/draft``) and return the pack with ``path`` and ``summary``. ``live(owner)`` filters overlay files the
    way the render does (a stage switched off in the profile). Needs ``work/edl.json``; everything else is optional
    and listed under ``missing`` when absent."""
    run = Path(run)
    work = run / "work"
    edl_path = work / "edl.json"
    if not edl_path.exists():
        raise RushesError(
            "usage",
            f"no edit to review: {edl_path} not found",
            fix="run the pipeline up to the cut first: rushes run <take> --to cut (or rushes draft <take>)",
            file=str(edl_path),
        )
    inputs, missing = ["work/edl.json"], []
    edl = read_artifact(edl_path, "edl")
    words = _opt(work, "words", "words", inputs, missing, "caption and graphic anchors use source time")
    sentences = _opt(work, "sentences", "sentences", inputs, missing, "no sentence text or removed sentences")
    wout = _opt(work, "words_out", "words_out", inputs, missing, "no caption cues")
    cap = _opt(work, "captions", "captions", inputs, missing, "no caption placement")
    gfx = _opt(work, "graphics", "graphics", inputs, missing, "no graphics")
    cues = caption_cues(wout, max_chars, lines) if wout is not None else None
    warnings: list[str] = []
    if cap is not None and cues is not None and int(cap.get("chunks", len(cues))) != len(cues):
        warnings.append(
            f"captions.json has {cap.get('chunks')} cues, the profile's captions.max_chars/lines give {len(cues)}: "
            "pass the profile the run used"
        )
    placement = ((cap or {}).get("placement") or {}).get("cues") or None
    ovs = []
    odir = work / "overlays"
    for f in sorted(odir.glob("*.json")) if odir.is_dir() else []:
        if f.stem == "graphics" or (live is not None and not live(f.stem)):
            continue  # graphics are listed from graphics.json, with their template and text
        inputs.append(f"work/overlays/{f.name}")
        ovs += [dict(o, owner=o.get("owner") or f.stem) for o in read_artifact(f, "overlays").get("overlays") or []]
    p = pack(
        edl,
        words=words,
        sentences=sentences,
        cues=cues,
        placement=placement if cues else None,
        graphics=(gfx or {}).get("cues") if gfx else None,
        overlays=ovs,
    )
    dest = Path(dest) if dest else work / DRAFT_DIR
    draft = sorted((work / DRAFT_DIR).glob("*.mp4")) if (work / DRAFT_DIR).is_dir() else []
    review_md = run / "out" / "review" / "review.md"
    p["warnings"] = warnings + p["warnings"]
    p["inputs"] = inputs
    p["missing"] = missing
    p["links"] = {
        "draft": str(draft[0].relative_to(run)) if draft else None,
        "review": str(review_md.relative_to(run)) if review_md.exists() else None,
    }
    dest.mkdir(parents=True, exist_ok=True)
    write_artifact(dest / "review.json", "review_pack", p)
    (dest / "review.md").write_text(markdown(p))
    return {**p, "path": str(dest / "review.json"), "summary": str(dest / "review.md")}


# ------------------------------------------------------------------------------------------------ summary
def _tc(t: float) -> str:
    m, s = divmod(max(0.0, float(t)), 60)
    return f"{int(m)}:{s:06.3f}"


def _cell(s: object, n: int = 70) -> str:
    t = str(s).replace("\n", " / ").replace("|", "\\|")
    return t if len(t) <= n else t[: n - 1] + "…"


def markdown(p: dict) -> str:
    """``review.md``: the decisions as tables, ids first, for a person or an agent reading the draft."""
    c = p["counts"]
    L = [
        "# Review pack",
        "",
        f"Runtime {_tc(p['runtime'])} at {p['out_fps']:g} fps. Decision ids ({p['id_scheme']}) stay the same across "
        "re-runs while the decision is unchanged; refer to them in feedback. `n` is only a position.",
        "",
        " · ".join(f"{k}: {v}" for k, v in c.items()),
        "",
    ]
    if p.get("links", {}).get("draft"):
        L += [f"Draft: `{p['links']['draft']}`", ""]
    if p.get("links", {}).get("review"):
        L += [f"Filmstrips at each cut and the gate table: `{p['links']['review']}` (`rushes review`)", ""]
    for w in p.get("warnings") or []:
        L.append(f"> warning: {w}")
    for m in p.get("missing") or []:
        L.append(f"> missing: {m}")
    if p.get("warnings") or p.get("missing"):
        L.append("")

    def table(title: str, head: list[str], rows: list[list]) -> None:
        if not rows:
            return
        L.extend([f"## {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)])
        L.extend("| " + " | ".join(_cell(x) for x in r) + " |" for r in rows)
        L.append("")

    table(
        "Cuts (kept pieces)",
        ["n", "id", "output", "source", "text"],
        [
            [
                e["n"],
                f"`{e['id']}`",
                f"{_tc(e['out0'])}-{_tc(e['out1'])}",
                f"{e['rush']} {_tc(e['src0'])}-{_tc(e['src1'])}",
                e.get("text", ""),
            ]
            for e in p["cuts"]
        ],
    )
    table(
        "Removed sentences",
        ["n", "id", "source", "text"],
        [[e["n"], f"`{e['id']}`", f"{_tc(e['src0'])}-{_tc(e['src1'])}", e["text"]] for e in p["removed"]],
    )
    table("Chapters", ["n", "id", "output", "title"], [[e["n"], f"`{e['id']}`", _tc(e["t"]), e["title"]] for e in p["chapters"]])
    table(
        "Graphics",
        ["n", "id", "output", "template", "text"],
        [
            [
                e["n"],
                f"`{e['id']}`",
                f"{_tc(e['out0'])}-{_tc(e['out1'])}",
                e["template"],
                " / ".join(str(v) for v in e["params"].values()),
            ]
            for e in p["graphics"]
        ],
    )
    table(
        "Overlays",
        ["n", "id", "output", "owner", "box"],
        [
            [
                e["n"],
                f"`{e['id']}`",
                f"{_tc(e['out0'])}-{_tc(e['out1'])}",
                e["owner"],
                ", ".join(f"{e['box'].get(k, 0):.2f}" for k in "xywh"),
            ]
            for e in p["overlays"]
        ],
    )
    table(
        "Captions",
        ["n", "id", "output", "text"],
        [[e["n"], f"`{e['id']}`", f"{_tc(e['t0'])}-{_tc(e['t1'])}", e["text"]] for e in p["captions"]],
    )
    return "\n".join(L).rstrip() + "\n"
