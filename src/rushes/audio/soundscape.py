"""The soundscape (DESIGN North Star; PLAN v0.3 SC1-SC5): a music bed by section, an ambience bed under the whole
voice, subtle SFX on picture events, every asset licence-checked, every choice a reviewable decision.

Assets come from the bundled starter pack (``soundpack``, CC0, project-made) and the user's library folder
(``sound.library``). Every asset needs a ``<stem>.licence.json`` next to it (``licence``, ``source``, ``author``,
``title``, ``kind``: music / ambience / sfx; music may add ``mood``, ``bpm``, ``beat0``). Accepted: CC0, public domain,
or an explicit licence with its ``terms``; anything non-commercial (``NC``) is refused. A plugin-made track
(``source = "plugin:<id>"``, e.g. an AI music generator) is refused unless ``<id>`` is in ``plugins.allow``.

Pure functions over numpy arrays and plain records; the audio and sfx stages do the file and event work.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal

from .dsp import STEP_S, ballistics, ctrl, integrated_loudness, momentary, rms_env_db, step_of, to_samples, undb

SPEECH_PAD = 0.1  # s: chain.SPEECH_PAD, how far speech activity widens each word (chain imports this module's users)

AUDIO_EXT = (".wav", ".flac", ".ogg", ".mp3", ".aif", ".aiff")
FREE = {"cc0", "cc0-1.0", "pd", "public-domain", "public domain", "pddl-1.0", "unlicense"}
KINDS = ("music", "ambience", "sfx")
MOODS = ("calm", "warm", "upbeat", "focus")
_NEAR = {"calm": {"warm", "focus"}, "warm": {"calm", "upbeat"}, "upbeat": {"warm"}, "focus": {"calm"}}
# section -> (preferred mood when sound.music_mood = "auto", tempo range in bpm)
SECTION_WANT = {"intro": ("upbeat", (95.0, 125.0)), "body": ("calm", (60.0, 95.0)), "outro": ("warm", (70.0, 100.0))}
CONTINUITY = 1.0  # score bonus for keeping the body's track in the intro / outro
NONE_SCORE = 0.25  # "none" is always a candidate; it wins only when no track fits at all
MIN_GAP = 0.5  # s: a section change needs a word gap at least this long
XFADE_MAX = 2.0  # s: the longest crossfade between section tracks
WORD_CLEAR = 0.05  # s: fades keep this far from a word
LOOKAHEAD_TAU = 4.0  # the duck starts this many attack time constants before a word: fully down when it starts
ROOMTONE_MAX_GAIN = 12.0  # dB: the most the take's own room tone may be raised to the ambience level
ROOMTONE_MIN_POOL = 1.0  # s: less unique room tone than this loops with an audible cycle: the pack's air instead
AMBIENCE_DUCK_DB = 24.0  # fully under speech; the top of the documented normal voice-to-bed margin

SFX_STYLES = {
    "subtle": {
        "cap": 4,
        "under_db": 16.0,
        "kinds": {"graphic": "whoosh-soft", "transition": "swish-soft", "punch-in": "click-soft"},
    },
    "energetic": {
        "cap": 8,
        "under_db": 11.0,
        "kinds": {
            "graphic": "whoosh-soft",
            "transition": "swish-soft",
            "punch-in": "click-soft",
            "push-in": "whoosh-low",
            "ken-burns": "whoosh-low",
        },
    },
}
PRIORITY = {"graphic": 0, "transition": 1, "punch-in": 2, "push-in": 3, "ken-burns": 3}
SFX_SPACING = 1.5  # s: two SFX never closer than this
WINDOW_S = 60.0


# ------------------------------------------------------------------------------------------------ assets and licences
@dataclass
class Asset:
    id: str
    path: Path
    kind: str
    origin: str  # pack / library / path
    meta: dict = field(default_factory=dict)
    problem: str | None = None  # why it may not be used (None: licensed)

    @property
    def licensed(self) -> bool:
        return self.problem is None

    @property
    def mood(self) -> str | None:
        m = self.meta.get("mood")
        return str(m) if m else None

    @property
    def bpm(self) -> float | None:
        b = self.meta.get("bpm")
        return float(b) if isinstance(b, (int, float)) and b > 0 else None

    def sha256(self) -> str:
        h = hashlib.sha256()
        with open(self.path, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        return h.hexdigest()

    def record(self) -> dict:
        """The provenance record (work/audio.json, work/sfx.json, qa.json)."""
        m = self.meta
        rec = {
            "id": self.id,
            "kind": self.kind,
            "origin": self.origin,
            "file": self.path.name,
            "sha256": self.sha256() if self.path.exists() else None,
            "licence": m.get("licence"),
            "source": m.get("source"),
            "author": m.get("author"),
            "title": m.get("title"),
            "licensed": self.licensed,
        }
        if m.get("terms"):
            rec["terms"] = str(m["terms"])
        if self.problem:
            rec["problem"] = self.problem
        return rec


def licence_file(audio: Path) -> Path:
    return audio.with_name(audio.stem + ".licence.json")


def licence_problem(meta: dict | None, allowed_plugins: set[str] | frozenset[str] = frozenset()) -> str | None:
    """None when ``meta`` (a licence file) allows use in a published video; else why not."""
    if meta is None:
        return "no licence file"
    lic = str(meta.get("licence") or "").strip()
    if not lic:
        return "the licence file names no licence"
    if not str(meta.get("source") or "").strip():
        return "the licence file names no source"
    low = lic.lower()
    if "nc" in low.replace("-", " ").split() or "noncommercial" in low.replace("-", "").replace(" ", ""):
        return f"{lic} is non-commercial"
    src = str(meta.get("source"))
    if src.startswith("plugin:"):
        pid = src.removeprefix("plugin:").strip()
        if pid not in allowed_plugins:
            return f"made by plugin {pid!r}, which plugins.allow does not list"
        if not meta.get("terms"):
            return f"made by plugin {pid!r} without its terms"
    if low not in FREE and not str(meta.get("terms") or "").strip():
        return f"{lic} without its terms (CC0 or public domain, or add the licence's terms)"
    return None


def read_asset(
    path: Path, origin: str, allowed_plugins: set[str] | frozenset[str] = frozenset(), kind: str | None = None
) -> Asset:
    path = Path(path)
    lf = licence_file(path)
    meta: dict | None = None
    problem = None
    if lf.exists():
        try:
            meta = json.loads(lf.read_text())
            if not isinstance(meta, dict):
                meta, problem = None, f"{lf.name} is not a JSON object"
        except ValueError as e:
            problem = f"{lf.name} is not valid JSON ({e})"
    problem = problem or licence_problem(meta, allowed_plugins)
    want = str((meta or {}).get("sha256") or "")
    if not problem and want and Asset("", path, "music", origin).sha256() != want.lower():
        problem = (
            f"{path.name} does not match the sha256 in {lf.name}: the file changed after its licence was recorded "
            "(re-check the licence and update sha256, or restore the file)"
        )
    meta = meta or {}
    k = kind or str(meta.get("kind") or "music")
    return Asset(str(meta.get("id") or slug(path.stem)), path, k if k in KINDS else "music", origin, meta, problem)


def slug(s: str) -> str:
    out = "".join(c if c.isalnum() or c in "._-" else "-" for c in s.lower()).strip("-.")
    return out or "track"


def scan(folder: Path | None, origin: str, allowed_plugins: set[str] | frozenset[str] = frozenset()) -> list[Asset]:
    if folder is None or not Path(folder).is_dir():
        return []
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in AUDIO_EXT and p.is_file())
    return [read_asset(p, origin, allowed_plugins) for p in files]


def catalogue(pack: Path, library: Path | None, allowed_plugins: set[str] | frozenset[str] = frozenset()) -> list[Asset]:
    """The library's assets, then the pack's (a library id shadows a pack id)."""
    lib = scan(library, "library", allowed_plugins)
    ids = {a.id for a in lib}
    return lib + [a for a in scan(pack, "pack", allowed_plugins) if a.id not in ids]


# ------------------------------------------------------------------------------------------------ sections
Words = list[tuple[float, float]]


def word_gaps(words: Words, runtime: float) -> list[tuple[float, float]]:
    """The silences of the edit in output time: before the first word, between words, after the last."""
    ws = sorted((float(a), float(b)) for a, b in words)
    if not ws:
        return [(0.0, runtime)]
    out = [(0.0, ws[0][0])]
    end = ws[0][1]
    for a, b in ws[1:]:
        if a > end:
            out.append((end, a))
        end = max(end, b)
    out.append((end, max(end, runtime)))
    return [(a, b) for a, b in out if b > a]


def _gap_near(gaps: list[tuple[float, float]], target: float, lo: float, hi: float) -> tuple[float, float] | None:
    inner = [g for g in gaps[1:-1] if g[1] - g[0] >= MIN_GAP and lo <= (g[0] + g[1]) / 2 <= hi]
    return min(inner, key=lambda g: (abs((g[0] + g[1]) / 2 - target), g[0])) if inner else None


def crossfade_in(gap: tuple[float, float]) -> tuple[float, float]:
    """The crossfade inside a word gap: centred, at most XFADE_MAX, WORD_CLEAR from both words."""
    a, b = gap[0] + WORD_CLEAR, gap[1] - WORD_CLEAR
    ln = min(XFADE_MAX, b - a)
    c = (a + b) / 2
    return (round(c - ln / 2, 4), round(c + ln / 2, 4))


def sections(
    runtime: float, words: Words, chapters: list[float] | None = None, split: bool = True, max_end: float | None = None
) -> list[dict]:
    """intro / body / outro in output time, split at word gaps (``fade``: the crossfade into the section). One body
    section under 60 s, without words or with ``split`` off. The intro ends at the first chapter inside 5-30 s (else
    near 12 s), the outro starts near the last 15 s; a boundary without a word gap of MIN_GAP nearby is dropped.
    ``max_end``: the intro and the outro last at most this long (bookends)."""
    if not split or runtime < 60 or not words:
        return [{"name": "body", "t0": 0.0, "t1": round(runtime, 4)}]
    gaps = word_gaps(words, runtime)
    ch = [c for c in sorted(chapters or []) if 5.0 <= c <= 30.0]
    t_in = ch[0] if ch else 12.0
    cap = float(max_end) if max_end else 35.0
    edge = min(4.0, cap / 4) if max_end else 4.0  # a short bookend cap still leaves a window to end the intro in
    g_in = _gap_near(gaps, min(t_in, cap), edge, min(35.0, cap))
    t_out = max(runtime - 15.0, runtime - cap)
    lo_out = max(runtime - 30.0, runtime - cap, (g_in[1] if g_in else 0.0) + 20.0)
    g_out = _gap_near(gaps, t_out, lo_out, runtime - (min(6.0, cap / 4) if max_end else 6.0))
    out: list[dict] = []
    t = 0.0
    if g_in:
        x = crossfade_in(g_in)
        out.append({"name": "intro", "t0": 0.0, "t1": round((x[0] + x[1]) / 2, 4)})
        t = out[-1]["t1"]
        body_fade = x
    else:
        body_fade = None
    if g_out:
        y = crossfade_in(g_out)
        m = round((y[0] + y[1]) / 2, 4)
        out.append({"name": "body", "t0": t, "t1": m, **({"fade": list(body_fade)} if body_fade else {})})
        out.append({"name": "outro", "t0": m, "t1": round(runtime, 4), "fade": list(y)})
    else:
        out.append({"name": "body", "t0": t, "t1": round(runtime, 4), **({"fade": list(body_fade)} if body_fade else {})})
    return out


# ------------------------------------------------------------------------------------------------ choosing tracks
def score(a: Asset, mood: str | None, tempo: tuple[float, float]) -> float:
    s = 0.0
    if mood and a.mood:
        s += 1.0 if a.mood == mood else 0.5 if a.mood in _NEAR.get(mood, set()) else 0.0
    bpm = a.bpm
    if bpm is None:
        s += 0.5
    else:
        lo, hi = tempo
        d = 0.0 if lo <= bpm <= hi else min(abs(bpm - lo), abs(bpm - hi))
        s += max(0.0, 1.0 - d / 30.0)
    return round(s, 3)


def choose(
    tracks: list[Asset], secs: list[dict], mood: str = "auto", forced: str | None = None, where: str = "all"
) -> list[dict]:
    """One decision per section: candidates (every licensed music track and "none") with scores, the choice, why.
    The body is chosen first; the intro and outro get a continuity bonus toward the body's track. ``forced``: a track
    id for every section (``sound.music``), used even when unlicensed (the qa gate then refuses the master).
    ``where = "bookends"``: the body gets none (music under the intro and outro only; an edit with no intro or outro
    gets none at all)."""
    music = [a for a in tracks if a.kind == "music"]
    by_id = {a.id: a for a in music}
    order = sorted(range(len(secs)), key=lambda i: secs[i]["name"] != "body")
    picks: dict[int, dict] = {}
    body_id = None
    for i in order:
        s = secs[i]
        want, tempo = SECTION_WANT[s["name"]]
        m = want if mood == "auto" else mood
        if mood == "auto" and s["name"] == "body":
            m = "calm"
        cands = []
        for a in music:
            if not a.licensed and a.id != forced:
                continue
            sc = score(a, m, tempo) + (CONTINUITY if body_id and a.id == body_id and s["name"] != "body" else 0.0)
            cands.append({"id": a.id, "score": round(sc, 3), "mood": a.mood, "bpm": a.bpm})
        cands.sort(key=lambda c: (-c["score"], c["id"]))
        cands.append({"id": "none", "score": NONE_SCORE, "mood": None, "bpm": None})
        if where == "bookends" and s["name"] == "body":
            chosen = None
            why = "sound.music_where = bookends: no music under the body" + (
                "" if len(secs) > 1 else " (no intro or outro: under 60 s or no word gap to end them in)"
            )
            conf = 1.0
        elif forced:
            chosen = forced if forced in by_id else None
            why = f"sound.music = {forced!r}" if chosen else f"sound.music = {forced!r} is not in the library or the pack"
            conf = 1.0
        else:
            best = max(cands, key=lambda c: (c["score"], c["id"] != "none"))
            chosen = None if best["id"] == "none" else best["id"]
            rest = [c["score"] for c in cands if c is not best]
            margin = best["score"] - (max(rest) if rest else 0.0)
            conf = round(float(np.clip(0.5 + margin / 2, 0.0, 1.0)), 2)
            if chosen is None:
                why = "no licensed track fits (none is always allowed)"
            else:
                a = by_id[chosen]
                bits = [f"mood {a.mood or '?'} for a {m} {s['name']}", f"{a.bpm:g} bpm" if a.bpm else "tempo unknown"]
                if body_id == chosen and s["name"] != "body":
                    bits.append("same track as the body")
                why = ", ".join(bits)
        picks[i] = {
            "section": s["name"],
            "t0": s["t0"],
            "t1": s["t1"],
            "mood": m,
            "chosen": chosen,
            "candidates": cands,
            "reason": why,
            "confidence": conf,
            "key": ["music", s["name"]],
            **({"fade": list(s["fade"])} if s.get("fade") else {}),
        }
        if s["name"] == "body":
            body_id = chosen
    return [picks[i] for i in range(len(secs))]


# ------------------------------------------------------------------------------------------------ beats
def beat_grid(y: np.ndarray, sr: int, lo_bpm: float = 60.0, hi_bpm: float = 180.0) -> tuple[float, float] | None:
    """(bpm, first beat in s) by a small onset tracker: spectral-flux onset envelope, autocorrelation tempo (parabolic
    peak), comb phase. None when nothing periodic is found."""
    x = y.mean(1) if y.ndim > 1 else y
    hop = 512
    if len(x) < sr * 4:
        return None
    _, _, z = signal.stft(x, sr, nperseg=2048, noverlap=2048 - hop, boundary=None, padded=False)
    mag = np.log1p(100 * np.abs(z))
    flux = np.maximum(0.0, np.diff(mag, axis=1)).sum(0)
    flux = flux - np.convolve(flux, np.ones(16) / 16, mode="same")
    flux = np.maximum(flux, 0)
    if not flux.any():
        return None
    fr = sr / hop
    lags = np.arange(int(fr * 60 / hi_bpm), int(fr * 60 / lo_bpm) + 2)
    ac = np.array([float(np.dot(flux[:-k], flux[k:])) for k in lags])
    if ac.max() <= 0:
        return None
    j = int(np.argmax(ac))
    if 0 < j < len(ac) - 1:
        a, b, c = ac[j - 1], ac[j], ac[j + 1]
        d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    else:
        d = 0.0
    period = lags[j] + float(np.clip(d, -0.5, 0.5))
    n = len(flux)
    best, phase = -1.0, 0.0
    for p in np.arange(0, period, 0.25):
        idx = np.round(p + period * np.arange(int((n - p) / period))).astype(int)
        idx = idx[idx < n]
        v = float(flux[idx].sum())
        if v > best:
            best, phase = v, p
    # the envelope's frame k covers samples around (k + 1) * hop + 1024 (diff + window centre)
    t0 = ((phase + 1) * hop + 1024 - hop) / sr
    bp = 60 * fr / period
    return round(bp, 3), round(t0 % (60 / bp), 4)


def beats_of(a: Asset, y: np.ndarray, sr: int) -> tuple[float, float, str] | None:
    """(bpm, beat0, where from): the licence file's grid, else the tracker."""
    if a.bpm:
        return a.bpm, float(a.meta.get("beat0", 0.0) or 0.0), "licence file"
    g = beat_grid(y, sr)
    return (g[0], g[1], "beat tracker") if g else None


# ------------------------------------------------------------------------------------------------ beds
def lookahead(act: np.ndarray, blocks: int) -> np.ndarray:
    """``act`` widened ``blocks`` earlier: true wherever activity starts within the next ``blocks``."""
    act = np.asarray(act, bool)
    if blocks <= 0 or not act.any():
        return act.copy()
    c = np.concatenate([np.cumsum(act[::-1])[::-1], [0]])
    idx = np.arange(len(act))
    return (c[idx] - c[np.minimum(idx + blocks + 1, len(act))]) > 0


def duck_env(act: np.ndarray, duck_db: float, attack: float, release: float, hold_blocks: int) -> np.ndarray:
    """The music duck (dB per control block): held through short gaps (``hold_blocks``), started ``LOOKAHEAD_TAU``
    attack constants early, so the bed is down when a word starts and does not swell in a breath."""
    from .chain import hold_gaps  # noqa: PLC0415 - chain imports this module's users, not the other way round

    held = hold_gaps(act, hold_blocks)
    k = round(LOOKAHEAD_TAU * attack / STEP_S)
    g = np.where(lookahead(held, k), -float(duck_db), 0.0)
    if not len(g):
        return g
    warm = np.full(k + 1, g[0])  # an edit that opens on speech starts ducked
    return ballistics(np.concatenate([warm, g]), STEP_S, attack, release)[k + 1 :]


LOOP_XFADE = 0.1  # s: equal-power crossfade at the loop seam of a track not made to loop (library, path)


def seam_cycle(y: np.ndarray, sr: int, xfade: float = LOOP_XFADE) -> np.ndarray:
    """One loop cycle of a track not made to loop: its last ``xfade`` seconds crossfade (equal power) into its
    first, so the cycle (``len(y) - xfade`` long) loops with no jump at the seam."""
    k = round(xfade * sr)
    if len(y) <= 4 * k or k <= 0:
        return y
    a = _ramp(k, True)[:, None] if y.ndim > 1 else _ramp(k, True)
    b = _ramp(k, False)[:, None] if y.ndim > 1 else _ramp(k, False)
    head = y[:k] * a + y[len(y) - k :] * b
    return np.concatenate([head, y[k : len(y) - k]]).astype(np.float32)


def _loop_to(y: np.ndarray, n: int, offset: int = 0) -> np.ndarray:
    """``y`` looped to ``n`` samples from ``offset``: a plain tile (``seam_cycle`` first for a track not made to loop)."""
    if len(y) == 0 or n <= 0:
        return np.zeros((max(n, 0), y.shape[1] if y.ndim > 1 else 2), np.float32)
    k = -(-(n + offset) // len(y)) + 1
    return np.tile(y, (k, 1))[offset : offset + n]


def _ramp(n: int, up: bool) -> np.ndarray:
    t = (np.arange(n) + 0.5) / max(n, 1) * (np.pi / 2)
    return np.sin(t) if up else np.cos(t)


def music_bed(
    picks: list[dict],
    loaded: dict[str, np.ndarray],
    assets: dict[str, Asset],
    voice: np.ndarray,
    sr: int,
    act: np.ndarray,
    words: Words,
    *,
    under_db: float,
    gap_db: float,
    attack: float,
    release: float,
    hold: float,
    beat_align: bool = False,
    pad: float = SPEECH_PAD,
) -> tuple[np.ndarray, dict]:
    """The stereo bed ``(n, 2)``: each section's track looped, levelled to ``gap_db`` under the voice's integrated
    loudness, equal-power crossfades inside the word gaps at section changes (consecutive sections with one track
    play on), head fade ending at the first word, tail fade after the last; ducked ``under_db - gap_db`` while the
    voice speaks (``duck_env``; ``hold`` is the real pause between words: ``act`` was widened by ``pad`` each side). With ``beat_align`` the incoming track starts on the phase that puts one of its beats
    on the crossfade centre."""
    n = len(voice)
    runtime = n / sr
    bed = np.zeros((n, 2), np.float32)
    iv = integrated_loudness(voice, sr)
    want = iv - gap_db
    # runs of sections that share a track
    runs: list[dict] = []
    for p in picks:
        if runs and runs[-1]["chosen"] == p["chosen"]:
            runs[-1]["t1"] = p["t1"]
            continue
        runs.append({"chosen": p["chosen"], "t0": p["t0"], "t1": p["t1"], "fade": p.get("fade")})
    info: dict = {"gap_db": gap_db, "under_db": under_db, "duck_db": round(under_db - gap_db, 2), "runs": [], "fades": []}
    gains: dict[str, float] = {}
    for i, r in enumerate(runs):
        fin = r.get("fade")
        nxt = runs[i + 1].get("fade") if i + 1 < len(runs) else None
        a = fin[0] if fin else 0.0
        b = nxt[1] if nxt else runtime
        rec = {"track": r["chosen"], "t0": round(a, 4), "t1": round(b, 4)}
        if fin and i > 0:  # the change into this run: a crossfade, or a fade in / out against no music
            prev = runs[i - 1]["chosen"]
            kind = "crossfade" if prev and r["chosen"] else ("in" if r["chosen"] else "out")
            info["fades"].append({"kind": kind, "t0": fin[0], "t1": fin[1]})
        if r["chosen"] is None:
            info["runs"].append(rec)
            continue
        y = loaded[r["chosen"]]
        if assets[r["chosen"]].origin != "pack":  # the pack's beds loop on whole bars; anything else gets a seam fade
            y = seam_cycle(y, sr)
        if r["chosen"] not in gains:
            gains[r["chosen"]] = want - integrated_loudness(_loop_to(y, max(len(y), round(0.5 * sr))), sr)
        s0, s1 = round(a * sr), min(n, round(b * sr))
        off = 0
        if beat_align and fin:
            bt = beats_of(assets[r["chosen"]], y, sr)
            if bt:
                per = 60.0 / bt[0]
                c = (fin[0] + fin[1]) / 2 - a  # crossfade centre in the lane's own time
                off = round(((bt[1] - c) % per) * sr) % max(1, len(y))
                rec |= {"bpm": bt[0], "beat0": bt[1], "beats_from": bt[2], "beat_at": round((fin[0] + fin[1]) / 2, 4)}
        lane = _loop_to(y, s1 - s0, off).astype(np.float64) * undb(gains[r["chosen"]])
        g = np.ones(s1 - s0)
        if fin:
            k = min(len(g), round((fin[1] - fin[0]) * sr))
            g[:k] *= _ramp(k, True)
        if nxt:
            k = min(len(g), round((nxt[1] - nxt[0]) * sr))
            g[len(g) - k :] *= _ramp(k, False)
        bed[s0:s1] += (lane * g[:, None]).astype(np.float32)
        rec["gain_db"] = round(gains[r["chosen"]], 2)
        info["runs"].append(rec)
    # the head fade ends at the first word, the tail fade starts after the last (from the words themselves: an edit
    # that opens or closes on a word has no gap there)
    first = min((float(a) for a, _ in words), default=1.5)
    last = max((float(b) for _, b in words), default=runtime - 1.5)
    head = (0.0, max(0.2, min(XFADE_MAX, first)))
    tail0 = max(last, runtime - 3.0)
    tail = (min(tail0, runtime - 0.2), runtime)
    kh, kt = round(head[1] * sr), round((tail[1] - tail[0]) * sr)
    bed[:kh] *= _ramp(kh, True)[:, None] ** 2
    bed[n - kt :] *= _ramp(kt, False)[:, None] ** 2
    info["fades"] = [  # the head and tail fades only where music plays
        *([{"kind": "in", "t0": head[0], "t1": round(head[1], 4)}] if runs and runs[0]["chosen"] else []),
        *info["fades"],
        *([{"kind": "out", "t0": round(tail[0], 4), "t1": tail[1]}] if runs and runs[-1]["chosen"] else []),
    ]
    duck = max(0.0, under_db - gap_db)
    env = duck_env(act, duck, attack, release, round(max(0.0, hold - 2 * pad) / STEP_S) - 1)
    bed *= undb(to_samples(env, n, max(1, round(sr * STEP_S))))[:, None].astype(np.float32)
    info["ducked_pct"] = round(float((env < -duck / 2).mean() * 100), 1)
    return bed, info


def rms_db(y: np.ndarray) -> float:
    p = float(np.mean(np.asarray(y, np.float64) ** 2))
    return 10 * np.log10(p + 1e-20)


def ambience_bed(
    mode: str,
    voice: np.ndarray,
    sr: int,
    words: Words,
    level_db: float,
    pack_ambience: np.ndarray | None,
    *,
    attack: float = 0.05,
    release: float = 0.05,
    hold: float = 0.0,
) -> tuple[np.ndarray | None, dict]:
    """The ambience bed at ``level_db`` dBFS RMS in gaps, ducked 24 dB under speech. ``auto`` uses the voice's own
    room tone when ROOMTONE_MAX_GAIN dB reaches the level, else the pack's; ``roomtone`` / ``pack`` force one."""
    from .chain import room_tone, speech_activity  # noqa: PLC0415

    n = len(voice)
    info: dict = {"mode": mode, "level_db": level_db}
    if mode == "none":
        return None, info | {"source": None}
    src = None
    if mode in ("auto", "roomtone"):
        pool: dict = {}
        seed = int(hashlib.sha256(np.ascontiguousarray(voice[::997]).tobytes()).hexdigest()[:8], 16)  # the take's own
        rt = room_tone(voice, sr, words or None, seconds=n / sr, seed=seed, info=pool)
        lv = rms_db(rt) if rt.any() else -120.0
        gain = level_db - lv
        info |= {"roomtone_dbfs": round(lv, 1), "roomtone_gain_db": round(gain, 1), "roomtone_pool_s": pool.get("unique_s", 0.0)}
        small = pool.get("unique_s", 0.0) < ROOMTONE_MIN_POOL
        if mode == "roomtone" or (gain <= ROOMTONE_MAX_GAIN and not small):
            g = min(gain, ROOMTONE_MAX_GAIN) if mode == "roomtone" else gain
            r = np.roll(rt, len(rt) // 2) if len(rt) > 1 else rt
            src = np.stack([rt, r], 1) * undb(g)
            info["source"] = "roomtone"
            if g < gain:
                info["short_db"] = round(gain - g, 1)
        elif small:
            info["fallback"] = (
                f"the take has only {pool.get('unique_s', 0.0):g} s of clean room tone (a loop needs {ROOMTONE_MIN_POOL:g} s "
                "without an audible cycle)"
            )
        else:
            info["fallback"] = f"the take's room tone sits {gain:.0f} dB under the level (at most {ROOMTONE_MAX_GAIN:g})"
    if src is None:
        if pack_ambience is None:
            info["source"] = None
            return None, info
        y = _loop_to(pack_ambience, n)
        src = y * undb(level_db - rms_db(y))
        info["source"] = "pack"
    k = min(n, round(0.05 * sr))
    src = np.asarray(src, np.float64)
    src[:k] *= _ramp(k, True)[:, None]
    src[n - k :] *= _ramp(k, False)[:, None]
    info["measured_db"] = round(rms_db(src), 2)
    act = speech_activity(voice, sr, words)
    mono = np.asarray(voice).mean(1) if np.asarray(voice).ndim > 1 else np.asarray(voice)
    lv = ctrl(rms_env_db(mono, round(0.05 * sr)), step_of(sr))
    act &= lv > np.percentile(lv, 95) - 30  # a digital hole inside a word is a gap, not speech to duck under
    env = duck_env(act, AMBIENCE_DUCK_DB, attack, release, round(max(0.0, hold) / STEP_S) - 1)
    src *= undb(to_samples(env, n, max(1, round(sr * STEP_S))))[:, None]
    info["duck_db"] = AMBIENCE_DUCK_DB
    info["ducked_pct"] = round(float((env < -AMBIENCE_DUCK_DB / 2).mean() * 100), 1)
    info["mixed_db"] = round(rms_db(src), 2)
    return src.astype(np.float32), info


# ------------------------------------------------------------------------------------------------ sfx
def sfx_candidates(
    graphics: list[dict],
    transitions: list[dict],
    moves: list[dict],
    style: str,
    on: set[str] | None = None,
) -> list[dict]:
    """Picture events that may carry a sound: graphic entrances, screen transitions (camera overlay entrances) and
    moves, each ``{kind, t, ref}`` in output time. Plain cuts are never events."""
    kinds = SFX_STYLES.get(style, {}).get("kinds", {})
    on = {"graphics", "transitions", "moves"} if on is None else on
    ev = []
    if "graphics" in on:
        for g in graphics:
            if g.get("kind") == "subscribe":  # the on-screen cursor supplies the click visually; this cue is always silent
                continue
            ev.append({"kind": "graphic", "t": float(g["out0"]), "ref": str(g.get("id", ""))})
    if "transitions" in on:
        for o in transitions:
            ev.append({"kind": "transition", "t": float(o["out0"]), "ref": str(o.get("id", ""))})
    if "moves" in on:
        for m in moves:
            k = str(m.get("kind", ""))
            if k in PRIORITY:
                ev.append({"kind": k, "t": float(m["out0"]), "ref": str(m.get("id", ""))})
    return sorted((e for e in ev if e["kind"] in kinds), key=lambda e: (e["t"], PRIORITY[e["kind"]], e["ref"]))


def cap_events(
    events: list[dict], cap: int, spacing: float = SFX_SPACING, window: float = WINDOW_S
) -> tuple[list[dict], list[dict]]:
    """Keep events by priority (graphic > transition > punch-in > move), then time, so that no two are closer than
    ``spacing`` and no ``window``-second window holds more than ``cap``. Returns (kept in time order, dropped with
    the reason)."""
    kept: list[dict] = []
    dropped: list[dict] = []
    for e in sorted(events, key=lambda e: (PRIORITY[e["kind"]], e["t"], e["ref"])):
        t = e["t"]
        if any(abs(k["t"] - t) < spacing for k in kept):
            dropped.append({**e, "reason": f"within {spacing:g} s of another sound"})
            continue
        times = sorted([k["t"] for k in kept] + [t])
        starts = [s for s in times if t - window < s <= t]
        if any(sum(1 for x in times if s <= x < s + window) > cap for s in starts):
            dropped.append({**e, "reason": f"over the cap of {cap} per {window:g} s"})
            continue
        kept.append(e)
    return sorted(kept, key=lambda e: e["t"]), dropped


def mix_sfx(
    mix: np.ndarray, sr: int, placed: list[dict], sounds: dict[str, np.ndarray], ref_m: float, under_db: float
) -> tuple[np.ndarray, list[dict]]:
    """Each SFX measured alone (max momentary loudness) and placed ``under_db`` under ``ref_m`` (the voice's
    95th-percentile momentary loudness), centred (-3 dB per channel), starting on its event."""
    out = np.asarray(mix, np.float32).copy()
    n = len(out)
    recs = []
    for e in placed:
        y = np.asarray(sounds[e["asset"]], np.float32)
        y = y.mean(1) if y.ndim > 1 else y
        mm = momentary(np.pad(y, (0, max(0, round(0.4 * sr) - len(y)))), sr)
        mx = float(mm.max()) if mm.size else -70.0
        g = ref_m - under_db - mx
        i = round(e["t"] * sr)
        k = min(len(y), n - i)
        if k > 0 and i >= 0:
            out[i : i + k] += (y[:k] * np.float32(undb(g) * np.sqrt(0.5)))[:, None]
        recs.append({**e, "gain_db": round(g, 2), "M_max": round(mx + g, 1)})
    return out, recs
