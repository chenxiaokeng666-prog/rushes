"""``rushes review``: a review pack an agent can read cheaply (DESIGN 8.9, 10.16), written to ``out/review/``:

- ``review.md``: the master, an EDL summary, the gate table, the cuts with their strips and the engines used;
- ``review.json``: the same as an index (cut times, windows, strip files);
- ``cut_NNN.png``: a filmstrip + waveform at each cut, ``WINDOW_S`` either side, drawn by the vendored video-use
  ``timeline_view`` (word labels from the output-time transcript, pauses of 400 ms or more shaded); the cut sits at the
  centre of its strip except within ``WINDOW_S`` of either end of the master and is drawn as a thin red line across the
  frames and the waveform (``review.json`` has the exact window);
- ``gates.md`` / ``gates.json``: every qa gate with its status (pass, fail, warn) and the measurement behind it;
- ``transcript.md``: each sentence with kept/cut and its retake flags;
- ``contact.jpg``: the qa contact sheet (one frame every few seconds of the whole master).

Reads only what the run already wrote; it never re-runs a stage.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import sys
from pathlib import Path

from .artifacts import read_artifact
from .contract import RushesError
from .media import probe
from .timeline import from_dicts, output_fps
from .util import log

WINDOW_S = 1.5  # seconds either side of a cut
STRIP_FRAMES = 8

# Gate name (or prefix) -> the qa.json ``info`` key holding the measurement behind it, and the fields of it to show.
DETAIL_KEYS: dict[str, tuple[str, tuple[str, ...]]] = {
    "resolution": ("resolution", ()),
    "av_sync": ("durations", ()),
    "frame_count": ("frame_count", ()),
    "audio_offset": ("audio_offset_ms", ()),
    "loudness": ("loudness", ("I", "target")),
    "true_peak": ("loudness", ("TP",)),
    "no_clipping": ("loudness", ("clipped",)),
    "crest": ("loudness", ("crest", "crest999")),
    "limiter": ("loudness", ("limiter_share",)),
    "pause_floor": ("loudness", ("floor_pause", "pause_floor_note")),
    "sound_licence": ("sound_licence", ()),
    "no_black": ("black_runs", ()),
    "no_freeze": ("freeze_starts", ()),
    "pauses": ("long_pauses", ()),
    "scan_clean": ("redactions", ()),
    "captions": ("caption_lint", ()),
    "lint": ("lint_hard", ()),
    "matte_": ("matte", ()),
    "skin_": ("skin", ()),
    "bokeh_": ("bokeh", ()),
    "overlay_": ("overlays", ()),
    "vmaf": ("vmaf", ()),
}


def cut_times(edl: dict, intro_frames: int = 0) -> list[dict]:
    """Every cut in master time: the start of each kept piece after the first, frame-exact (intro frames included)."""
    fps = output_fps(edl)
    pieces = [(k, p) for k, p in enumerate(from_dicts(edl["pieces"], fps)) if p.frames > 0]
    out, f = [], intro_frames
    for (ka, pa), (kb, _) in zip(pieces, pieces[1:]):
        f += pa.frames
        out.append({"t": round(f / fps, 4), "frame": f, "before_piece": ka, "after_piece": kb})
    return out


def _detail(name: str, info: dict) -> object:
    hit = DETAIL_KEYS.get(name) or next((v for k, v in DETAIL_KEYS.items() if k.endswith("_") and name.startswith(k)), None)
    if hit is None:
        return {"duration": (info.get("durations") or [None])[0]} if name.startswith("platform_") else info.get(name)
    key, fields = hit
    v = info.get(key)
    return {f: v.get(f) for f in fields if f in v} if fields and isinstance(v, dict) else v


def gate_table(qa: dict | None, warn_only: set[str]) -> dict:
    """``{"pass", "failed", "warned", "gates": [{name, pass, warn_only, status, detail}], "notes"}`` from qa.json."""
    if not qa:
        return {"pass": None, "failed": [], "warned": [], "gates": [], "notes": ["qa has not run on this master"]}
    info = qa.get("info") or {}
    rows = []
    for name, ok in (qa.get("gates") or {}).items():
        wo = name in warn_only or name in (qa.get("warned") or [])
        rows.append(
            {"name": name, "pass": bool(ok), "warn_only": wo, "status": "pass" if ok else ("warn" if wo else "fail"),
             "detail": _detail(name, info)}
        )  # fmt: skip
    notes = [f"{k}: {v}" for k, v in info.items() if isinstance(v, str) and ("not " in v or "unavailable" in v)]
    return {"pass": qa.get("pass"), "failed": qa.get("failed", []), "warned": qa.get("warned", []), "gates": rows, "notes": notes}


def _short(v: object, n: int = 90) -> str:
    if v is None:
        return ""
    s = v if isinstance(v, str) else json.dumps(v, default=str)
    s = s.replace("|", "/").replace("\n", " ")
    return s if len(s) <= n else s[: n - 3] + "..."


def gates_markdown(t: dict) -> str:
    head = {True: "PASS", False: "FAIL", None: "NOT RUN"}[t["pass"]]
    lines = [f"# QA gates: {head}", "", "| gate | status | warn only | detail |", "|---|---|---|---|"]
    lines += [f"| {r['name']} | {r['status']} | {'yes' if r['warn_only'] else ''} | {_short(r['detail'])} |" for r in t["gates"]]
    lines += ["", *(f"- {n}" for n in t["notes"])]
    return "\n".join(lines).rstrip() + "\n"


def _transcript_md(outdir: Path, edl: dict) -> str:
    w = outdir / "work"
    sents = read_artifact(w / "sentences.json", "sentences") if (w / "sentences.json").exists() else []
    flags = read_artifact(w / "flags.json", "flags") if (w / "flags.json").exists() else {}
    cut = {int(i) for i in edl.get("cut_sentences") or []}
    lines = ["# Transcript (source time)", ""]
    for s in sents:
        fl = flags.get(str(s["id"])) or []
        tag = "cut " if s["id"] in cut else "kept"
        lines.append(
            f"- [{s['id']}] {tag} {s['t0']:.1f}-{s['t1']:.1f} {s['text']}" + (f"  (flag: {'; '.join(fl)})" if fl else "")
        )
    return "\n".join(lines) + "\n"


def _words_file(words_out: list, intro_s: float, dst: Path) -> Path:
    """The output-time words in the transcript shape timeline_view reads."""
    words = [{"type": "word", "start": w[0] + intro_s, "end": w[1] + intro_s, "text": w[2]} for w in words_out]
    dst.write_text(json.dumps({"words": words}))
    return dst


# timeline_view's fixed layout: the filmstrip starts at y = 50 and is 180 px high; the waveform band spans y 250-470 and
# starts at x = 50 on a canvas of colour CANVAS_BG.
STRIP_Y0 = 50
WAVE_Y = (250, 470)
CANVAS_BG = (18, 18, 22)
MARKER = (255, 64, 64)


def mark_cut(png: Path, frac: float) -> int:
    """Draw a thin vertical cut marker across the filmstrip and the waveform at ``frac`` (0..1) of the strip's time
    range; return its x. The time axis is the waveform band, found on its top row (anything but the canvas colour)."""
    from PIL import Image, ImageDraw  # noqa: PLC0415

    im = Image.open(png).convert("RGB")
    y = WAVE_Y[0] + 1
    cols = [i for i in range(im.width) if im.getpixel((i, y)) != CANVAS_BG]
    x0, x1 = (cols[0], cols[-1]) if cols else (50, im.width - 50)
    x = int(round(x0 + min(max(frac, 0.0), 1.0) * (x1 - x0)))
    ImageDraw.Draw(im).line((x, STRIP_Y0, x, WAVE_Y[1]), fill=MARKER, width=2)
    im.save(png, "PNG", optimize=True)
    return x


def strip(
    master: Path,
    t0: float,
    t1: float,
    dst: Path,
    words: Path | None,
    n_frames: int = STRIP_FRAMES,
    cut_t: float | None = None,
) -> int | None:
    """One filmstrip + waveform PNG of ``master`` from ``t0`` to ``t1`` (vendored video-use ``render_timeline``,
    unmodified), with a cut marker at ``cut_t`` drawn on top; returns the marker's x."""
    from .vendor.video_use.timeline_view import render_timeline  # noqa: PLC0415

    with contextlib.redirect_stdout(sys.stderr):  # it prints progress; stdout belongs to the --json envelope
        render_timeline(video=master, start=t0, end=t1, out_path=dst, n_frames=n_frames, transcript=words)
    return None if cut_t is None else mark_cut(dst, (cut_t - t0) / max(t1 - t0, 1e-6))


def build(outdir: Path, warn_only: set[str] | None = None, n_frames: int = STRIP_FRAMES) -> dict:
    """Write ``out/review/`` for the run folder ``outdir`` and return its index (``review.json``)."""
    master = outdir / "out" / "master.mp4"
    edl_p = outdir / "work" / "edl.json"
    if not master.exists() or not edl_p.exists():
        raise RushesError(
            "usage",
            f"no finished master in {outdir} (out/master.mp4 and work/edl.json are needed)",
            fix="rushes run <take> --profile <name> first, then rushes review <take> with the same profile",
        )
    edl = read_artifact(edl_p, "edl")
    mj_p, qa_p = outdir / "out" / "master.json", outdir / "out" / "qa.json"
    mj = read_artifact(mj_p, "master") if mj_p.exists() else {}
    qa = read_artifact(qa_p, "qa") if qa_p.exists() else None
    fps = output_fps(edl)
    intro_frames = int(mj.get("intro_frames") or 0)
    dur = float(probe(master)["format"]["duration"])
    dest = outdir / "out" / "review"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    wo_p = outdir / "work" / "words_out.json"
    words_out = read_artifact(wo_p, "words_out") if wo_p.exists() else []
    words = _words_file(words_out, intro_frames / fps, dest / ".words.json") if words_out else None
    cuts = cut_times(edl, intro_frames)
    for i, c in enumerate(cuts, 1):
        # the last frame starts one frame before the end: a seek past it decodes nothing
        t0, t1 = max(0.0, c["t"] - WINDOW_S), min(dur - 1.0 / fps, c["t"] + WINDOW_S)
        c |= {"n": i, "window": [round(t0, 3), round(t1, 3)], "file": f"cut_{i:03d}.png"}
        strip(master, t0, t1, dest / c["file"], words, n_frames, cut_t=c["t"])
    if words:
        words.unlink()
    contact = outdir / "out" / "contact.jpg"
    if contact.exists():
        shutil.copy2(contact, dest / "contact.jpg")
    else:
        from .stages.qa import contact_sheet  # noqa: PLC0415

        contact_sheet(str(master), str(dest / "contact.jpg"), dur)
    table = gate_table(qa, set(warn_only or ()))
    (dest / "gates.json").write_text(json.dumps(table, indent=1, default=str) + "\n")
    (dest / "gates.md").write_text(gates_markdown(table))
    (dest / "transcript.md").write_text(_transcript_md(outdir, edl))
    summary = {
        "pieces": sum(1 for p in from_dicts(edl["pieces"], fps) if p.frames > 0),
        "runtime": edl.get("runtime"),
        "source_duration": edl.get("source_duration"),
        "kept_sentences": len(edl.get("kept_sentences") or []),
        "cut_sentences": len(edl.get("cut_sentences") or []),
        "fps": fps,
        "warnings": edl.get("warnings") or [],
    }
    index = {
        "dir": str(dest),
        "master": str(master),
        "duration": round(dur, 3),
        "pass": table["pass"],
        "edl": summary,
        "cuts": cuts,
        "contact": "contact.jpg",
        "gates": "gates.json",
        "transcript": "transcript.md",
        "engines": (qa or {}).get("engines", []),
        "plugins": (qa or {}).get("plugins", []),
    }
    (dest / "review.json").write_text(json.dumps(index, indent=1, default=str) + "\n")
    (dest / "review.md").write_text(_review_md(index, table))
    log(f"review: {len(cuts)} cut strips, {len(table['gates'])} gates -> {dest}")
    return index


def _review_md(ix: dict, table: dict) -> str:
    e = ix["edl"]
    verdict = {True: "PASS", False: "FAIL", None: "NOT RUN"}[table["pass"]]
    L = [
        f"# Review: {Path(ix['master']).name} ({ix['duration']:.1f} s, qa {verdict})",
        "",
        f"EDL: {e['pieces']} pieces, runtime {e['runtime']} s from {e['source_duration']} s of source at {e['fps']:g} fps; "
        f"{e['kept_sentences']} sentences kept, {e['cut_sentences']} cut.",
        *(f"- EDL warning: {w}" for w in e["warnings"]),
        "",
        "Files: `contact.jpg` (whole master), `transcript.md` (kept/cut with retake flags), `gates.md`, one strip per cut.",
        "",
        f"## Cuts ({len(ix['cuts'])})",
        "",
        "Each strip shows the master from the window start to its end: frames on top, the waveform with word labels "
        "below, pauses of 400 ms or more shaded. The red line is the cut (at the centre unless the window is clipped "
        "at an end).",
        "",
        "| cut | time (s) | window (s) | pieces | strip |",
        "|---|---|---|---|---|",
        *(
            f"| {c['n']} | {c['t']:.3f} | {c['window'][0]:.2f}-{c['window'][1]:.2f} | {c['before_piece']} -> "
            f"{c['after_piece']} | `{c['file']}` |"
            for c in ix["cuts"]
        ),
        "",
        gates_markdown(table).replace("# QA gates", "## QA gates", 1).rstrip(),
        "",
        "## Engines",
        "",
        *(f"- {r['stage']}: {r['engine']} ({r.get('backend') or '-'}, {r.get('licence')})" for r in ix["engines"]),
        *(f"- plugin {p['engine']}: {p['terms']}" for p in ix["plugins"]),
    ]
    return "\n".join(L).rstrip() + "\n"
