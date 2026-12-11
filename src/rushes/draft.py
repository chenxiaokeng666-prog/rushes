"""The draft tier (review loop, v0.3 R1): a minutes-fast proxy to react to before the expensive final render.

``rushes draft <take>`` (or ``rushes run <take> --tier draft``) renders ``work/draft/draft.mp4``: 480p (or 720p), a
fast encoder preset, fast engines only (matte, skin and bokeh off), graphics as flat placeholder boxes with their text,
captions burned in at their final positions. It never writes ``out/`` and nothing in it is uploaded or published.

Caching (decision 1 of docs/design/plans/v0.3-R1.md): the draft is a sub-run in its own folder ``<run>/work/draft/``
(own ``state.json``, ``work/``, overlay manifests, caption tracks), never the tier in the stage keys of the run folder:

- ``SHARED_STAGES`` do not depend on the tier. They run in the run folder itself with the profile as given, under
  their normal keys, so the full run after a draft serves them from the cache (and a draft after a full run does too).
- ``SUBTREE_STAGES`` depend on the output size or on the heavy stages. They run in the subtree with the draft
  profile; the files the shared stages produced are hard-linked into ``work/draft/work/`` with their producers' keys
  (``seed``), so the subtree's cache follows the shared artifacts exactly. The full tier's files are never written.

Settings (decision 2): one global draft tier, no profile keys. A new ``render.*`` or ``[draft]`` key would change
every stage key that reads the section, for every user; the draft knobs are the constants below and ``--height``.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import overlays
from .artifacts import read_artifact, write_artifact
from .contract import ERROR_KINDS, RushesError
from .draft_held import DIR, HELD, draft_dir
from .hardware import EncoderChoice
from .media import audio_streams, count_frames, output_colour, probe, video_stream
from .pipeline import Ctx, StageFailed, _edits_lock, _file_id, _run, load_state, run_lock, state_path
from .profiles import Profile
from .templates import FONTS_DIR
from .util import jsave, log, now

HEIGHTS = (480, 720)
DEFAULT_HEIGHT = 480
PRESET = "veryfast"  # libx264 preset of the draft encode
CRF = 26
AUDIO_BITRATE = "128k"
VIDEO = "draft.mp4"
RECORD = "draft.json"
PLACEHOLDER_DIR = "placeholders"  # work/draft/work/placeholders/<cue id>.png
HEAVY_STAGES = ("matte", "skin", "bokeh")  # off in the draft: the slow picture engines
SHARED_STAGES = ["ingest", "analyze", "transcribe", "retakes", "plan", "cut", "scan", "audio"]
SUBTREE_STAGES = [
    "picture",
    "broll",
    "layout",
    "moves",
    "camoverlay",
    "chapterstrip",
    "captions",
]  # + graphics placeholders and the draft render (always run)

# placeholder look: a flat card with an amber edge, so nobody mistakes it for the designed graphic
FILL = (28, 31, 38, 215)
EDGE = (255, 184, 28, 255)
TEXT = (255, 255, 255, 255)


def draft_size(width: int, height: int, draft_height: int) -> tuple[int, int]:
    """The draft frame for a full-tier ``width x height``: ``draft_height`` tall, the same aspect, both even; never
    larger than the full tier (a full tier at or under ``draft_height`` keeps its own size)."""
    if int(height) <= int(draft_height):
        return int(width), int(height)
    w = max(2, round(int(width) * int(draft_height) / int(height) / 2) * 2)
    return w, int(draft_height)


def draft_profile(prof: Profile, height: int = DEFAULT_HEIGHT) -> Profile:
    """The run's resolved profile with the heavy picture stages off and the draft frame size; nothing else changes
    (cut, captions, camoverlay geometry, picture plan, graphics cues and anchors stay as the final render has them)."""
    if height not in HEIGHTS:
        raise ValueError(f"draft height must be one of {HEIGHTS}, got {height}")
    w, h = draft_size(int(prof.get("render.width")), int(prof.get("render.height")), height)
    values = dict(prof.values)
    source = dict(prof.source)
    for k in HEAVY_STAGES:
        values[f"{k}.enabled"] = False
        source[f"{k}.enabled"] = "draft tier"
    full = [int(prof.get("render.width")), int(prof.get("render.height"))]
    values["render.width"], values["render.height"] = w, h
    source["render.width"] = source["render.height"] = "draft tier"
    # the moves stage plans against the master's frame (headroom), so the draft shows the master's moves
    values["moves.headroom_size"], source["moves.headroom_size"] = full, "draft tier"
    return Profile(prof.name, prof.path, values, source, list(prof.chain), dict(prof.platforms))


class SharedCtx(Ctx):
    """The run folder as the draft runs the shared stages in it: same work/, same keys, but anything a shared stage
    writes to ``out/`` (cut's editable timeline) is held in ``work/draft/held/`` until the full tier publishes it
    (``promote_held``), so a draft never writes ``out/``."""

    @property
    def out(self) -> Path:
        p = draft_dir(self) / HELD
        p.mkdir(parents=True, exist_ok=True)
        return p


class DraftCtx(Ctx):
    """A sub-run in ``<run>/work/draft/``: ``work`` is ``work/draft/work/``; ``out`` is the subtree itself, so the
    caption tracks a stage writes land next to the draft, never in the run's ``out/``."""

    @property
    def out(self) -> Path:
        self.outdir.mkdir(parents=True, exist_ok=True)
        return self.outdir


# ------------------------------------------------------------------------------------------------- seeding
def seed(ctx: Ctx, dctx: Ctx) -> list[str]:
    """Hard-link (copy across filesystems) every file a shared stage produced under the run's ``work/`` into the
    subtree's ``work/``, and record each with its producer's stage key in the subtree's state, so subtree stages key
    on the producers exactly as the run folder does. Files seeded by an earlier draft that no shared stage lists any
    more are removed. Returns the relative paths seeded."""
    produced = load_state(ctx).get("files") or {}
    want = {
        rel: rec
        for rel, rec in produced.items()
        if rec.get("stage") in SHARED_STAGES and rel.startswith("work/") and not rel.startswith(f"work/{DIR}/")
    }
    dst_state = load_state(dctx)
    files = dst_state.setdefault("files", {})
    # a subtree record whose producer is a shared stage is a seeded file (subtree stages are never shared ones)
    for rel in [r for r, rec in files.items() if rec.get("stage") in SHARED_STAGES and r not in want]:
        (dctx.outdir / rel).unlink(missing_ok=True)
        del files[rel]
    done = []
    for rel, rec in sorted(want.items()):
        src, dst = ctx.outdir / rel, dctx.outdir / rel
        if not src.is_file():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not (dst.exists() and os.path.samefile(src, dst)):
            tmp = dst.with_name(dst.name + ".seed")
            tmp.unlink(missing_ok=True)
            try:
                os.link(src, tmp)
            except OSError:
                shutil.copy2(src, tmp)  # keeps the mtime: the file id below still matches
            tmp.replace(dst)
        files[rel] = {"stage": rec["stage"], "key": rec.get("key"), "id": _file_id(dst)}
        done.append(rel)
    write_artifact(state_path(dctx), "state", dst_state)
    return done


# ------------------------------------------------------------------------------------------------- placeholders
def _font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS_DIR / ("Inter-700.woff2" if bold else "Inter-400.woff2")), max(6, int(size)))


def placeholder_png(dst: Path, w: int, h: int, kind: str, lines: list[str]) -> None:
    """A flat ``w x h`` card: dark fill, amber edge, the graphic's kind as a small tag and its text lines."""
    im = Image.new("RGBA", (int(w), int(h)), FILL)
    d = ImageDraw.Draw(im)
    edge = max(2, round(min(w, h) * 0.02))
    d.rectangle([0, 0, w - 1, h - 1], outline=EDGE, width=edge)
    pad = max(4, round(h * 0.08))
    tag = _font(max(8, h * 0.12), bold=True)
    d.text((pad, pad), f"[{kind}]", font=tag, fill=EDGE)
    y = pad + tag.size * 1.3
    shown = [s for s in lines if s]
    size = max(8, min(h * 0.22, (h - y - pad) / max(1, len(shown)) / 1.25))
    for i, s in enumerate(shown):
        f = _font(size, bold=(i == 0))
        while f.size > 8 and d.textlength(s, font=f) > w - 2 * pad:  # shrink to fit the box width
            f = _font(f.size - 1, bold=(i == 0))
        d.text((pad, y), s, font=f, fill=TEXT)
        y += f.size * 1.25
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".part.png")
    im.save(tmp)
    tmp.replace(dst)


def _text_lines(params: dict) -> list[str]:
    order = ("eyebrow", "title", "label", "subtitle", "url")
    keys = [k for k in order if k in params] + sorted(k for k in params if k not in order)
    return [str(params[k]) for k in keys if isinstance(params[k], str) and params[k].strip()]


def place_placeholders(dctx: Ctx, full_size: tuple[int, int]) -> list[dict]:
    """The graphics stage's cues and placement (``stages.graphics._cues`` / ``place``, at the full tier's frame size, so
    boxes are the final ones), each drawn as a flat placeholder still and registered as a ``graphics`` overlay (same
    ids, same layer) in the subtree, so captions keep clear of them as they will of the real cards."""
    from .stages import graphics as G  # noqa: PLC0415
    from .timeline import from_dicts, output_fps  # noqa: PLC0415

    pdir = dctx.w(PLACEHOLDER_DIR)
    overlays.clear(dctx, "graphics")
    shutil.rmtree(pdir, ignore_errors=True)
    if not dctx.p("graphics.enabled", False) or "graphics" in (dctx.p("stages.skip") or []):
        return []
    edl = read_artifact(dctx.w("edl.json"), "edl")
    pieces = from_dicts(edl["pieces"], output_fps(edl))
    W, H = full_size
    dw, dh = int(dctx.p("render.width")), int(dctx.p("render.height"))
    todo, _skipped = G._cues(dctx)  # noqa: SLF001 - the stage's own cue rules, without its renderer
    segs = G.load_segments(dctx)  # placed as the graphics stage places them: clear of the moved face
    done = []
    dctx.stage = "graphics"  # overlays.register files the entries under the owning stage
    try:
        for c in todo:
            box = G.place(
                c,
                G._faces(dctx, pieces, c["out0"], c["out1"], segs),
                overlays.boxes_between(dctx, c["out0"], c["out1"]),
                W,
                H,
            )  # noqa: SLF001
            if box is None:
                continue
            bw, bh = max(2, round(box[2] * dw / 2) * 2), max(2, round(box[3] * dh / 2) * 2)
            png = pdir / f"{c['id']}.png"
            placeholder_png(png, bw, bh, c["kind"], _text_lines(c["params"]))
            overlays.register(dctx, c["id"], "graphic", c["out0"], c["out1"], box, png, G.Z)
            done.append(
                {"id": c["id"], "kind": c["kind"], "out0": c["out0"], "out1": c["out1"], "box": list(box), "clip": str(png)}
            )
            log(f"draft: placeholder {c['id']} {c['out0']:.2f}-{c['out1']:.2f}s at ({box[0]:.2f}, {box[1]:.2f})")
    finally:
        dctx.stage = None
    return done


# ------------------------------------------------------------------------------------------------- render
def encoder() -> EncoderChoice:
    """The draft encode: libx264 at a fast preset (CPU everywhere, so a draft looks the same on every machine)."""
    return EncoderChoice("cpu", "libx264", cargs=("-c:v", "libx264", "-crf", str(CRF), "-preset", PRESET, "-pix_fmt", "yuv420p"))


def render_draft(dctx: Ctx) -> dict:
    """The proxy, frame-exact like the master: the render stage's single pass when nothing is laid over the picture
    (``render.fastpath``), else its window path (picture plan, overlays incl. placeholders, redaction, bumpers,
    captions last), at the draft size, encoded once with the draft encoder to ``work/draft/draft.mp4``."""
    from . import redact as redact_mod  # noqa: PLC0415
    from .render import fastpath  # noqa: PLC0415
    from .render.compose import edge_fades, join_audio  # noqa: PLC0415
    from .render.moves_io import load_dissolves  # noqa: PLC0415
    from .stages.render import (
        RENDER_DIR,
        _bumpers,
        in_source_order,
        lead_pad_frames,
        load_moves,
        tail_pad_frames,
        window_path,
    )  # noqa: PLC0415
    from .timeline import from_dicts, output_fps, video_offset_s, video_tail_clone_frames  # noqa: PLC0415

    ing = read_artifact(dctx.w("ingest.json"), "ingest")
    edl = read_artifact(dctx.w("edl.json"), "edl")
    plan = read_artifact(dctx.w("picture.json"), "picture")
    ass = dctx.w("captions.ass")
    burn = bool(dctx.p("captions.burn", True)) and ass.exists() and bool(read_artifact(dctx.w("words_out.json"), "words_out"))
    colour = output_colour(video_stream(probe(ing["main"])))
    fps = output_fps(edl, ing)
    dst = dctx.outdir / VIDEO
    pad_n = lead_pad_frames(edl, fps)
    fast = (
        not overlays.load(dctx)
        and not redact_mod.load(dctx)
        and not _bumpers(dctx)
        and not tail_pad_frames(edl, fps)
        and in_source_order(edl["pieces"])
    )
    try:
        if fast:
            pieces = from_dicts(edl["pieces"], fps)
            cam = bool(plan.get("pip") and ing.get("cam"))
            off = video_offset_s(ing, "main")
            fontsdir = dctx.p("brand_values.font_dir") or None
            fades = edge_fades(
                float(edl.get("fade_in_s") or 0),
                float(edl.get("fade_out_s") or 0),
                pad_n / fps,
                float(edl["runtime"]),
            )
            graph = fastpath.video_graph(
                pieces,
                fps,
                plan,
                ass if burn else None,
                fontsdir,
                cam,
                off,
                colour,
                load_moves(dctx),
                load_dissolves(dctx),
                fades,
                start_pad_frames=pad_n,
                main_tail_clone=video_tail_clone_frames(ing, "main", fps),
                cam_tail_clone=video_tail_clone_frames(ing, "cam", fps),
            )
            inputs = [["-i", ing["main"]]] + ([["-i", ing["cam"]]] if cam else [])
            edit_frames = sum(p.frames for p in pieces if p.frames > 0)
            frames = edit_frames + pad_n
            audio = dctx.w("mix.wav")
            if pad_n:
                rd = dctx.w(RENDER_DIR)
                rd.mkdir(parents=True, exist_ok=True)
                padded = rd / "audio_full.wav"
                channels = int((audio_streams(probe(audio)) or [{}])[0].get("channels") or 1)
                join_audio([(None, pad_n), (audio, edit_frames)], fps, padded, channels)
                audio = padded
            fastpath.encode(dctx, graph, inputs, audio, fps, frames, dst, colour, [encoder()], AUDIO_BITRATE)
            info = {"path": "fast", "frames": frames, "windows": 0}
        else:
            info = window_path(
                dctx,
                ing,
                edl,
                plan,
                ass if burn else None,
                None,
                colour,
                dst=dst,
                choices=[encoder()],
                audio_bitrate=AUDIO_BITRATE,
            )
    finally:
        shutil.rmtree(dctx.w(RENDER_DIR), ignore_errors=True)
    got = count_frames(dst)
    if got != info["frames"]:
        dst.unlink(missing_ok=True)  # a proxy that fails its frame gate is not left behind
        raise StageFailed(f"draft has {got} frames; the edit needs exactly {info['frames']}", kind="gate_failed")
    vs = video_stream(probe(dst))
    return {
        "file": str(dst),
        "width": vs["width"],
        "height": vs["height"],
        "frames": got,
        "fps": fps,
        "path": info.get("path", "windows"),
        "windows": info["windows"],
        "captions_burned": burn,
        "encoder": {"encoder": "libx264", "preset": PRESET, "crf": CRF},
    }


# ------------------------------------------------------------------------------------------------- the tier
def cpu_seconds() -> float:
    """CPU time of this process and its waited-for children (ffmpeg, tools), user + system."""
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system


def run_draft(ctx: Ctx, height: int = DEFAULT_HEIGHT, force: bool = False) -> dict:
    """Shared stages in the run folder, the rest in ``work/draft/``; returns the record written to ``draft.json``.

    Holds the run folder's lock throughout (a full run cannot change the shared files under a draft) and the
    subtree's own. Raises ``StageFailed`` (or the failing stage's error) when a stage fails; ``ctx.failed`` names it."""
    t0 = time.perf_counter()
    dctx = DraftCtx(take=ctx.take, outdir=draft_dir(ctx), profile=draft_profile(ctx.profile, height))
    sctx = SharedCtx(take=ctx.take, outdir=ctx.outdir, profile=ctx.profile)
    timings: dict[str, float] = {}
    cpu: dict[str, float] = {}
    c0 = cpu_seconds()
    # an interrupted _run's straggling threads keep the run locks until they end; edits.json is held shared throughout
    with run_lock(ctx.outdir, sctx, dctx), _edits_lock(ctx):
        for stale in (VIDEO, RECORD):  # a failed draft leaves no older proxy (or its record) behind as if current
            (dctx.outdir / stale).unlink(missing_ok=True)
        t, c = time.perf_counter(), cpu_seconds()
        ok = _run(sctx, None, None, force, list(SHARED_STAGES))
        ctx.failed = sctx.failed
        if not ok:
            _raise_failed(ctx, ctx.failed)
        timings["shared"], cpu["shared"] = round(time.perf_counter() - t, 2), round(cpu_seconds() - c, 2)
        with run_lock(dctx.outdir, dctx):
            t = time.perf_counter()
            ctx.failed = "draft:seed"
            seed(sctx, dctx)
            if not _run(dctx, None, None, force, ["picture", "broll", "layout", "moves", "camoverlay"]):
                _raise_failed(dctx, dctx.failed, ctx)
            full_size = (int(ctx.p("render.width")), int(ctx.p("render.height")))
            ctx.failed = "draft:graphics"  # a failure below is reported under this name (the envelope's stage)
            placeholders = place_placeholders(dctx, full_size)
            if not _run(dctx, None, None, force, ["chapterstrip", "captions"]):
                _raise_failed(dctx, dctx.failed, ctx)
            timings["subtree"] = round(time.perf_counter() - t, 2)
            t = time.perf_counter()
            ctx.failed = "draft:render"
            video = render_draft(dctx)
            ctx.failed = None
            timings["render"] = round(time.perf_counter() - t, 2)
    timings["total"], cpu["total"] = round(time.perf_counter() - t0, 2), round(cpu_seconds() - c0, 2)
    rec = {
        "schema": "rushes.draft/1",
        "tier": "draft",
        "at": now(),
        "height": height,
        "profile": ctx.profile.name,
        "off": [f"{k}.enabled" for k in HEAVY_STAGES],
        "shared_stages": list(SHARED_STAGES),
        "subtree_stages": list(SUBTREE_STAGES),
        "video": video,
        "placeholders": placeholders,
        "seconds": timings,
        "cpu_seconds": cpu,  # this process + its finished children (ffmpeg): load-independent, unlike wall time
        "note": "review proxy only: never written to out/, never uploaded or published",
    }
    jsave(dctx.outdir / RECORD, rec)
    log(f"draft: {video['file']} {video['width']}x{video['height']} {video['frames']} frames in {timings['total']}s")
    return rec


def _raise_failed(c: Ctx, name: str | None, parent: Ctx | None = None) -> None:
    st = load_state(c)["stages"].get(name or "", {})
    if parent is not None:
        parent.failed = f"draft:{name}"
    kind = st.get("kind") if st.get("kind") in ERROR_KINDS else "stage_failed"
    where = "work/draft/state.json" if parent is not None else "state.json"
    stage = f"draft:{name}" if parent is not None else name
    raise RushesError(kind, f"{name} failed: {st.get('error') or f'see {where}'}", fix=st.get("fix") or "", stage=stage)
