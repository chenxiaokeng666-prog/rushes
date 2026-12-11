"""Compose one window, join the windows, encode once (ADR 0006 decisions 3-4, video-use rules).

Every read conforms to CFR first (``media.cfr_filter``, exact rational rate, so a frame's PTS is its frame index) and
cuts by frame index with ``trim=start_pts:end_pts``; input seeking (``-ss`` with ``-copyts``) only skips decoding and
never moves a cut. Inside a window: base picture (mezzanine or source pieces, redaction blurs on the source frame first, then the picture filter plan,
then the camera moves of ``work/moves.json`` per run, at source resolution before the fit, ``rushes.render.camera``),
then the camera picture-in-picture, then the overlays bottom to top, each PTS-shifted so its own frame 0 lands on its
``out0``, then captions (ASS, output time) last. Windows are lossless FFV1 parts; the joined picture is encoded once.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .. import redact as redact_mod
from ..hardware import EncoderChoice
from ..media import (
    Colour,
    audio_streams,
    cfr_filter,
    conformed_frame_count,
    count_frames,
    fps_rational,
    output_colour,
    probe,
    video_stream,
)
from ..pipeline import StageFailed
from ..stages.picture import fit_chain
from ..timeline import TAIL_CLONE
from ..util import filter_script_flag
from . import ff
from .camera import Seg, move_filter
from .windows import Window

SEEK_MARGIN_S = 2.0  # seek this far before the first needed frame: decode only, the frame index decides the cut


@dataclass(frozen=True)
class Source:
    """A run of frames from one file: frames ``[start, start + frames)`` of its CFR-conformed stream."""

    path: str
    start: int
    frames: int
    tail_clone: int = TAIL_CLONE


@dataclass
class WindowSources:
    """Everything a window reads. ``base`` (and ``cam``) are runs placed back to back on the output from frame 0:
    ``(output frame where the run starts, Source)``, one per kept piece."""

    fps: float
    rate: str  # the exact output rate, e.g. "30000/1001"
    width: int
    height: int
    pix_fmt: str
    base: list[tuple[int, Source]]
    overlays: dict[str, dict] = field(default_factory=dict)  # id -> overlay manifest entry
    pre: list[str] = field(default_factory=list)  # picture plan filters (denoise, LUT, grade)
    fit: str = "pad"
    cam: list[tuple[int, Source]] | None = None
    pip: dict | None = None
    fontsdir: str | None = None
    colour: Colour | None = None  # decided once per render; None: untagged default for the output height
    redact: dict[str, dict] = field(default_factory=dict)  # id -> blur box (redact.as_windows), box in source coordinates
    src_size: tuple[int, int] | None = None  # source frame size the redaction boxes are normalised to
    # a derived picture (a Short): the fit makes the base ``base_size`` (default width x height), then ``post`` (filters
    # on the assembled base, frames stamped in output time) makes it width x height before overlays and captions
    base_size: tuple[int, int] | None = None
    post: list[str] = field(default_factory=list)
    moves: list[Seg] = field(default_factory=list)  # camera moves on the base picture only (output frames)
    dissolves: Mapping[int, int] | frozenset[int] = field(default_factory=dict)  # cut frame -> mixed frames on each side

    @property
    def col(self) -> Colour:
        return self.colour or output_colour(None, self.height)

    def runs(self, which: str, f0: int, f1: int) -> list[Source]:
        """The parts of the ``base`` or ``cam`` runs that fall in output frames ``[f0, f1)``, in order."""
        out: list[Source] = []
        for at, s in getattr(self, which) or []:
            a, b = max(f0, at), min(f1, at + s.frames)
            if b > a:
                out.append(Source(s.path, s.start + (a - at), b - a, s.tail_clone))
        return out


def _fan(src: str, names: list[str]) -> str:
    return f"{src}split={len(names)}" + "".join(f"[{x}]" for x in names) if len(names) > 1 else f"{src}null[{names[0]}]"


def dissolve_pair(
    a: str,
    b: str,
    na: int,
    tag: str,
    nb: int = 2,
    keep: str = "both",
    mix: int = 1,
) -> tuple[list[str], str | None, str | None]:
    """Crossfade the last/first ``mix`` frames of two runs in place, adding or losing no frames."""
    n = tag
    mix = max(1, min(int(mix), na, nb))
    use_a, use_b = keep in ("both", "a"), keep in ("both", "b")
    head, tail = use_a and na > mix, use_b and nb > mix
    used = [u for u in (use_a, use_b) if u]
    last = [f"{n}al{i}" for i in range(len(used))]
    first = [f"{n}bf{i}" for i in range(len(used))]
    lines = [_fan(a, ([f"{n}ah"] if head else []) + [f"{n}al"]), _fan(b, [f"{n}bf"] + ([f"{n}bt"] if tail else []))]
    if head:
        lines.append(f"[{n}ah]trim=end_frame={na - mix},setpts=PTS-STARTPTS[{n}head]")
    lines.append(f"[{n}al]trim=start_frame={na - mix},setpts=PTS-STARTPTS,{_fan('', last).lstrip()}")
    lines.append(f"[{n}bf]trim=end_frame={mix},setpts=PTS-STARTPTS,{_fan('', first).lstrip()}")
    if tail:
        lines.append(f"[{n}bt]trim=start_frame={mix},setpts=PTS-STARTPTS[{n}tail]")
    denominator = 2 * mix + 1
    j = 0
    if use_a:
        lines.append(f"[{n}al{j}][{n}bf{j}]blend=all_expr='A*({2 * mix + 1}-N)/{denominator}+B*N/{denominator}'[{n}m0]")
        j += 1
    if use_b:
        lines.append(f"[{n}al{j}][{n}bf{j}]blend=all_expr='A*({mix + 1}-N)/{denominator}+B*({mix}+N)/{denominator}'[{n}m1]")
    out_a = out_b = None
    if use_a:
        lines.append(f"[{n}head][{n}m0]concat=n=2:v=1:a=0[{n}A]" if head else f"[{n}m0]null[{n}A]")
        out_a = f"[{n}A]"
    if use_b:
        lines.append(f"[{n}m1][{n}tail]concat=n=2:v=1:a=0[{n}B]" if tail else f"[{n}m1]null[{n}B]")
        out_b = f"[{n}B]"
    return lines, out_a, out_b


def apply_dissolves(
    g: list[str], labels: list[str], frames: list[int], at: int, cuts: Mapping[int, int] | frozenset[int], tag: str,
    drop_first: bool = False, drop_last: bool = False,
) -> list[str]:  # fmt: skip
    """Dissolve the joins of consecutive runs (output frame of each join in ``cuts``). ``drop_first`` / ``drop_last``:
    the first / last run is a single neighbouring frame read only for its join, and is not part of the result."""
    labels = list(labels)
    pos = at
    last = len(labels) - 2
    for k in range(len(labels) - 1):
        pos += frames[k]
        if pos in cuts:
            keep = "b" if drop_first and k == 0 else "a" if drop_last and k == last else "both"
            mix = int(cuts[pos]) if isinstance(cuts, Mapping) else 1
            lines, la, lb = dissolve_pair(labels[k], labels[k + 1], frames[k], f"{tag}d{k}_", frames[k + 1], keep, mix)
            g += lines
            labels[k] = la or labels[k]
            labels[k + 1] = lb or labels[k + 1]
    return labels[int(drop_first) : len(labels) - int(drop_last)]


def _labels(chain: str, prefix: str) -> str:
    return re.sub(r"\[(\w+)\]", lambda m: f"[{prefix}{m.group(1)}]", chain)


def _esc(p: str | Path) -> str:
    return str(p).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def ass_filter(ass: Path, fontsdir: str | None) -> str:
    return f"ass='{_esc(ass)}'" + (f":fontsdir='{_esc(fontsdir)}'" if fontsdir else "")


def run_chain(
    inp: str,
    start: int,
    frames: int,
    fps: float,
    out: str,
    colour: Colour | None = None,
    *,
    tail_clone: int = TAIL_CLONE,
) -> str:
    """``[inp]`` -> exactly ``frames`` frames from index ``start`` of the CFR stream -> ``[out]`` (PTS from 0).

    ``tpad`` clones the last frame through the caller's delay-aware tail allowance so a run that ends on or just past
    the file's last frame is never short;
    ``colour`` tags the frames with the master's colour (and converts full range to limited)."""
    tag = f",{colour.tag()}" if colour else ""
    return (
        f"[{inp}]{cfr_filter(fps)},tpad=stop_mode=clone:stop={max(0, int(tail_clone))},"
        f"trim=start_pts={start}:end_pts={start + frames},setpts=PTS-STARTPTS{tag}[{out}]"
    )


def output_pts(rate: str, f0: int) -> str:
    """Frame N of a window that starts on output frame ``f0`` is stamped with its output time (captions, overlays)."""
    return f"setpts=(N+{f0})/({rate})/TB"


EASE_STEPS = 6  # an eased fade is this many linear pieces through the smoothstep curve


def ease_knots(t0: float, d: float, kind: str, steps: int = EASE_STEPS) -> list[tuple[float, float]]:
    """``(time, alpha)`` knots of a smoothstep fade over ``[t0, t0 + d]`` (``kind`` ``in`` rises 0 -> 1, ``out`` falls)."""
    out = []
    for k in range(steps + 1):
        x = k / steps
        v = 3 * x * x - 2 * x**3
        out.append((t0 + d * x, v if kind == "in" else 1 - v))
    return out


def _eased(t0: float, d: float, kind: str) -> str:
    """Linear ``fade`` pieces, each enabled over its own stretch only, that together follow ``ease_knots``: outside
    its stretch a piece passes the frame through, so exactly one piece shapes the alpha at any time. The first fade-in
    piece also covers everything before the fade (transparent), the last fade-out piece everything after it."""
    ks = ease_knots(t0, d, kind)
    spans = []
    for (ta, va), (tb, vb) in zip(ks, ks[1:]):
        slope = abs(vb - va) / (tb - ta)
        st = ta - (va if kind == "in" else 1 - va) / slope
        spans.append((ta, va, tb, vb, slope, st))
    if any(st < 0 for _ta, _va, _tb, _vb, _slope, st in spans):
        # ffmpeg rejects a negative fade start. This happens only for a smooth fade at the very beginning of the
        # timeline, whose later chord mathematically intercepts before zero; use one legal linear fade there.
        return f",fade=t={kind}:st={t0:.6f}:d={d:.6f}:alpha=1"
    out = ""
    n = len(ks) - 1
    for k, (ta, _va, tb, _vb, slope, st) in enumerate(spans):
        if kind == "in" and k == 0:
            en = f"lt(t,{tb:.6f})"
        elif kind == "out" and k == n - 1:
            en = f"gte(t,{ta:.6f})"
        else:
            en = f"gte(t,{ta:.6f})*lt(t,{tb:.6f})"
        out += f",fade=t={kind}:st={st:.6f}:d={1 / slope:.6f}:alpha=1:enable='{en}'"
    return out


def fade_filters(o: dict) -> str:
    """Alpha fades of an overlay (``fade = {in, out}`` seconds, inside ``[out0, out1)``), in output time: a crossfade
    with what lies under it; ``ease = "smooth"`` follows a smoothstep curve (``_eased``) instead of a straight line.
    "" without fades, so every other overlay's graph is unchanged."""
    fd = o.get("fade") or {}
    a, b = float(fd.get("in") or 0), float(fd.get("out") or 0)
    smooth = fd.get("ease") == "smooth"
    out = ""
    if a > 0:
        t0 = float(o["out0"])
        out += _eased(t0, a, "in") if smooth else f",fade=t=in:st={t0:.6f}:d={a:.6f}:alpha=1"
    if b > 0:
        t0 = float(o["out1"]) - b
        out += _eased(t0, b, "out") if smooth else f",fade=t=out:st={t0:.6f}:d={b:.6f}:alpha=1"
    return out


STILL_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _is_still(path: str) -> bool:
    return Path(path).suffix.lower() in STILL_SUFFIXES


def _input(path: str, start: int, fps: float) -> list[str]:
    t = start / fps - SEEK_MARGIN_S
    return (["-ss", f"{t:.6f}"] if t > 1.0 else []) + ["-i", path]


def compose_window(w: Window, sources: WindowSources, ass: Path | None, enc: EncoderChoice, dst: Path) -> None:
    """Write window ``w`` as exactly ``w.frames`` frames: base, picture-in-picture, overlays, then captions last."""
    S, n = sources, w.frames
    W, H, fps = S.width, S.height, S.fps
    inputs: list[list[str]] = []
    g: list[str] = []

    def add(path: str, start: int = 0, still: bool = False) -> int:
        # a still image is looped at the output rate (no seek: every frame is the same picture)
        inputs.append(["-loop", "1", "-framerate", S.rate, "-i", path] if still else _input(path, start, fps))
        return len(inputs) - 1

    def picture(which: str, per_run: str | Callable[[int, int], str]) -> str:
        # A window that intersects a crossfade reads the whole crossfade; it is trimmed back after the mix. This also
        # makes a many-frame dissolve identical whether an overlay split put its cut on a window boundary or inside it.
        lo, hi = w.f0, w.f1
        if which == "base" and S.dissolves:
            spans = S.dissolves.items() if isinstance(S.dissolves, Mapping) else ((f, 1) for f in S.dissolves)
            spans = list(spans)
            changed = True
            while changed:
                changed = False
                for cut, side in spans:
                    if int(cut) - int(side) < hi and lo < int(cut) + int(side):
                        nlo, nhi = min(lo, int(cut) - int(side)), max(hi, int(cut) + int(side))
                        changed = changed or (nlo, nhi) != (lo, hi)
                        lo, hi = nlo, nhi
        runs = S.runs(which, lo, hi)
        if sum(r.frames for r in runs) != hi - lo:
            raise StageFailed(f"window {w.f0}-{w.f1}: the {which} runs cover {sum(r.frames for r in runs)} of {hi - lo} frames")
        labels, counts = [], []
        at = lo
        for k, r in enumerate(runs):  # per run: exact frames, then the plan (fit, LUT...) to a common W x H for concat
            i, pfx = add(r.path, r.start), f"{which}{k}_"
            g.append(run_chain(f"{i}:v", r.start, r.frames, fps, f"{pfx}in", S.col, tail_clone=r.tail_clone))
            g.append(_labels(per_run(at, r.frames) if callable(per_run) else per_run, pfx))
            labels.append(f"[{pfx}out]")
            counts.append(r.frames)
            at += r.frames
        if which == "base" and S.dissolves:  # cut covers: the camera picture never dissolves
            labels = apply_dissolves(g, labels, counts, lo, S.dissolves, "base")
        joined = "".join(labels)
        if len(labels) > 1:
            g.append(f"{joined}concat=n={len(labels)}:v=1:a=0[{which}c]")
        else:
            g.append(f"{joined}null[{which}c]")
        trim = f"trim=start_frame={w.f0 - lo}:end_frame={w.f1 - lo},setpts=PTS-STARTPTS," if (lo, hi) != (w.f0, w.f1) else ""
        g.append(f"[{which}c]{trim}{output_pts(S.rate, w.f0)}[{which}]")
        return which

    pre = "".join("," + f for f in S.pre)
    blurs = [i for i in w.overlays if i in S.redact]
    head, last = [], "in"  # redaction blurs run on the source picture, before the plan and the fit
    if blurs:
        if not S.src_size:
            raise StageFailed("redaction boxes need the source size", kind="internal", fix="re-run the ingest stage")
        for k, oid in enumerate(blurs):
            head += redact_mod.blur_filters(last, f"rb{k}", S.redact[oid]["box"], *S.src_size, f"rd{k}")
            last = f"rb{k}"

    def base_chain(at: int, frames: int) -> str:  # the move (if any) after the plan, before the fit's one scale
        mv = move_filter(S.moves, at, frames)
        return (
            ";".join([*head, f"[{last}]null{pre}{',' + mv if mv else ''}[pre]"])
            + ";"
            + fit_chain(S.fit, *(S.base_size or (W, H))).replace("[in]", "[pre]")
        )

    cur = picture("base", base_chain)
    if S.post:
        g.append(f"[{cur}]" + ",".join(S.post) + "[post]")
        cur = "post"
    if S.cam and S.pip:
        pp = S.pip
        cw = int(W * pp["size"]) // 2 * 2
        m = int(W * pp["margin"])
        x = f"W-w-{m}" if pp["corner"].endswith("right") else f"{m}"
        y = f"H-h-{m}" if pp["corner"].startswith("bottom") else f"{m}"
        cam = picture("cam", f"[in]scale={cw}:-2:flags=lanczos,setsar=1[out]")
        g.append(f"[{cur}][{cam}]overlay={x}:{y}:eof_action=pass[pip]")
        cur = "pip"
    for k, oid in enumerate(i for i in w.overlays if i not in S.redact):
        o = S.overlays[oid]
        plate = o.get("plate") or {}
        if plate:
            sigma = float(plate.get("blur") or 0.0)
            dim = float(plate.get("dim") or 0.0)
            gain = max(0.0, 1.0 - dim)
            blur = f",gblur=sigma={sigma:.3f}:steps=2" if sigma > 0 else ""
            g.append(f"[{cur}]colorchannelmixer=rr={gain:.4f}:gg={gain:.4f}:bb={gain:.4f}{blur}[plate{k}]")
            cur = f"plate{k}"
        clip = o.get("clip")
        if not clip or not Path(clip).exists():
            raise StageFailed(f"overlay {oid!r}: clip {clip!r} not found", fix="re-run the stage that registered the overlay")
        k0 = w.f0 - round(float(o["out0"]) * fps)  # the overlay's own frame 0 sits on its out0 (PTS shift)
        i = add(str(clip), k0, still=_is_still(str(clip)))
        box = o.get("box") or {"x": 0, "y": 0, "w": 1, "h": 1}
        bw, bh = max(2, round(float(box["w"]) * W / 2) * 2), max(2, round(float(box["h"]) * H / 2) * 2)
        bx, by = round(float(box["x"]) * W), round(float(box["y"]) * H)
        g.append(
            f"[{i}:v]{cfr_filter(fps)},trim=start_pts={k0}:end_pts={k0 + n},{output_pts(S.rate, w.f0)},"
            f"scale={bw}:{bh}:flags=lanczos:{S.col.to_rgb_overlay()},format=yuva420p{fade_filters(o)}[ov{k}]"
        )
        g.append(f"[{cur}][ov{k}]overlay={bx}:{by}:eof_action=pass:format=auto[c{k}]")
        cur = f"c{k}"
    tail = [ass_filter(ass, S.fontsdir)] if ass is not None else []  # captions last, in output time
    tail.append(f"format={enc.pix_fmt or S.pix_fmt}")
    g.append(f"[{cur}]" + ",".join(tail) + "[v]")
    dst.parent.mkdir(parents=True, exist_ok=True)
    gf = dst.with_suffix(".filter")
    gf.write_text(";\n".join(g))
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    cmd = ["ffmpeg", "-v", "error", "-y", "-copyts", "-start_at_zero"]
    for i in inputs:
        cmd += i
    cmd += [filter_script_flag(), str(gf), "-map", "[v]", "-an", *enc.cargs, *S.col.args()]
    cmd += ["-pix_fmt", enc.pix_fmt or S.pix_fmt, "-fps_mode", "passthrough", "-frames:v", str(n), str(tmp)]
    r = ff.ffmpeg(cmd)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"window {w.f0}-{w.f1} failed:\n{r.stderr[-1500:]}")
    got = count_frames(tmp)
    if got != n:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"window {w.f0}-{w.f1}: wrote {got} frames, the plan needs {n}", kind="gate_failed")
    tmp.replace(dst)


def concat_windows(parts: list[tuple[Path, int]], fps: float, dst: Path) -> None:
    """Join the lossless parts: an ffconcat list (``dst``) with each part's explicit duration (frames / fps), read by
    the delivery encode as one stream (no joined copy on disk). Every part's frame count is checked first."""
    lines = ["ffconcat version 1.0"]
    for p, frames in parts:
        got = count_frames(p)
        if got != frames:
            raise StageFailed(f"{Path(p).name} has {got} frames, the plan needs {frames}", kind="gate_failed")
        lines += [f"file '{str(Path(p).resolve())}'".replace("\\", "/"), f"duration {frames / fps:.9f}"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(dst)


def soften_part_join(
    a: Path,
    na: int,
    b: Path,
    nb: int,
    mix: int,
    fps: float,
    enc: EncoderChoice,
    col: Colour,
    dst_a: Path,
    dst_b: Path,
) -> int:
    """Crossfade a butt join in place: each side keeps its frame count, and ``2 * mix`` frames share the dissolve."""
    mix = max(1, min(int(mix), na, nb))
    den = 2 * mix + 1
    graphs = (
        (
            f"[0:v]split=2[h][t];[h]trim=end_frame={na - mix},setpts=PTS-STARTPTS[head];"
            f"[t]trim=start_frame={na - mix},setpts=PTS-STARTPTS[at];"
            f"[1:v]trim=end_frame={mix},setpts=PTS-STARTPTS[bh];"
            f"[at][bh]blend=all_expr='A*({2 * mix}-N)/{den}+B*(N+1)/{den}'[m];"
            f"[head][m]concat=n=2:v=1:a=0[v]"
            if na > mix
            else f"[1:v]trim=end_frame={mix},setpts=PTS-STARTPTS[bh];[0:v][bh]blend=all_expr='A*({2 * mix}-N)/{den}+B*(N+1)/{den}'[v]"
        ),
        (
            f"[0:v]trim=start_frame={na - mix},setpts=PTS-STARTPTS[at];"
            f"[1:v]split=2[h][t];[h]trim=end_frame={mix},setpts=PTS-STARTPTS[bh];"
            f"[t]trim=start_frame={mix},setpts=PTS-STARTPTS[tail];"
            f"[at][bh]blend=all_expr='A*({mix}-N)/{den}+B*({mix + 1}+N)/{den}'[m];"
            f"[m][tail]concat=n=2:v=1:a=0[v]"
            if nb > mix
            else f"[0:v]trim=start_frame={na - mix},setpts=PTS-STARTPTS[at];[at][1:v]blend=all_expr='A*({mix}-N)/{den}+B*({mix + 1}+N)/{den}'[v]"
        ),
    )
    rate = fps_rational(fps)
    for graph, dst, frames in zip(graphs, (dst_a, dst_b), (na, nb), strict=True):
        graph = graph.rsplit("[v]", 1)[0] + "[joined];[joined]" + cfr_filter(fps)
        graph += f",tpad=stop_mode=clone:stop=2,trim=end_frame={frames},setpts=N/({rate.numerator}/{rate.denominator})/TB[v]"
        tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(a), "-i", str(b), "-filter_complex", graph, "-map", "[v]"]
        cmd += [
            "-an",
            "-frames:v",
            str(frames),
            *enc.cargs,
            *col.args(),
            "-pix_fmt",
            enc.pix_fmt or "yuv420p",
            "-r",
            f"{rate.numerator}/{rate.denominator}",
            str(tmp),
        ]
        res = ff.ffmpeg(cmd)
        if res.returncode != 0:
            tmp.unlink(missing_ok=True)
            raise StageFailed(f"softening insert join {a.name}/{b.name} failed:\n{res.stderr[-1500:]}")
        if count_frames(tmp) != frames:
            tmp.unlink(missing_ok=True)
            raise StageFailed(f"softening insert join changed {dst.name}'s frame count", kind="gate_failed")
        tmp.replace(dst)
    return mix


def conform_bumper(src: Path, sources: WindowSources, enc: EncoderChoice, dst: Path) -> int:
    """An intro/outro clip as a lossless part like the windows: plan size (fit inside, padded), exact rate, the master's
    colour and pixel format. A YUV clip is converted from its own matrix (its tags, or the HD/SD convention when
    untagged), an RGB one with the master's. Returns its frame count (counted, not assumed)."""
    S = sources
    planned = conformed_frame_count(src, S.fps)
    W, H = S.width, S.height
    vs = video_stream(probe(src)) or {}
    conv = S.col.to_rgb_overlay()
    if str(vs.get("pix_fmt", "")).startswith(("yuv", "nv", "p0", "p2")):  # YUV in: read it with its own matrix and range
        own = output_colour(vs)  # tagged, or BT.709 for HD / BT.601 for SD when untagged (as the master decides)
        conv = f"in_color_matrix={own.matrix}:in_range={'pc' if own.src_range == 'pc' else 'tv'}:{conv}"
    vf = (
        f"{cfr_filter(S.fps)},trim=end_frame={planned},setpts=N/({S.rate})/TB,"
        f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos:{conv},"
        f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,{S.col.setparams()},"
        f"format={enc.pix_fmt or S.pix_fmt}"
    )
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0:v:0", "-vf", vf, "-an", *enc.cargs, *S.col.args()]
    cmd += ["-pix_fmt", enc.pix_fmt or S.pix_fmt, "-fps_mode", "passthrough", "-frames:v", str(planned), str(tmp)]
    r = ff.ffmpeg(cmd)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"conforming {src.name} failed:\n{r.stderr[-1500:]}")
    n = count_frames(tmp)
    if n <= 0:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"{src.name} has no video frames")
    if n != planned:
        tmp.unlink(missing_ok=True)
        raise StageFailed(
            f"conforming {src.name} wrote {n} frames; the shared CFR count is {planned}",
            kind="gate_failed",
        )
    tmp.replace(dst)
    return n


def hold_frame(one: Path, dst: Path, frames: int, fps: float, enc: EncoderChoice, col: Colour) -> None:
    """``frames`` copies of the single frame in ``one``, as a lossless part like the windows (the lead-in hold)."""
    r = fps_rational(fps)
    rate = f"{r.numerator}/{r.denominator}"
    vf = f"loop=loop={frames - 1}:size=1:start=0,setpts=N/({rate})/TB"
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(one), "-vf", vf, "-an", "-frames:v", str(frames), *enc.cargs, *col.args()]
    res = ff.ffmpeg([*cmd, "-pix_fmt", enc.pix_fmt or "yuv420p", "-r", rate, str(tmp)])
    if res.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"holding the first frame failed:\n{res.stderr[-1500:]}")
    if count_frames(tmp) != frames:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"the held first frame has the wrong length (need {frames} frames)")
    tmp.replace(dst)


def join_audio(segments: list[tuple], fps: float, dst: Path, channels: int = 1) -> None:
    """PCM audio for the whole master: each segment (a bumper's audio, the finished mix; None = silence) padded or cut
    to exactly its frames' duration, sample boundaries placed cumulatively so nothing drifts. Encoded once later."""
    sr = 48000
    layout = "stereo" if channels >= 2 else "mono"
    cmd = ["ffmpeg", "-v", "error", "-y"]
    g, labels, done, k = [], [], 0, 0
    total = 0
    for segment in segments:
        path, frames = segment[:2]
        start_frame = int(segment[2]) if len(segment) > 2 else 0
        total += frames
        end = round(total * sr / fps)
        ns, done = end - done, end
        if path is not None and audio_streams(probe(path)):
            cmd += ["-i", str(path)]
        else:
            cmd += ["-f", "lavfi", "-i", f"anullsrc=r={sr}:cl={layout}"]
        start_sample = round(start_frame * sr / fps)
        g.append(
            f"[{k}:a]aresample={sr},aformat=sample_fmts=flt:sample_rates={sr}:channel_layouts={layout},"
            f"apad,atrim=start_sample={start_sample}:end_sample={start_sample + ns},asetpts=N/SR/TB[a{k}]"
        )
        labels.append(f"[a{k}]")
        k += 1
    g.append("".join(labels) + f"concat=n={k}:v=0:a=1[a]")
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    r = ff.ffmpeg([*cmd, "-filter_complex", ";".join(g), "-map", "[a]", "-c:a", "pcm_f32le", str(tmp)])
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"joining the audio failed:\n{r.stderr[-1500:]}")
    tmp.replace(dst)


def trim_audio(src: Path, start: float, frames: int, fps: float, dst: Path) -> None:
    """Cut one output-frame range from ``src`` to PCM, padding its tail so delivery gets exactly ``frames / fps``.

    Showcase uses this beside :func:`compose_window`: picture keeps its original output timestamps while the selected
    audio range starts at zero for the range delivery encode.
    """
    duration = frames / fps
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    dst.parent.mkdir(parents=True, exist_ok=True)
    result = ff.ffmpeg(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-ss",
            f"{start:.9f}",
            "-i",
            str(src),
            "-af",
            f"apad,atrim=end={duration:.9f},asetpts=N/SR/TB",
            "-c:a",
            "pcm_f32le",
            str(tmp),
        ]
    )
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"trimming {src.name} for a render range failed:\n{result.stderr[-1500:]}")
    tmp.replace(dst)


def edge_fades(fade_in: float, fade_out: float, start_s: float, edit_s: float) -> list[str]:
    """The picture fade-up and fade-down of the edit (``edl.json`` ``fade_in_s`` / ``fade_out_s``: the source had no room
    for the lead-in or tail beat), as ffmpeg filters on the output timeline: the edit runs ``start_s`` (an intro before it)
    for ``edit_s`` seconds. Empty when both are 0."""
    out = []
    if fade_in > 0:
        out.append(f"fade=t=in:st={start_s:.6f}:d={min(fade_in, edit_s / 2):.6f}")
    if fade_out > 0:
        d = min(fade_out, edit_s / 2)
        out.append(f"fade=t=out:st={start_s + edit_s - d:.6f}:d={d:.6f}")
    return out


def encode_delivery(
    src: Path,
    audio: Path,
    enc: EncoderChoice,
    dst: Path,
    *,
    fps: float,
    frames: int,
    audio_bitrate: str = "384k",
    colour: Colour | None = None,
    fades: list[str] | None = None,
) -> None:
    """The single lossy encode: the lossless picture (an ffconcat list of parts, or one file), re-stamped on the
    exact CFR grid, plus the finished audio padded or cut to the picture's duration; colour tags on the output.
    ``fades``: ``edge_fades`` filters, applied on the re-stamped picture."""
    r = fps_rational(fps)
    rate = f"{r.numerator}/{r.denominator}"
    vf = [f"setpts=N/({rate})/TB", *(fades or []), "format=yuv420p", *enc.vf_tail]
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    demux = ["-f", "concat", "-safe", "0"] if Path(src).suffix == ".ffconcat" else []
    cmd = ["ffmpeg", "-v", "error", "-y", *enc.pre, *demux, "-i", str(src), "-i", str(audio), "-map", "0:v", "-map", "1:a"]
    cmd += ["-vf", ",".join(vf), *enc.cargs, *(colour.args() if colour else []), "-r", rate, "-frames:v", str(frames)]
    cmd += ["-af", "apad", "-c:a", "aac", "-b:a", audio_bitrate, "-ar", "48000", "-ac", "2", "-t", f"{frames / float(r):.6f}"]
    cmd += ["-movflags", "+faststart", str(tmp)]
    res = ff.ffmpeg(cmd)
    if res.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"delivery encode with {enc.encoder} failed:\n{res.stderr[-1500:]}")
    tmp.replace(dst)
