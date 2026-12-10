"""Build a deterministic layer-by-layer reel from a passed run's stage outputs."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contract import RushesError
from .range_cache import DEFAULT_MAX_GB, RangeCache, default_root
from .timeline import intro_frame_range, output_fps
from .util import fhash, jsave

LABEL_HOLD = 0.8
TRANSITION = 0.25
MIN_WINDOW = 3.0


@dataclass(frozen=True)
class Layer:
    id: str
    label: str
    # Cumulative stage switches. ``stages.skip.<stage>`` denotes membership in the real ``stages.skip`` profile key.
    enable: dict[str, bool]


_STAGES = (
    "cut",
    "audio",
    "captions",
    "moves",
    "matte",
    "skin",
    "bokeh",
    "camoverlay",
    "broll",
    "graphics",
    "chapterstrip",
    "sfx",
)


def _switches(*enabled: str) -> dict[str, bool]:
    on = set(enabled)
    return {f"stages.skip.{stage}": stage in on for stage in _STAGES}


LAYERS: tuple[Layer, ...] = (
    Layer("raw", "Raw", _switches()),
    Layer("cuts", "Cuts + fillers", _switches("cut")),
    Layer("audio", "Audio mastered", _switches("cut", "audio")),
    Layer("captions", "Captions", _switches("cut", "audio", "captions")),
    Layer("moves", "Camera moves", _switches("cut", "audio", "captions", "moves")),
    Layer(
        "matte",
        "Matte + bokeh + camera overlay",
        _switches("cut", "audio", "captions", "moves", "matte", "skin", "bokeh", "camoverlay"),
    ),
    Layer(
        "graphics",
        "Graphics + B-roll",
        _switches(
            "cut", "audio", "captions", "moves", "matte", "skin", "bokeh", "camoverlay", "broll", "graphics", "chapterstrip"
        ),
    ),
    Layer("soundscape", "Soundscape (SFX + music + ambience)", _switches(*_STAGES)),
    Layer("final", "Final", _switches(*_STAGES)),
)


@dataclass(frozen=True)
class Window:
    layer: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def _flat(values: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flat(value, name + "."))
        else:
            out[name] = value
    return out


def layers_for(profile_dict: dict[str, Any], requested: list[str] | tuple[str, ...] | str | None) -> list[Layer]:
    """Return requested layers in canonical order, omitting features switched off in the run profile."""
    profile = _flat(profile_dict)
    skip = set(profile.get("stages.skip") or [])
    if isinstance(requested, str):
        requested = [part.strip() for part in requested.split(",") if part.strip()]
    wanted = set(requested or (layer.id for layer in LAYERS))
    known = {layer.id for layer in LAYERS}
    unknown = sorted(wanted - known)
    if unknown:
        raise RushesError(
            "usage",
            f"unknown showcase layer(s): {', '.join(unknown)}",
            fix="choose from " + ", ".join(layer.id for layer in LAYERS),
        )

    def stage_on(stage: str, key: str | None = None, default: bool = True) -> bool:
        return stage not in skip and bool(profile.get(key or f"{stage}.enabled", default))

    available = {
        "raw": True,
        "cuts": stage_on("cut"),
        "audio": stage_on("audio"),
        "captions": stage_on("captions") and bool(profile.get("captions.burn", True)),
        "moves": (
            stage_on("moves")
            and profile.get("moves.style", "subtle") != "off"
            and float(profile.get("moves.max_per_min", 1) or 0) > 0
        ),
        "matte": any(stage_on(name, default=False) for name in ("matte", "bokeh", "camoverlay")),
        "graphics": any(stage_on(name, default=(name == "broll")) for name in ("graphics", "broll")),
        "soundscape": any(
            profile.get(key, off) not in (off, "", None, False)
            for key, off in (("sound.music", "none"), ("sound.ambience", "none"))
        )
        or (stage_on("sfx") and profile.get("sound.sfx", "off") not in ("off", "", None, False)),
        "final": True,
    }
    return [layer for layer in LAYERS if layer.id in wanted and available[layer.id]]


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _payload(doc: Any, name: str) -> Any:
    return doc.get(name, doc) if isinstance(doc, dict) else doc


def _ass_seconds(value: str) -> float:
    fields = value.strip().split(":")
    if len(fields) != 3:
        return 0.0
    return int(fields[0]) * 3600 + int(fields[1]) * 60 + float(fields[2])


def _ass_events(path: Path) -> list[float]:
    out: list[float] = []
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        if not line.startswith("Dialogue:"):
            continue
        fields = line.split(",", 3)
        if len(fields) >= 3:
            out.extend((_ass_seconds(fields[1]), _ass_seconds(fields[2])))
    return out


def _timed_values(value: Any) -> list[float]:
    out: list[float] = []
    if isinstance(value, dict):
        for key in ("out0", "out1", "t0", "t1", "t", "time", "start", "end"):
            got = value.get(key)
            if isinstance(got, int | float) and not isinstance(got, bool):
                out.append(float(got))
        for item in value.values():
            if isinstance(item, dict | list):
                out.extend(_timed_values(item))
    elif isinstance(value, list):
        for item in value:
            out.extend(_timed_values(item))
    return out


def _content_runtime(edl: dict) -> float:
    """EDL duration available to a partial render, without an after-hook intro or delivery-only padding/bumpers."""
    fps = output_fps(edl)
    total = round(float(edl.get("runtime") or 0.0) * fps)
    span = intro_frame_range(edl)
    return (total - (span[1] - span[0] if span else 0)) / fps


def _content_time(edl: dict, value: float) -> float | None:
    """Map one EDL-timeline event to the showcase's intro-free content timeline."""
    span = intro_frame_range(edl)
    if span is None:
        return value
    fps = output_fps(edl)
    frame = value * fps
    if frame < span[0]:
        return value
    if frame >= span[1]:
        return value - (span[1] - span[0]) / fps
    return None


def _timeline_frame(edl: dict, content_frame: int, *, end: bool = False) -> int:
    """Map an intro-free content boundary back to the frame-exact EDL timeline used by ``window_path``."""
    span = intro_frame_range(edl)
    if span is not None and (content_frame > span[0] or (content_frame == span[0] and not end)):
        return content_frame + span[1] - span[0]
    return content_frame


def _events(run: Path, edl: dict, layer: str) -> list[float]:
    pieces = list(edl.get("pieces") or [])
    cuts = [float(p.get("out0") or 0) for p in pieces[1:]]
    sentences = _timed_values(_json(run / "work" / "sentences.json"))
    captions = _ass_events(run / "work" / "captions.ass")
    moves_doc = _json(run / "work" / "moves.json")
    fps = float(moves_doc.get("fps") or edl.get("out_fps") or edl.get("fps") or 30)
    moves = [float(v) / fps for m in moves_doc.get("moves") or [] for v in (m.get("f0", 0), m.get("f1", 0))]
    graphics = _timed_values(_json(run / "work" / "broll.json"))
    for path in sorted((run / "work" / "overlays").glob("*.json")):
        if path.stem in ("graphics", "broll"):
            graphics.extend(_timed_values(_json(path)))
    matte: list[float] = []
    for name in ("matte", "bokeh", "camoverlay"):
        matte.extend(_timed_values(_json(run / "work" / f"{name}.json")))
        matte.extend(_timed_values(_json(run / "work" / "overlays" / f"{name}.json")))
    sound = _timed_values(_json(run / "work" / "audio.json")) + _timed_values(_json(run / "work" / "sfx.json"))
    by_layer = {
        "raw": cuts,
        "cuts": cuts,
        "audio": cuts + sentences,
        "captions": captions or sentences,
        "moves": moves,
        "matte": matte,
        "graphics": graphics,
        "soundscape": sound + sentences,
        "final": cuts + sentences + captions + moves + matte + graphics + sound,
    }
    runtime = _content_runtime(edl)
    mapped = (_content_time(edl, t) for t in by_layer.get(layer, []))
    return sorted(t for t in mapped if t is not None and 0 <= t <= runtime)


def _best_window(events: list[float], runtime: float, duration: float) -> tuple[float, float]:
    duration = min(duration, runtime)
    if duration <= 0:
        return 0.0, 0.0
    starts = {0.0, max(0.0, runtime - duration)}
    for event in events:
        starts.add(min(max(0.0, event), runtime - duration))
        starts.add(min(max(0.0, event - duration / 2), runtime - duration))
    ranked = []
    for start in starts:
        end = start + duration
        score = sum(start <= event <= end for event in events)
        ranked.append((-score, round(start, 6)))
    start = min(ranked)[1]
    return start, round(start + duration, 6)


def pick_windows(run_dir: Path, layers: list[Layer], length: int | float) -> list[Window]:
    """Distribute the assembled target length over deterministic high-change windows."""
    run = Path(run_dir)
    edl_doc = _json(run / "work" / "edl.json")
    edl = _payload(edl_doc, "edl")
    if not isinstance(edl, dict) or not edl.get("pieces"):
        raise RushesError("usage", "showcase needs work/edl.json from a finished run", fix="run `rushes run` through qa first")
    runtime = _content_runtime(edl)
    if runtime <= 0:
        raise RushesError("usage", "work/edl.json has no positive runtime", fix="re-run the cut stage")
    count = len(layers)
    clip_total = float(length) - count * LABEL_HOLD + max(0, count - 1) * TRANSITION
    minimum = count * MIN_WINDOW
    maximum = count * runtime
    if clip_total < minimum:
        raise RushesError(
            "usage",
            f"showcase cannot fit {length:g} seconds across {count} layers",
            fix=f"choose fewer layers or a length of at least {minimum + count * LABEL_HOLD - max(0, count - 1) * TRANSITION:g}",
        )
    if clip_total > maximum:
        possible = maximum + count * LABEL_HOLD - max(0, count - 1) * TRANSITION
        raise RushesError(
            "usage",
            f"showcase cannot reach {length:g} seconds with {count} layers from a {runtime:g}-second run",
            fix=f"choose more layers or a length no greater than {possible:g}",
        )
    duration = clip_total / count
    out = []
    for layer in layers:
        start, end = _best_window(_events(run, edl, layer.id), runtime, duration)
        out.append(Window(layer.id, start, end))
    return out


def _check_qa(run: Path) -> None:
    path = run / "out" / "qa.json"
    qa = _json(path)
    if not path.exists() or not isinstance(qa, dict) or qa.get("pass") is not True:
        failed = qa.get("failed") if isinstance(qa, dict) else []
        why = "is missing" if not path.exists() else f"failed its gates {failed or []}"
        raise RushesError(
            "gate_failed",
            f"showcase refused: out/qa.json {why}",
            stage="qa",
            file="out/qa.json",
            fix="re-run `rushes run` until qa passes, then build the showcase",
        )


def _profile(run: Path) -> dict[str, Any]:
    state = _json(run / "state.json")
    if isinstance(state.get("profile_values"), dict):
        return state["profile_values"]
    name = state.get("profile")
    if not isinstance(name, str) or not name:
        raise RushesError("usage", "state.json does not name the run profile", fix="pass a finished Rushes run folder")
    from .profiles import load  # noqa: PLC0415

    try:
        return load(name).values
    except Exception as exc:  # ProfileError is deliberately kept out of this module's import path
        raise RushesError(
            "usage",
            f"cannot load the run profile {name!r}: {exc}",
            fix="put that profile on the normal profile search path",
        ) from None


def _run_digest(run: Path) -> str:
    files = [run / "state.json", run / "out" / "master.mp4"]
    files += [p for p in sorted((run / "work").rglob("*")) if p.is_file() and p.suffix in (".json", ".ass")]
    files += [run / "out" / "master.json", run / "out" / "qa.json"]
    return fhash(files)


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _copy_run(src: Path, dst: Path) -> None:
    """Make a cheap private run copy. Hard links keep large stage outputs shared and read-only in practice."""

    def link_or_copy(source: str, target: str) -> str:
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
        return target

    shutil.copytree(src, dst, copy_function=link_or_copy, ignore=shutil.ignore_patterns(".lock"))


def _layer_values(original: dict[str, Any], layer: Layer) -> dict[str, Any]:
    values = _flat(original)
    skip = set(values.get("stages.skip") or [])
    for key, enabled in layer.enable.items():
        stage = key.removeprefix("stages.skip.")
        if not enabled:
            skip.add(stage)
            if f"{stage}.enabled" in values:
                values[f"{stage}.enabled"] = False
    values["stages.skip"] = sorted(skip)
    values["captions.burn"] = bool(values.get("captions.burn", True) and layer.enable["stages.skip.captions"])
    values["render.intro"] = ""
    values["render.outro"] = ""
    values["render.keep_mezzanine"] = True
    return values


def _replace_audio(run: Path, name: str) -> None:
    source, dest = run / "work" / name, run / "work" / "mix.wav"
    if source.is_file():
        dest.unlink(missing_ok=True)
        _copy_file(source, dest)


def _cache_key(cache: RangeCache, digest: str, layer: Layer, window: Window) -> str:
    from .cache import code_fingerprint  # noqa: PLC0415
    from .pipeline import tool_fingerprint  # noqa: PLC0415

    return cache.key(
        digest,
        round(window.start * 1000),
        round(window.end * 1000),
        f"rushes-showcase/1:{code_fingerprint('rushes.showcase')}:{tool_fingerprint('ffmpeg')}",
        {"layer": layer.id, "enable": layer.enable},
        engine="showcase",
    )


def render_layer(run_dir: Path, layer: Layer, window: Window, out: Path) -> Path:
    """Render one range through the normal window compositor in a private run copy with cumulative stage switches.

    Range engines still resolve their mezzanine pieces through ``range_cache``. The outer showcase cache means a
    repeated command never reaches this function.
    """
    from .artifacts import read_artifact  # noqa: PLC0415
    from .media import output_colour, probe, video_stream  # noqa: PLC0415
    from .pipeline import Ctx, mezzanine_writer  # noqa: PLC0415
    from .profiles import Profile  # noqa: PLC0415
    from .render.compose import trim_audio  # noqa: PLC0415
    from .stages.render import window_path  # noqa: PLC0415

    run, out = Path(run_dir), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    state = _json(run / "state.json")
    take = Path(str(state.get("take") or ""))
    if not take.is_dir():
        raise RushesError("usage", "state.json no longer points to the run's take folder", fix="restore the take folder")
    original = _profile(run)
    values = _layer_values(original, layer)
    with tempfile.TemporaryDirectory(prefix="rushes-showcase-", dir=run.parent) as temporary:
        copy = Path(temporary) / "run"
        _copy_run(run, copy)
        profile = Profile(str(state.get("profile") or "showcase"), Path("showcase.toml"), values)
        ctx = Ctx(take=take, outdir=copy, profile=profile, apply_take_profile=False)
        ing = read_artifact(ctx.w("ingest.json"), "ingest")
        edl = read_artifact(ctx.w("edl.json"), "edl")
        plan = read_artifact(ctx.w("picture.json"), "picture")
        fps = output_fps(edl, ing)
        content_range = (round(window.start * fps), round(window.end * fps))
        frame_range: tuple[int, int] | None = (
            _timeline_frame(edl, content_range[0]),
            _timeline_frame(edl, content_range[1], end=True),
        )
        if not layer.enable["stages.skip.moves"]:
            ctx.w("moves.json").unlink(missing_ok=True)
        if layer.id == "cuts":
            _replace_audio(copy, "voice_edit.wav")
        elif layer.id not in ("soundscape", "final", "raw"):
            _replace_audio(copy, "voice_bus.wav")
        if layer.id == "raw":
            pieces = list(edl.get("pieces") or [])
            timeline_start = frame_range[0] / fps
            piece = next(
                (p for p in pieces if float(p.get("out0", 0)) <= timeline_start < float(p.get("out1", 0))),
                pieces[0],
            )
            source_start = float(piece.get("src0") or 0) + max(0.0, timeline_start - float(piece.get("out0") or 0))
            frames = max(1, round(window.duration * fps))
            edl = {
                **{
                    key: value
                    for key, value in edl.items()
                    if key
                    not in {
                        "intro",
                        "lead_pad_s",
                        "tail_pad_s",
                        "master_offset_s",
                        "master_tail_s",
                        "fade_in_s",
                        "fade_out_s",
                    }
                },
                "runtime": frames / fps,
                "pieces": [
                    {
                        "rush": "main",
                        "src0": source_start,
                        "src1": source_start + frames / fps,
                        "out0": 0.0,
                        "out1": frames / fps,
                        "f0": 0,
                        "f1": frames,
                    }
                ],
            }
            plan = {**plan, "pre": []}
            ctx.w("moves.json").unlink(missing_ok=True)
            ctx.w("redact.json").unlink(missing_ok=True)
            raw_audio = ctx.w("voice.wav")
            if not raw_audio.is_file():
                raise RushesError("usage", "work/voice.wav is missing", fix="re-run ingest before building a showcase")
            trim_audio(raw_audio, source_start, frames, fps, ctx.w("mix.wav"))
            frame_range = None
        burn = bool(ctx.p("captions.burn", True)) and ctx.w("captions.ass").exists()
        ass = ctx.w("captions.ass") if burn else None
        colour = output_colour(video_stream(probe(ing["main"])))
        window_path(ctx, ing, edl, plan, ass, mezzanine_writer(ctx), colour, dst=out, frame_range=frame_range)
    return out


def _ass_label(path: Path, label: str, width: int, height: int, duration: float) -> None:
    safe = label.replace("{", "(").replace("}", ")").replace("\\", " ")
    end = max(1, round(duration * 100))
    stamp = f"0:{end // 6000:02d}:{end // 100 % 60:02d}.{end % 100:02d}"
    path.write_text(
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {width}\nPlayResY: {height}\n"
        "[V4+ Styles]\n"
        "Format: Name,Fontname,Fontsize,PrimaryColour,BackColour,Bold,Alignment,MarginL,MarginR,MarginV,BorderStyle,Outline,Shadow\n"
        f"Style: Label,Arial,{max(20, height // 28)},&H00FFFFFF,&H80000000,-1,7,28,28,28,3,1,0\n"
        "[Events]\nFormat: Layer, Start, End, Style, Text\n"
        f"Dialogue: 0,0:00:00.00,{stamp},Label,{safe}\n"
    )


def assemble(clips: list[Path], labels: list[str], out: Path) -> Path:
    """Burn a small ASS label into each clip and join them with a short audio/video crossfade."""
    if not clips or len(clips) != len(labels):
        raise RushesError("usage", "showcase assembly needs one label per clip")
    from .hardware import ENCODERS, EncoderChoice  # noqa: PLC0415
    from .media import probe, video_stream  # noqa: PLC0415
    from .render import ff  # noqa: PLC0415
    from .render.compose import _esc  # noqa: PLC0415

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    durations: list[float] = []
    filters: list[str] = []
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for i, (clip, label) in enumerate(zip(clips, labels, strict=True)):
        info = probe(clip)
        stream = video_stream(info)
        duration = float(info.get("format", {}).get("duration") or 0)
        durations.append(duration + LABEL_HOLD)
        ass = out.parent / f".{out.stem}-label-{i}.ass"
        _ass_label(ass, label, int(stream.get("width") or 1920), int(stream.get("height") or 1080), duration)
        cmd += ["-i", str(clip)]
        filters.append(f"[{i}:v]tpad=start_mode=clone:start_duration={LABEL_HOLD},ass='{_esc(ass)}'[lv{i}]")
        filters.append(f"[{i}:a]aresample=48000,adelay={round(LABEL_HOLD * 1000)}:all=1[la{i}]")
    video, audio = "lv0", "la0"
    elapsed = durations[0]
    for i in range(1, len(clips)):
        offset = max(0.0, elapsed - TRANSITION)
        filters.append(f"[{video}][lv{i}]xfade=transition=fade:duration={TRANSITION}:offset={offset:.6f}[xv{i}]")
        filters.append(f"[{audio}][la{i}]acrossfade=d={TRANSITION}[xa{i}]")
        video, audio = f"xv{i}", f"xa{i}"
        elapsed += durations[i] - TRANSITION
    choice = EncoderChoice.delivery("cpu", ENCODERS["cpu"]["h264"])
    tmp = out.with_name(f".{out.stem}.part{out.suffix}")
    cmd += [
        "-filter_complex",
        ";".join(filters),
        "-map",
        f"[{video}]",
        "-map",
        f"[{audio}]",
        *choice.cargs,
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    result = ff.ffmpeg(cmd)
    for ass in out.parent.glob(f".{out.stem}-label-*.ass"):
        ass.unlink(missing_ok=True)
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RushesError("stage_failed", f"showcase assembly failed: {result.stderr[-1000:]}", stage="render")
    os.replace(tmp, out)
    return out


def build_showcase(
    run_dir: Path,
    *,
    length: int = 75,
    requested: list[str] | tuple[str, ...] | str | None = None,
    out: Path | None = None,
) -> dict[str, Any]:
    """Plan, cache, render and assemble a showcase. Writes ``showcase.json`` beside the reel."""
    run = Path(run_dir).resolve()
    if not run.is_dir():
        raise RushesError("usage", f"run folder not found: {run}", fix="pass a folder containing state.json, work/ and out/")
    if not 60 <= int(length) <= 90:
        raise RushesError("usage", "showcase length must be from 60 to 90 seconds", fix="use --length 60 through 90")
    _check_qa(run)
    layers = layers_for(_profile(run), requested)
    if not layers:
        raise RushesError("usage", "no requested showcase layers are enabled in this run", fix="choose enabled layers")
    target = Path(out).resolve() if out else run / "out" / "showcase.mp4"
    if out is not None:
        for parent in (target.parent, *target.parents):
            if parent.name == "out" and (parent.parent / "state.json").is_file():
                raise RushesError(
                    "usage",
                    f"refusing showcase --out inside a run's out/ folder: {target}",
                    fix="write the showcase outside every run folder, or omit --out for the safe showcase.mp4 default",
                )
    windows = pick_windows(run, layers, length)
    clips_dir = run / "work" / "showcase"
    clips_dir.mkdir(parents=True, exist_ok=True)
    cache = RangeCache(default_root(), DEFAULT_MAX_GB)
    digest = _run_digest(run)
    clips: list[Path] = []
    records: list[dict[str, Any]] = []
    for layer, window in zip(layers, windows, strict=True):
        key = _cache_key(cache, digest, layer, window)
        cached = cache.get(key)
        hit = cached is not None and cached.is_file()
        clip = clips_dir / f"{layer.id}-{key.rpartition('/')[2]}.mp4"
        if hit:
            _copy_file(cached, clip)
        else:
            rendered = render_layer(run, layer, window, clip)
            if not rendered.is_file():
                raise RushesError("stage_failed", f"showcase renderer wrote no clip for {layer.id}", stage="render")
            stored = cache.put(key, rendered, meta={"layer": layer.id, "start": window.start, "end": window.end})
            _copy_file(stored, clip)
            cache.gc()
        clips.append(clip)
        records.append(
            {
                "layer": layer.id,
                "label": layer.label,
                "window": {"start": window.start, "end": window.end},
                "cache_hit": hit,
            }
        )
    assemble(clips, [layer.label for layer in layers], target)
    manifest = {
        "schema": "rushes.showcase/1",
        "file": str(target),
        "requested_length": int(length),
        "layers": records,
    }
    jsave(target.with_suffix(".json"), manifest)
    return manifest
