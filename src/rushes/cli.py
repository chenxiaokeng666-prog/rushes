"""rushes: raw footage in, finished video out.

  rushes run <take-dir> --profile talking-head      run the pipeline (cached; re-runs only what changed)
  rushes draft <take-dir> --profile talking-head    fast 480p/720p review proxy in work/draft/ (never out/)
  rushes status <take-dir> --profile talking-head   stage table
  rushes stages                                     the stages, their layer and the profile keys each reads
  rushes profile list|show|explain|diff|validate|new|suggest|schema
  rushes doctor                                     hardware, accelerators and installed tools
  rushes doctor sync <take-or-video> [--rush cam]   measure picture-to-voice lip sync
  rushes deps check|bump|docs                       component registry and update tracker
  rushes models list|fetch|path [id] [--core]       hash-verified model weights (fetch is the only download)
  rushes examples list|fetch <slug>                 list offline; fetch public media by size and sha256
  rushes review <take-dir> --profile ...            review pack for agents: strips at each cut, gate table
  rushes signoff cut|look|package|status <take-dir>  staged sign-off before the final render (review.signoff)
  rushes review-pack <take-dir> --profile ...       every decision of the edit with a stable id (work/draft/review.json)
  rushes feedback apply <take-dir> --profile ...    map <take>/feedback.json (decisions by id) onto edits.json
  rushes feedback save <take-dir> --file F          check a feedback file against the pack and write it (show reads it)
  rushes publish <take-dir> --profile ...           upload (private by default, read back)
  rushes cache info|gc [--max-gb N]                 the per-piece range cache of heavy engines; gc prunes it
  rushes tools install|status hyperframes           pinned Node tools (install is a network use; run never is)
  rushes showcase <run>                             deterministic layer-by-layer reel from a passed run

  rushes bench matte --clip PATH [--engines ...]    speed, memory, stability and halo per engine and backend

  rushes contract                                   the JSON contract: commands, flags, error kinds, exit codes
  rushes qa <take-dir> --profile ...                the QA verdict of a run (out/qa.json)
  rushes mcp [--list]                               the Rushes tools over MCP on stdio (spike; rushes[agent])
  rushes agent --prompt ... [--adapter claude-code] run your own logged-in agent CLI with the Rushes tools (spike)
  rushes serve [--root DIR] [--open]                local API + web UI on 127.0.0.1 (token; extra rushes[serve])

Every command takes --json: one envelope object on stdout, logs on stderr (see docs/agents.md).
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import traceback
from pathlib import Path

from . import __version__
from .contract import EXIT, RushesError, contract, emit, envelope
from .profiles import ProfileError


def _command(args: argparse.Namespace) -> str:
    action = getattr(args, "action", None)
    return f"{args.cmd} {action}" if action else args.cmd


def _events_on_stdout(raw: list[str]) -> bool:
    """``--events -``: stdout carries NDJSON events, so the envelope goes on one line, last."""
    return "--events=-" in raw or any(a == "--events" and b == "-" for a, b in zip(raw, raw[1:]))


def _out(args: argparse.Namespace, data: object, text: str, warnings: list[str] | None = None) -> None:
    if getattr(args, "json", False):
        compact = getattr(args, "events", None) == "-"
        emit(envelope(_command(args), True, data, warnings=warnings), compact=compact)  # type: ignore[arg-type]
    else:
        print(text)


def _outdir(take: Path, profile: str, out: str | None) -> Path:
    return Path(out).resolve() if out else (take / "_rushes" / profile)


def _load(args: argparse.Namespace):  # noqa: ANN202
    from .profiles import load  # noqa: PLC0415

    return load(args.profile, args.profile_path, getattr(args, "hardware", None), getattr(args, "set", None))


def cmd_run(args: argparse.Namespace) -> int:
    from .pipeline import STAGE_NAMES, Ctx, load_state, run  # noqa: PLC0415

    if getattr(args, "tier", "full") == "draft":
        if args.from_ or args.to or args.only or args.events or args.no_signoff:
            raise RushesError(
                "usage",
                "--tier draft runs its own stage set; --from, --to, --only, --events and --no-signoff are for the full tier",
                fix="drop them",
            )
        return cmd_draft(args)
    if args.height is not None:
        raise RushesError("usage", "--height is the draft proxy's height", fix="add --tier draft, or drop --height")
    take = Path(args.take).resolve()
    if not take.is_dir():
        raise RushesError("usage", f"take folder not found: {take}", fix="pass the folder that holds the take's video file")
    prof = _load(args)
    for s in (args.from_, args.to, *(args.only or [])):
        if s and s not in STAGE_NAMES:
            raise RushesError("usage", f"unknown stage {s}; stages: {' '.join(STAGE_NAMES)}", fix="use one of `rushes stages`")
    ctx = Ctx(take=take, outdir=_outdir(take, prof.name, args.out), profile=prof, no_signoff=args.no_signoff, serial=args.serial)
    from .profiles import warnings as profile_warnings  # noqa: PLC0415
    from .util import log  # noqa: PLC0415

    warns = profile_warnings(prof)
    for w in warns:
        log(f"profile warning: {w}")
    _sigterm_interrupts()  # a cancelled run (rushes serve, a process manager) still gets its error + run_end events
    human = not args.json
    if args.events == "-":
        args.json = True  # stdout carries only JSON lines: the events, then the compact envelope
    if args.events:
        from .events import Events, open_target  # noqa: PLC0415

        ctx.events = Events(sinks=[open_target(args.events)])
    try:
        ok = run(ctx, args.from_, args.to, args.force, args.only)
    except KeyboardInterrupt:
        raise RushesError(
            "interrupted", "interrupted (Ctrl-C)", stage=ctx.failed, fix="re-run; finished stages stay cached"
        ) from None
    finally:
        ctx.events.close()
    st = load_state(ctx)
    summary = {
        "ok": ok,
        "outdir": str(ctx.outdir),
        "stages": {k: v.get("status") for k, v in st["stages"].items()},
        "master": str(ctx.outdir / "out" / "master.mp4") if (ctx.outdir / "out" / "master.mp4").exists() else None,
    }
    util = ctx._shared.get("utilization")
    if util is not None:
        summary["utilization"] = util
    if ok:
        text = f"OK: {ctx.outdir}"
        if util is not None:
            from .utilization import summary as utilization_summary  # noqa: PLC0415

            text += "\n" + utilization_summary(util)
        _out(args, summary, text, warnings=warns)
        if human and args.json:
            print(f"OK: {ctx.outdir}", file=sys.stderr)
        return 0
    name = ctx.failed or "?"  # the stage that failed in this run, never an older failure left in state.json
    f = st["stages"].get(name, {})
    summary["error"] = f.get("error")
    err = RushesError(f.get("kind") or "stage_failed", f.get("error") or "", fix=f.get("fix") or "", stage=name)
    if args.json:
        if human:
            print(f"FAILED: {ctx.outdir}\n{name}: {err.message}" + (f"\nfix: {err.fix}" if err.fix else ""), file=sys.stderr)
        return emit(envelope("run", False, summary, err, warnings=warns), compact=args.events == "-")
    print(f"FAILED: {ctx.outdir}\n{name}: {err.message}" + (f"\nfix: {err.fix}" if err.fix else ""), file=sys.stderr)
    return EXIT[err.kind]


def _sigterm_interrupts() -> None:
    import signal  # noqa: PLC0415
    import threading  # noqa: PLC0415

    def interrupt(signum: int, frame: object) -> None:
        raise KeyboardInterrupt

    if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, interrupt)


def cmd_draft(args: argparse.Namespace) -> int:
    from .draft import DEFAULT_HEIGHT, run_draft  # noqa: PLC0415
    from .pipeline import Ctx  # noqa: PLC0415

    take = Path(args.take).resolve()
    if not take.is_dir():
        raise RushesError("usage", f"take folder not found: {take}", fix="pass the folder that holds the take's video file")
    prof = _load(args)
    ctx = Ctx(take=take, outdir=_outdir(take, prof.name, args.out), profile=prof)
    try:
        rec = run_draft(ctx, int(getattr(args, "height", None) or DEFAULT_HEIGHT), bool(args.force))
    except KeyboardInterrupt:
        raise RushesError(
            "interrupted", "interrupted (Ctrl-C)", stage=ctx.failed, fix="re-run; finished stages stay cached"
        ) from None
    except RushesError as e:
        e.stage = e.stage or ctx.failed
        raise
    data = {"outdir": str(ctx.outdir), "draft": rec["video"]["file"], **rec}
    v = rec["video"]
    _out(args, data, f"DRAFT: {v['file']} ({v['width']}x{v['height']}, {rec['seconds']['total']} s; review only, never out/)")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    from .pipeline import STAGE_NAMES, Ctx, load_schedule, load_state  # noqa: PLC0415

    take = Path(args.take).resolve()
    prof = _load(args)
    outdir = _outdir(take, prof.name, args.out)
    st = load_state(Ctx(take=take, outdir=outdir, profile=prof))
    # the lanes of the last (or the running) run, for the GUI (ADR 0020): lane, what it waits on, its schedule state
    sched = load_schedule(outdir)
    for k, rec in (sched.get("stages") or {}).items():
        row = st["stages"].setdefault(k, {})
        row.update(
            lane=rec.get("lane"),
            waits_on=rec.get("waits_on") or [],
            schedule=rec.get("state"),
            planned_engine=rec.get("engine"),
            planned_model=rec.get("model"),
            lane_decision=rec.get("decision"),
            remote_waited_s=float(rec.get("waited_s") or 0.0),
        )
    if sched:
        st["schedule"] = {"mode": sched.get("mode"), "deps": sched.get("deps") or {}}
    rows = [(k, st["stages"].get(k, {})) for k in STAGE_NAMES]
    _out(
        args,
        st,
        "\n".join(
            f"{k:<11} {s.get('status', '-'):<8} {s.get('at', ''):<21} {s.get('secs', ''):<7} {s.get('lane') or ''}"
            for k, s in rows
        ),
    )
    return 0


def cmd_stages(args: argparse.Namespace) -> int:
    from .pipeline import LAYERS, load_stages  # noqa: PLC0415

    st = load_stages()
    data = [{"name": n, "layer": LAYERS[n], "summary": s.summary, "reads": s.reads, "outputs": s.outputs} for n, s in st.items()]
    _out(
        args,
        data,
        "\n".join(f"{d['layer']:<8} {d['name']:<11} {d['summary']}\n{'':<20} reads: {', '.join(d['reads'])}" for d in data),
    )
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    from . import profiles as P  # noqa: PLC0415

    a = args.action
    if a == "list":
        rows = P.list_profiles(args.profile_path)
        _out(
            args,
            [{"name": n, "path": str(p), "description": d} for n, p, d in rows],
            "\n".join(f"{n:<16} {d}" for n, p, d in rows if n != "base"),
        )
        return 0
    if a == "schema":
        from .schema import json_schema, reference_markdown  # noqa: PLC0415

        sys.stdout.write(reference_markdown() if args.markdown else json.dumps(json_schema(), indent=1) + "\n")
        return 0
    if a == "suggest":
        from .profile_builder import ProfileBuilderError, suggest_from_reference  # noqa: PLC0415

        if not args.name:
            raise ProfileBuilderError("Reference video is required: rushes profile suggest <video>")
        proposals = suggest_from_reference(args.name)
        _out(args, proposals, json.dumps(proposals, indent=2))
        return 0
    if a == "new":
        if args.ask or args.answers:
            from .profile_builder import save_profile, user_profiles_dir  # noqa: PLC0415

            answers = _profile_builder_answers(args)
            dest = Path(args.dir).expanduser() if args.dir else user_profiles_dir()
            p = save_profile(answers, directory=dest)
            _out(args, {"path": str(p)}, str(p))
            return 0
        if not args.name:
            raise RushesError("usage", "profile name required", fix="rushes profile new <name>, or rushes profile new --ask")
        dest = Path(args.dir or "profiles")
        p = P.new(args.name, args.extends or "talking-head", dest, args.description or "")
        _out(args, {"path": str(p)}, str(p))
        return 0
    if not args.name:
        raise RushesError("usage", "profile name required", fix=f"rushes profile {a} <name>")
    if a == "diff":
        pa, pb = P.load(args.name, args.profile_path), P.load(args.other, args.profile_path)
        rows = P.diff(pa, pb)
        _out(
            args,
            [{"key": k, args.name: x, args.other: y} for k, x, y in rows],
            "\n".join(f"{k:<32} {json.dumps(x):<30} {json.dumps(y)}" for k, x, y in rows) or "identical",
        )
        return 0
    prof = P.load(args.name, args.profile_path, args.hardware, args.set, validate_it=(a != "validate"))
    if a == "validate":
        errs = P.validate(prof)
        if errs and args.json:
            return emit(
                envelope(
                    "profile validate",
                    False,
                    {"errors": errs},
                    RushesError("profile_invalid", f"{len(errs)} profile error(s)", fix="; ".join(errs[:3])),
                )
            )
        warns = P.warnings(prof)
        text = "\n".join(errs) if errs else "valid" + "".join(f"\nwarning: {w}" for w in warns)
        _out(args, {"errors": errs, "warnings": warns}, text, warnings=warns)
        return EXIT["profile_invalid"] if errs else 0
    if a == "show":
        _out(args, prof.tree(), "\n".join(f"{k} = {json.dumps(v)}" for k, v in sorted(prof.values.items())))
        return 0
    if a == "explain":
        rows = P.explain(prof)
        keys = args.keys or []
        rows = [r for r in rows if not keys or any(r[0] == k or r[0].startswith(k + ".") for k in keys)]
        _out(
            args,
            [{"key": k, "value": v, "from": s} for k, v, s in rows],
            "\n".join(f"{k:<32} {json.dumps(v)[:60]:<62} {s}" for k, v, s in rows),
        )
        return 0
    raise RushesError("usage", f"unknown profile action {a}")


def _profile_builder_answers(args: argparse.Namespace) -> dict:
    from .profile_builder import ProfileBuilderError, defaults, questions  # noqa: PLC0415

    initial: dict = {}
    if args.answers:
        try:
            initial = json.loads(Path(args.answers).read_text())
        except OSError as e:
            raise ProfileBuilderError(f"Could not read answers file: {e}") from e
        except json.JSONDecodeError as e:
            raise ProfileBuilderError(f"Answers file is not valid JSON: line {e.lineno}, column {e.colno}: {e.msg}") from e
        if not isinstance(initial, dict):
            raise ProfileBuilderError("Answers file must contain one JSON object")
    if args.name:
        initial.setdefault("name", args.name)
    if args.extends:
        initial.setdefault("base_profile", args.extends)
    if args.description:
        initial.setdefault("description", args.description)
    if args.answers:
        return initial

    answer = defaults() | initial
    for q in questions():
        default = answer[q["id"]]
        choices = "/".join(str(x).lower() for x in q["choices"])
        shown = "" if default is None else ("yes" if default is True else "no" if default is False else str(default))
        prompt = q["label"] + (f" ({choices})" if choices else "") + f" [{shown}]: "
        raw = input(prompt).strip()
        if not raw:
            continue
        if q["kind"] == "boolean":
            if raw.lower() not in ("y", "yes", "on", "true", "n", "no", "off", "false"):
                raise ProfileBuilderError(f"{q['label']} must be yes or no")
            answer[q["id"]] = raw.lower() in ("y", "yes", "on", "true")
        elif q["kind"] == "integer":
            try:
                answer[q["id"]] = int(raw)
            except ValueError:
                raise ProfileBuilderError(f"{q['label']} must be an integer") from None
        elif q["kind"] == "number":
            try:
                answer[q["id"]] = float(raw)
            except ValueError:
                raise ProfileBuilderError(f"{q['label']} must be a number") from None
        elif q["id"] == "audio_track" and raw.isdigit():
            answer[q["id"]] = int(raw)
        else:
            answer[q["id"]] = raw
    return answer


def _missing_core_models() -> list[str]:
    """Core-set model ids not downloaded yet (offline); [] when the registry cannot be read."""
    from . import models  # noqa: PLC0415

    try:
        return models.missing_core()
    except (OSError, ValueError, KeyError, RushesError):
        return []


def _filler_alignment(prof) -> tuple[dict, list[str]]:  # noqa: ANN001 - rushes.profiles.Profile or None
    """Whether word-level trims (cut.fillers, cut.repeats, cut.false_starts) can be cut here: the CTC aligner needs
    onnxruntime and its core model (`align.readiness`), and a language it has a model for (`align.language_note`). A
    warning only when the profile removes any of them and the install is what blocks it."""
    from . import align  # noqa: PLC0415
    from .stages.transcribe import TRIM_KEYS  # noqa: PLC0415

    lang = str(prof.get("transcribe.language", "en") if prof else "en").split("-")[0].lower()
    note = align.language_note(lang)
    blocked = note or align.readiness()
    data = {"ready": blocked is None, "model": align.MODEL_ID, "problem": None, "fix": None}
    if blocked is None:
        return data, []
    data["problem"], data["fix"] = blocked
    wanted = prof is not None and any(prof.get(k, "keep") == "remove" for k in TRIM_KEYS)
    if note or not wanted:
        return data, []
    return data, [f"filler cuts stay in: word alignment not ready ({blocked[0]}): {blocked[1]}"]


def _sync_video(target: Path, requested: str | None) -> tuple[Path, str | None]:
    """Resolve a doctor-sync file directly, or a take's newest ingest role (then a conservative filename guess)."""
    from .media import VIDEO_EXT  # noqa: PLC0415

    target = target.resolve()
    if target.is_file():
        if target.suffix.lower() not in VIDEO_EXT:
            raise RushesError("usage", f"not a supported video: {target}", fix="pass a take folder or video file")
        return target, requested
    if not target.is_dir():
        raise RushesError("usage", f"take or video not found: {target}", fix="pass a take folder or video file")
    ingest_files = sorted(target.glob("_rushes/*/work/ingest.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for ingest in ingest_files:
        try:
            doc = json.loads(ingest.read_text())
        except (OSError, ValueError):
            continue
        role = requested or ("cam" if doc.get("cam") else "main")
        if doc.get(role) and Path(doc[role]).is_file():
            return Path(doc[role]), role
    videos = sorted((p for p in target.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT), key=lambda p: p.name)
    if not videos:
        raise RushesError("usage", f"no video files in {target}", fix="pass the take folder that holds the recordings")
    role = requested or ("cam" if any("cam" in p.stem.lower() for p in videos) else "main")
    if role == "cam":
        matches = [p for p in videos if any(word in p.stem.lower() for word in ("cam", "camera", "webcam", "face"))]
    else:
        matches = [p for p in videos if not any(word in p.stem.lower() for word in ("cam", "camera", "webcam"))]
    if not matches:
        raise RushesError("usage", f"the take has no {role} video", fix=f"run ingest first or pass the {role} video directly")
    return max(matches, key=lambda p: p.stat().st_size), role


def cmd_doctor_sync(args: argparse.Namespace) -> int:
    from .media import fps_of, probe, video_stream  # noqa: PLC0415
    from .sync_probe import FPS, NATURAL_LEAD_MS, measure  # noqa: PLC0415

    video, role = _sync_video(Path(args.target), args.rush)
    landmarker = Path(args.landmarker).resolve() if args.landmarker else None
    if landmarker is not None and not landmarker.is_file():
        raise RushesError(
            "usage", f"face landmarker not found: {landmarker}", fix="fix --landmarker or drop it to use the model registry"
        )
    result = measure(video, start=1.0, windows=6, window=12.0, landmarker=landmarker)
    result["role"] = role
    result["natural_lead_ms"] = NATURAL_LEAD_MS
    stream = video_stream(probe(video)) or {}
    fps = fps_of(stream) if stream else FPS
    if result.get("lag_ms") is not None:
        frames = round((float(result["lag_ms"]) - NATURAL_LEAD_MS) * fps / 1000.0)
        result["suggested_video_delay_ms"] = round(frames * 1000.0 / fps)
    else:
        result["suggested_video_delay_ms"] = None
    if result.get("lag_ms") is None:
        human = f"{video.name}: lip sync not measured ({result.get('reason') or 'no strong face windows'})"
    else:
        confidence = "low-confidence fallback" if result.get("low_confidence") else result.get("confidence", "low")
        human = (
            f"{video.name}: picture lag {float(result['lag_ms']):+g} ms; natural lead {NATURAL_LEAD_MS:+d} ms\n"
            f"  picture correction {float(result['suggested_video_delay_ms']):+g} ms ({confidence}; "
            f"{result['used']}/{len(result['windows'])} strong windows, spread {result.get('spread_frames')} frames)"
        )
        if result.get("low_confidence"):
            human += "\n  The face-landmarker model is missing; mouth motion is diagnostic only and is never auto-applied."
    _out(args, result, human)
    return 0 if result.get("lag_ms") is not None else 2


def cmd_doctor(args: argparse.Namespace) -> int:
    if args.run == "sync":
        if not args.target:
            raise RushesError("usage", "doctor sync needs a take folder or video", fix="rushes doctor sync <take-or-video>")
        args.action = "sync"
        return cmd_doctor_sync(args)
    if args.target:
        raise RushesError("usage", f"unexpected doctor argument: {args.target}", fix="use `rushes doctor sync <take-or-video>`")
    from .hardware import (  # noqa: PLC0415
        STAGE_BACKENDS,
        asr_device,
        delivery_encoder,
        detect,
        max_memory_gb,
        memory_source,
        ort_providers,
        stage_plan,
        suggest_profile,
    )
    from .models import CORE_CMD  # noqa: PLC0415
    from .profiles import load  # noqa: PLC0415

    caps = detect(probe_encoders=True)
    accel = args.accel or "auto"
    try:  # the encoder the render will use: hardware.encode apart from accel (ADR 0020, finding 23)
        encode = str(load(args.profile or "talking-head").get("hardware.encode", "auto") or "auto")
    except ProfileError:
        encode = "auto"
    enc = delivery_encoder(encode, accel, "h264", caps)
    plan = {
        "render/shorts encode": f"{enc[1]} ({enc[0]})",
        "transcribe (faster-whisper)": "/".join(asr_device(accel, caps)),
        "models (onnxruntime)": ", ".join(ort_providers(accel, caps)),
    }
    from .engines.remote import doctor_probe  # noqa: PLC0415

    stages: dict = {}
    plan_warnings: list[str] = []
    prof = None
    try:
        prof = load(args.profile or "talking-head", None, None, [f"hardware.accel={accel}"] if args.accel else None)
    except ProfileError as e:
        plan_warnings = [f"per-stage plan unavailable: profile {args.profile or 'talking-head'} is invalid: {e}"]
    remote = doctor_probe(remote=(prof.get("hardware.remote", "auto") if prof else "auto") or "auto", wake=args.wake_remote)
    if remote.state not in ("none", "ok"):
        plan_warnings.append(f"remote worker not used ({remote.state}: {remote.reason}); model stages run on this machine")
    plan_warnings += remote.mismatches
    if prof is not None:
        try:
            stages = stage_plan(prof, caps, remote=remote)
            plan_warnings += [w for v in stages.values() for w in v["warnings"]]
        except ProfileError as e:
            plan_warnings += [f"per-stage plan unavailable: profile {args.profile or 'talking-head'} is invalid: {e}"]
    core_missing = _missing_core_models()
    core_warn = [f"core models missing ({', '.join(core_missing)}): {CORE_CMD}"] if core_missing else []
    fillers, fill_warn = _filler_alignment(prof)
    mem_gb, mem_from = memory_source()
    budget = max_memory_gb(prof.get("hardware.max_memory_gb", 0) if prof else 0, total_gb=mem_gb)
    data = {
        "caps": caps,
        "suggested_hardware_profile": suggest_profile(caps),
        "plan": plan,
        "stage_backends": STAGE_BACKENDS,
        "stage_plan": stages,
        "max_memory_gb": round(budget, 1),
        "memory_limit": {"gb": round(mem_gb, 1), "source": mem_from},
        "core_models": {"missing": core_missing, "fix": CORE_CMD},
        "filler_alignment": fillers,
        "hyperframes": _hyperframes_status(),
        "remote": remote.as_dict(),
    }
    if getattr(args, "run", None):
        from .examples_check import example_hint  # noqa: PLC0415

        data["example_check"] = example_hint(Path(args.run))
    data["graphics"] = _graphics_status(data["hyperframes"])
    if args.json:
        if not caps["tools"]["ffmpeg"]:
            err = RushesError("missing_tool", "ffmpeg not found", fix="install ffmpeg 6+ and put it on PATH")
            return emit(envelope("doctor", False, data, err))
        _out(args, data, "", warnings=list(caps.get("device_hints") or []) + core_warn + fill_warn + plan_warnings)
        return 0
    L = [f"rushes {__version__} on {caps['os']} {caps['machine']}, {caps['cpu_count']} CPUs"]
    L.append("GPUs: " + (", ".join(f"{k}: {'; '.join(v['devices'])}" for k, v in caps["gpus"].items()) or "none (CPU baseline)"))
    L.append(f"Vulkan: {'yes' if caps['vulkan'] else 'no'}   VAAPI device: {caps['vaapi_device'] or 'none'}")
    L.extend(f"  warning: {h}" for h in caps.get("device_hints") or [])
    ff = caps["ffmpeg"]
    if ff.get("present"):
        L.append(f"ffmpeg: {ff['version']}")
        L.append(f"  hwaccels: {', '.join(ff['hwaccels']) or 'none'}")
        L.append(
            "  encoders: "
            + ", ".join(
                f"{e}{'' if ff['working_encoders'].get(e, e.startswith('lib')) else ' (listed, not working)'}"
                for e in ff["encoders"]
            )
        )
        L.append("  filters: " + ", ".join(f"{k}{'' if v else ' (missing)'}" for k, v in ff["filters"].items()))
    else:
        L.append("ffmpeg: NOT FOUND (required): install ffmpeg 6+ and put it on PATH")
    L.append("tools: " + ", ".join(f"{k}{'' if v else ' (missing)'}" for k, v in caps["tools"].items()))
    if caps["node"]:
        L.append(f"node: {caps['node']} (HyperFrames motion graphics need >= 22.19)")
    hf = data["hyperframes"]
    L.append(
        f"hyperframes {hf['pin']}: "
        + ("installed, telemetry off" if hf["ok"] else f"not ready ({hf['reason']}); run: rushes tools install hyperframes")
    )
    g = data["graphics"]
    L.append("graphics: on" if g["on"] else f"graphics: off, {g['reason']}; run `{g['fix']}`")
    L.extend(core_warn or ["core models: all fetched"])
    L.append(
        "filler cuts (word alignment): "
        + (
            "ready"
            if fillers["ready"]
            else f"not ready ({fillers['problem']}); run: {fillers['fix']}"
            if fill_warn or "language" not in fillers["problem"]
            else f"{fillers['problem']}; fillers stay in ({fillers['fix']})"
        )
    )
    L.append("python extras: " + ", ".join(f"{k}{'' if v else ' (-)'}" for k, v in caps["python"].items()))
    if caps["onnxruntime_providers"]:
        L.append(f"onnxruntime providers: {', '.join(caps['onnxruntime_providers'])}")
    L.append(
        f"suggested hardware profile: {data['suggested_hardware_profile']}  (rushes run ... --hardware {data['suggested_hardware_profile']})"
    )
    L.append(f"with accel={accel}: " + "; ".join(f"{k}: {v}" for k, v in plan.items()))
    L.append(
        f"memory budget per stage: {budget:.1f} GB (hardware.max_memory_gb, 0 = 60 % of usable RAM: "
        f"{mem_gb:.1f} GB from {mem_from})"
    )
    L.append(_remote_line(remote))
    if data.get("example_check"):
        L.append(f"example check: {data['example_check']['command']}")
    L.append("per-stage plan:")
    L.extend(f"  warning: {w}" for w in plan_warnings if not stages)
    for fam, e in stages.items():
        rem = e.get("remote")
        where = f" (worker {rem['worker']}" + (f", {rem['machine']})" if rem["machine"] else ")") if rem else ""
        workers = f", {e['workers']} workers" if e.get("workers") and not rem else ""
        L.append(
            f"  {fam}: {e['engine']} on {e['backend'] or 'disabled'}{where}{workers}; "
            f"lane {e.get('lane') or 'disabled'}, model {e.get('model') or 'none'}"
        )
        if e.get("estimate"):
            L.append(f"    speed: {e['estimate']['text']}")
        if e.get("why"):
            L.append(f"    {', '.join(f'{k} = {v}' for k, v in e.get('params', {}).items())} ({e['why']})")
        L.extend(f"    warning: {w}" for w in e["warnings"])
    print("\n".join(L))
    return 0 if caps["tools"]["ffmpeg"] else EXIT["missing_tool"]


def cmd_deps(args: argparse.Namespace) -> int:
    from . import deps  # noqa: PLC0415

    if args.action == "check":
        rows = deps.check(args.ids or None, args.tier or None)
        outdated = args.fail_outdated and any(r["status"] == "outdated" for r in rows)
        if args.json:
            if outdated:
                names = [r["id"] for r in rows if r["status"] == "outdated"]
                emit(envelope("deps check", True, rows, warnings=[f"outdated: {n}" for n in names]))
            else:
                _out(args, rows, "")
        else:
            for r in rows:
                print(
                    f"{r['status']:<9} {r['id']:<34} pinned {r['pinned'][:28]:<30} latest {r['latest']}"
                    + (f"  ({r.get('error')})" if r.get("error") else "")
                )
            out = sum(r["status"] == "outdated" for r in rows)
            print(f"{len(rows)} components, {out} outdated, {sum(r['status'] == 'error' for r in rows)} errors")
        return EXIT["outdated"] if outdated else 0
    if args.action == "bump":
        if not args.ids:
            raise RushesError("usage", "deps bump needs a component id", fix="rushes deps bump <id> [--to VERSION]")
        done = []
        for cid in args.ids:
            to = args.to
            if not to:
                r = deps.check([cid])[0]
                to = r["latest"]
                if not to:
                    raise RushesError(
                        "stage_failed", f"{cid}: no latest version found ({r.get('error', r['status'])})", fix="pass --to VERSION"
                    )
            old, new = deps.bump(cid, to)
            done.append({"id": cid, "from": old, "to": new})
        _out(args, done, "\n".join(f"{d['id']}: {d['from']} -> {d['to']}" for d in done))
        return 0
    if args.action == "docs":
        dest = Path(args.dir or "docs/components")
        dest.mkdir(parents=True, exist_ok=True)
        for name, md in deps.docs_markdown().items():
            (dest / name).write_text(md)
        _out(args, {"dir": str(dest)}, f"wrote {dest}")
        return 0
    raise RushesError("usage", f"unknown deps action {args.action}")


def _remote_line(remote) -> str:  # noqa: ANN001
    """Doctor's line about the configured remote worker (never the token or URL credentials)."""
    if remote.state == "none":
        return "remote worker: none configured (RUSHES_REMOTE_URL; see docs/remote-workers.md)"
    if remote.state == "ok":
        mem = [f"{v:g} GB" for v in remote.device_memory_gb.values() if isinstance(v, (int, float))]
        gpu = ", ".join([remote.machine or "GPU name not reported", *mem[:1]])
        offers = "; ".join(
            f"{eid} on {'/'.join(b for b in (i.get('backends') or []) if b != 'cpu') or 'cpu only'}"
            for eid, i in sorted(remote.engines.items())
        )
        mismatch = f"; {'; '.join(remote.mismatches)}" if remote.mismatches else ""
        return f"remote worker: {remote.worker}: ok ({gpu}); offers {offers or 'no engines'}{mismatch}"
    return f"remote worker: {remote.worker}: {remote.state} ({remote.reason}); model stages run on this machine (plan below)"


def _hyperframes_status() -> dict:
    from . import tools  # noqa: PLC0415

    return tools.hyperframes_status()


def _graphics_status(hf: dict) -> dict:
    from . import tools  # noqa: PLC0415

    return tools.graphics_status(hf)


def _offer_private_node(args: argparse.Namespace, why: str) -> None:
    """No Node >= 22.19 here: fetch Rushes' pinned private Node with ``--yes`` or after a yes on a terminal; otherwise
    stop with ``missing_tool`` and the exact command (no terminal to ask on)."""
    from . import tools  # noqa: PLC0415

    pin = tools.node_pin()
    plat = tools.node_platform()  # a platform without a pinned build: missing_tool naming RUSHES_NODE
    where = tools.private_node_dir(pin["version"])
    offer = f"Rushes can fetch its own pinned Node {pin['version']} ({plat}, sha256-checked) into {where}"
    if not args.yes:
        if args.json or not sys.stdin.isatty():
            raise RushesError(
                "missing_tool",
                f"{tools.node_problem() or why}. {offer}: run `{tools.INSTALL_YES_CMD}` (or set RUSHES_NODE)",
                fix=tools.INSTALL_YES_CMD,
            )
        print(f"{tools.node_problem() or why}.\n{offer}. Fetch it now? [y/N] ", end="", file=sys.stderr, flush=True)
        if sys.stdin.readline().strip().lower() not in ("y", "yes"):
            raise RushesError(
                "missing_tool", f"no Node {tools.NODE_NEED}: not fetched", fix=f"{tools.INSTALL_YES_CMD} (or set RUSHES_NODE)"
            )
    tools.fetch_node(pin=pin, plat=plat)


def cmd_tools(args: argparse.Namespace) -> int:
    from . import tools  # noqa: PLC0415

    if args.action == "install":
        node, why = tools.find_node(tools.install_dir())
        if node is None:
            _offer_private_node(args, why)
        st = tools.install_hyperframes(force=args.force)
    else:
        st = tools.hyperframes_status()
    text = (
        f"hyperframes {st['pin']}: " + ("ready" if st["ok"] else f"not ready: {st['reason']}") + f"\n  folder: {st['dir']}"
        f"\n  node: {st['node'] or 'not found'}\n  browser: {st['chrome'] or 'not installed'}"
    )
    _out(args, st, text)
    return 0 if st["ok"] or args.action == "status" else EXIT["missing_tool"]


def cmd_models(args: argparse.Namespace) -> int:
    from . import models  # noqa: PLC0415

    if args.action == "list":
        rows = models.listing()
        _out(
            args,
            rows,
            "\n".join(
                f"{r['status']:<11} {r['id']:<30} {r['tier']:<7} {r['licence']:<14} {r['size'] / 1e6:>8.1f} MB" for r in rows
            ),
        )
        return 0
    if args.action == "fetch" and args.core:
        if args.id:
            raise RushesError(
                "usage", f"models fetch takes a model id or --core, not both ({args.id} --core)", fix="drop one of them"
            )
        return _models_fetch_core(args)
    if not args.id:
        fix = "rushes models list" + ("; or rushes models fetch --core for the core set" if args.action == "fetch" else "")
        raise RushesError("usage", f"models {args.action} needs a model id", fix=fix)
    if args.action == "path":
        p = models.model_path(args.id)
        _out(args, {"id": args.id, "path": str(p)}, str(p))
        return 0
    p = models.fetch(args.id, accept_licence=args.accept_licence)
    _out(args, {"id": args.id, "path": str(p)}, str(p))
    return 0


def cmd_showcase(args: argparse.Namespace) -> int:
    from .showcase import build_showcase  # noqa: PLC0415

    requested = [part.strip() for part in (args.layers or "").split(",") if part.strip()] or None
    data = build_showcase(Path(args.run), length=args.length, requested=requested, out=Path(args.out) if args.out else None)
    _out(args, data, f"showcase: {data['file']} ({len(data['layers'])} layers)")
    return 0


def cmd_examples(args: argparse.Namespace) -> int:
    from . import examples  # noqa: PLC0415

    if args.action == "list":
        rows = examples.listing()
        _out(
            args,
            rows,
            "\n".join(f"{row['slug']:<24} {row['licence']:<16} {'fetched' if row['fetched'] else 'not fetched'}" for row in rows)
            or "No downloadable examples are registered yet.",
        )
        return 0
    if args.action == "check":
        from .examples_check import compare, overall  # noqa: PLC0415

        manifest = examples.load_manifest(args.slug)
        expected = examples.EXAMPLES_DIR / manifest.slug / "expected"
        results = compare(expected, Path(args.run))
        data = {
            "schema": "rushes.examples_check/1",
            "slug": args.slug,
            "run": str(Path(args.run).resolve()),
            "overall": overall(results),
            "results": [result.as_dict() for result in results],
        }
        text = "\n".join(f"{result.stage:<14} {result.status:<8} {result.cause}" for result in results)
        _out(args, data, text)
        return 0
    shown: dict[str, int] = {}

    def progress(name: str, done: int, total: int) -> None:
        pct = int(100 * done / total) if total else 100
        if pct >= shown.get(name, -10) + 10 or done >= total:
            shown[name] = pct
            print(f"{name}: {done / 1e6:.1f}/{total / 1e6:.1f} MB ({pct}%)", file=sys.stderr, flush=True)

    path = examples.fetch(args.slug, progress=progress)
    _out(args, {"slug": args.slug, "path": str(path)}, str(path))
    return 0


def _showcase_length(value: str) -> int:
    try:
        length = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a whole number from 60 to 90") from None
    if not 60 <= length <= 90:
        raise argparse.ArgumentTypeError("must be from 60 to 90 seconds")
    return length


def _models_fetch_core(args: argparse.Namespace) -> int:
    """``rushes models fetch --core``: every missing core-set model, verified, with progress on stderr."""
    import sys  # noqa: PLC0415

    from . import models  # noqa: PLC0415

    shown: dict[str, int] = {}

    def progress(mid: str, name: str, done: int, total: int) -> None:
        pct = int(100 * done / total) if total else 100
        if pct >= shown.get(name, -10) + 10 or done >= total:
            shown[name] = pct
            print(f"{mid}: {name} {done / 1e6:.1f}/{total / 1e6:.1f} MB ({pct}%)", file=sys.stderr, flush=True)

    reg = models.load()
    fetched = models.fetch_core(registry=reg, progress=progress)
    data = {"core": models.core_ids(reg), "fetched": fetched, "missing": models.missing_core(reg)}
    text = (
        "\n".join(f"fetched {r['id']}: {r['path']}" for r in fetched)
        if fetched
        else f"core models: all fetched ({', '.join(data['core'])})"
    )
    _out(args, data, text)
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from . import bench as _bench  # noqa: PLC0415
    from .engines import builtin_ports  # noqa: PLC0415

    builtin_ports()
    out = Path(args.out or "bench-out")
    if not args.clip and not args.utilization:
        raise RushesError("usage", "bench needs --clip (or --utilization for the synthetic clip)", fix="pass --clip PATH")
    clip = Path(args.clip) if args.clip else _bench.synthetic_clip(out / "synthetic-1080p.mp4")
    engines = args.engines or ["matte/mediapipe", "matte/birefnet"]
    res = _bench.bench(
        args.stage,
        engines,
        clip,
        out,
        start=args.start,
        seconds=args.seconds,
        backends=args.backend or None,
        remote="off" if args.no_remote else "auto",
        seed_mask=Path(args.seed_mask) if args.seed_mask else None,
        utilization=args.utilization,
    )
    if args.sheet:
        crops = {}
        for c in args.crop or ["head=0.50,0.06,0.18,0.34", "hand=0.50,0.44,0.17,0.27", "chair=0.28,0.78,0.18,0.22"]:
            name, _, box = c.partition("=")
            x, y, w, h = (float(v) for v in box.split(","))
            crops[name] = (x, y, w, h)
        frame = args.frame if args.frame is not None else res["clip"]["f0"] + res["clip"]["frames"] // 2
        _bench.contact_sheet(res, out, clip, frame, crops, Path(args.sheet))
    _out(args, res, _bench.table(res) + f"\nresult: {out / f'bench-{args.stage}.json'}")
    if args.utilization:
        return 0 if all((r.get("utilization_gate") or {}).get("passed", False) for r in res["rows"] if r["status"] == "ok") else 1
    return 0


def cmd_publish(args: argparse.Namespace) -> int:
    from .artifacts import read_artifact  # noqa: PLC0415
    from .publish.gate import check_publishable  # noqa: PLC0415
    from .publish.youtube import PublishError, build_body, upload  # noqa: PLC0415
    from .util import jload  # noqa: PLC0415

    take = Path(args.take).resolve()
    prof = _load(args)
    outdir = _outdir(take, prof.name, args.out)
    meta_p = outdir / "out" / "meta.json"
    check_publishable(outdir)  # gate_failed unless qa passed after the latest render (DESIGN 10.15)
    if not meta_p.exists():
        raise RushesError(
            "usage",
            "publish needs out/meta.json (written by the package stage); run `rushes run` to the end first",
            fix=f"rushes run {args.take} --profile {prof.name}",
        )
    meta = jload(meta_p)
    if args.short:
        sh = read_artifact(outdir / "out" / "shorts.json", "shorts")
        if not sh:
            raise RushesError("usage", "no shorts in this run", fix="drop --short or enable [shorts]")
        s = sh[args.short - 1]
        meta = dict(
            meta,
            video=s["file"],
            thumbnail=None,
            captions=None,
            chapters=[],
            snippet=dict(meta["snippet"], title=s["title"][:100] or meta["snippet"]["title"], description=s["text"][:4900]),
        )
    privacy = args.privacy or prof.get("publish.privacy", "private")
    try:
        body, part = build_body(meta, privacy, args.confirm_public)
        if args.dry_run or prof.get("publish.target") == "none":
            _out(args, {"dry_run": True, "part": part, "body": body}, json.dumps({"part": part, "body": body}, indent=1))
            return 0
        res = upload(meta, privacy, args.confirm_public)
    except PublishError as e:
        raise RushesError(
            "publish_refused", str(e), fix="resolve the refusal (privacy, --confirm-public, credentials) and retry"
        ) from e
    _out(args, res, f"uploaded {res['video_id']} privacy {res['read_back']} (requested {res['requested']})")
    return 0


def _gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def cmd_cache(args: argparse.Namespace) -> int:
    from .range_cache import DEFAULT_MAX_GB, RangeCache, default_root  # noqa: PLC0415

    if args.max_gb is not None and args.max_gb < 0:
        raise RushesError("usage", f"--max-gb must be >= 0, got {args.max_gb}", fix="rushes cache gc --max-gb 20")
    cap = args.max_gb if args.max_gb is not None else float(_load(args).get("cache.range_max_gb", DEFAULT_MAX_GB))
    rc = RangeCache(default_root(), cap)
    if args.action == "gc":
        freed = rc.gc()
        info = rc.info()
        data = {"freed_bytes": freed, **info}
        _out(args, data, f"freed {_gb(freed)}; {info['entries']} entries, {_gb(info['bytes'])} of {cap:g} GB in {info['root']}")
        return 0
    info = rc.info()
    lines = [f"{info['root']}: {info['entries']} entries, {_gb(info['bytes'])} (cap {cap:g} GB)"]
    lines += [f"  {k:<32} {v['entries']:>6} {_gb(v['bytes'])}" for k, v in sorted(info["engines"].items())]
    _out(args, info, "\n".join(lines))
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    from . import review  # noqa: PLC0415

    take = Path(args.take).resolve()
    prof = _load(args)
    if args.frames < 1:
        raise RushesError("usage", f"--frames must be at least 1, got {args.frames}", fix="rushes review <take> --frames 8")
    ix = review.build(_outdir(take, prof.name, args.out), set(prof.get("qa.warn_only") or []), args.frames)
    verdict = {True: "pass", False: "FAIL", None: "not run"}[ix["pass"]]
    _out(args, ix, f"review pack: {ix['dir']} ({len(ix['cuts'])} cut strips, qa {verdict})")
    return 0


def cmd_qa(args: argparse.Namespace) -> int:
    from .util import jload  # noqa: PLC0415

    take = Path(args.take).resolve()
    prof = _load(args)
    qa_p = _outdir(take, prof.name, args.out) / "out" / "qa.json"
    if not qa_p.exists():
        raise RushesError(
            "usage", f"no QA result yet: {qa_p} is missing", fix=f"rushes run {args.take} --profile {prof.name}", file=str(qa_p)
        )
    try:
        qa = jload(qa_p)
        if not isinstance(qa, dict) or not isinstance(qa.get("pass"), bool):
            raise ValueError("no boolean `pass`")
    except (ValueError, OSError) as e:
        raise RushesError(
            "stage_failed",
            f"out/qa.json is unreadable ({e})",
            stage="qa",
            file=str(qa_p),
            fix=f"re-run the qa stage: rushes run {args.take} --profile {prof.name} --only qa",
        ) from None
    st_p = qa_p.parent.parent / "state.json"
    try:
        stages = jload(st_p).get("stages", {}) if st_p.exists() else {}
    except (ValueError, OSError, AttributeError):
        stages = {}
    q, r = stages.get("qa", {}), stages.get("render", {})
    # current: the verdict is about the master on disk (qa done after the latest render; same rule as publishing)
    current = q.get("status") == "done" and r.get("status") == "done" and str(q.get("at", "")) >= str(r.get("at", ""))
    data = {k: qa.get(k) for k in ("pass", "failed", "warned", "gates", "info")} | {
        "file": str(qa_p),
        "qa_status": q.get("status", "not run"),
        "qa_at": q.get("at"),
        "render_at": r.get("at"),
        "current": current,
    }
    verdict = "pass" if qa.get("pass") else f"FAIL {qa.get('failed') or []}"
    stale = "" if current else " (STALE: not checked against the latest render; re-run qa)"
    _out(args, data, f"qa {verdict} ({qa_p}){stale}" + (f"; warned {qa['warned']}" if qa.get("warned") else ""))
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from .agent.tools import tool_table  # noqa: PLC0415

    if args.list:
        tools = tool_table()
        _out(args, {"tools": tools}, "\n".join(f"{t['name']:<24} {t['description']}" for t in tools))
        return 0
    if args.json:
        raise RushesError(
            "usage", "rushes mcp serves MCP on stdout; --json only goes with --list", fix="rushes mcp --list --json"
        )
    from .agent.mcp_server import serve  # noqa: PLC0415

    root = Path(args.root or ".").resolve()
    if not root.is_dir():
        raise RushesError("usage", f"--root is not a folder: {root}", fix="rushes mcp --root <session folder>")
    serve(root)
    return 0


def cmd_agent(args: argparse.Namespace) -> int:
    from .agent import AgentSession, get_adapter  # noqa: PLC0415

    if args.max_turns < 1:
        raise RushesError("usage", f"--max-turns must be at least 1, got {args.max_turns}", fix="rushes agent --max-turns 8 ...")
    if args.script:
        if (args.adapter or os.environ.get("RUSHES_AGENT") or "") != "fake":
            raise RushesError("usage", "--script is for the fake adapter", fix="rushes agent --adapter fake --script calls.json")
        from .agent.fake import FakeAgent  # noqa: PLC0415

        ad = FakeAgent.from_file(Path(args.script))
    else:
        ad = get_adapter(args.adapter)
    why = ad.unavailable()
    if why:
        raise RushesError("missing_tool", f"agent adapter {ad.name}: {why}", fix="install it, or pick another with --adapter")
    if args.timeout <= 0:
        raise RushesError("usage", f"--timeout must be positive, got {args.timeout}", fix="rushes agent --timeout 3600 ...")
    session = AgentSession(
        prompt=args.prompt,
        cwd=Path(args.cwd or ".").resolve(),
        max_turns=args.max_turns,
        model=args.model,
        timeout_s=args.timeout,
    )

    def show(ev) -> None:  # noqa: ANN001
        if args.json:
            return
        if ev.kind == "text":
            print(ev.data["text"])
        elif ev.kind == "tool_use":
            print(f"> {ev.data.get('tool') or ev.data.get('name')} {json.dumps(ev.data.get('input'))}", file=sys.stderr)

    res = ad.run(session, on_event=show)
    data = res.summary(ad.name)
    if res.ok:
        _out(args, data, f"agent {ad.name}: done, {len(res.tool_calls)} tool call(s)")
        return 0
    err = RushesError(
        "stage_failed", f"agent {ad.name}: {res.error}", fix="read the events; re-run with a clearer prompt or more --max-turns"
    )
    if args.json:
        return emit(envelope("agent", False, data, err))
    print(err.message, file=sys.stderr)
    return EXIT["stage_failed"]


def cmd_signoff(args: argparse.Namespace) -> int:
    from . import signoff  # noqa: PLC0415
    from .cache import RunLock  # noqa: PLC0415
    from .pipeline import Ctx, load_state, state_path  # noqa: PLC0415
    from .util import now  # noqa: PLC0415

    take = Path(args.take).resolve()
    if not take.is_dir():
        raise RushesError("usage", f"take folder not found: {take}", fix="pass the folder that holds the take's video file")
    prof = _load(args)
    ctx = Ctx(take=take, outdir=_outdir(take, prof.name, args.out), profile=prof)
    at = signoff.where(ctx)
    group = None if args.action == "status" else args.action
    if group and not state_path(ctx).exists():
        raise RushesError(
            "usage",
            f"no run in {ctx.outdir} to sign off",
            fix=f"rushes run {at} --to {signoff.GROUPS[group][-1]}, review it, then sign",
        )
    if group:
        with RunLock(ctx.outdir):
            fps = signoff.fingerprints(load_state(ctx)["stages"])
            doc = signoff.sign(
                signoff.load(ctx.outdir),
                group,
                fps,
                at=now(),
                note=args.note or "",
                sample=args.sample or "",
                review_pack=signoff.review_pack_hash(ctx.outdir),
                run_args=at,
            )
            signoff.save(ctx.outdir, doc)
    else:
        fps = signoff.fingerprints(load_state(ctx)["stages"])
        doc = signoff.load(ctx.outdir)
    rows = signoff.group_status(doc, fps)
    data = {"path": str(signoff.path(ctx.outdir)), "enforced": signoff.enforced(ctx), "signed": group, "groups": rows}
    lines = [f"signed {group}" if group else f"sign-offs in {data['path']}"]
    for r in rows:
        why = (
            f"changed: {', '.join(r['changed'])}"
            if r["changed"]
            else (f"not run: {', '.join(r['missing'])}" if r["missing"] else "")
        )
        if r["drafts_changed"]:
            why = (why + "; " if why else "") + f"drafts changed: {', '.join(r['drafts_changed'])}"
        lines.append(f"  {r['group']:<8} {r['state']:<9} {r['at'] or '':<21} {why}")
    lines.append(f"render gate: {'on' if data['enforced'] else 'off'} (review.signoff)")
    _out(args, data, "\n".join(lines))


def cmd_review_pack(args: argparse.Namespace) -> int:
    from . import review_pack  # noqa: PLC0415
    from .overlays import live  # noqa: PLC0415
    from .pipeline import Ctx  # noqa: PLC0415

    take = Path(args.take).resolve()
    prof = _load(args)
    ctx = Ctx(take=take, outdir=_outdir(take, prof.name, args.out), profile=prof)
    p = review_pack.build(
        ctx.outdir,
        Path(args.dest).resolve() if args.dest else None,
        take=take,
        max_chars=int(prof.get("captions.max_chars", 32)),
        lines=int(prof.get("captions.lines", 1)),
        live=lambda owner: live(ctx, owner),
    )
    counts = ", ".join(f"{v} {k}" for k, v in p["counts"].items())
    _out(args, p, f"review pack: {p['path']} ({counts})", warnings=p["warnings"])
    return 0


def cmd_feedback(args: argparse.Namespace) -> int:
    from . import feedback  # noqa: PLC0415
    from .pipeline import Ctx  # noqa: PLC0415

    take = Path(args.take).resolve()
    if not take.is_dir():
        raise RushesError("usage", f"take folder not found: {take}", fix="pass the folder that holds the take's video file")
    prof = _load(args)
    if args.action == "show":
        d = feedback.read_doc(take)
        _out(args, d, json.dumps(d, indent=2))
        return 0
    if args.action == "save":
        if not args.file:
            raise RushesError(
                "usage", "feedback save needs --file", fix="rushes feedback save <take> --file feedback.json (- reads stdin)"
            )
        raw = _read_bounded(args.file, feedback.MAX_BYTES)
        try:
            doc = json.loads(raw)
        except ValueError as e:
            raise RushesError("usage", f"{args.file}: not valid JSON ({e})", fix="fix the JSON") from None
        d = feedback.save(take, _outdir(take, prof.name, args.out), doc, prof)
        _out(args, d, f"feedback saved: {d['path']} ({len(d.get('decisions') or [])} decision(s))")
        return 0
    ctx = Ctx(take=take, outdir=_outdir(take, prof.name, args.out), profile=prof)
    d = feedback.apply_to_run(ctx, prof, force=args.force, dry_run=args.dry_run, llm=args.propose)
    lines = [f"{'would apply' if d['dry_run'] else 'applied'} {len(d['applied'])}, approved {len(d['approved'])}, "]
    lines[0] += f"already applied {len(d['already'])}, conflicts {len(d['conflicts'])}"
    lines += [f"  {c['source']}: {c['op']} {c['path']} {json.dumps(c['value'])}" for c in d["changes"]]
    fa = d["for_agent"]
    lines += [f"  conflict {c['id']}: {c['message']}" for c in d["conflicts"]]
    lines += [f"  not mapped {u['id']}: {u['reason']}" for u in fa["unmapped"]]
    lines += [f"  note at {n['t']} s ({', '.join(n['near']) or 'nothing on screen'}): {n['text']}" for n in fa["notes"]]
    lines += [f"  text: {fa['text']}"] if fa["text"] else []
    lines += [f"  proposed {p['id']}: {p['action']}" for p in d["proposals"]]
    if d["next"]:
        lines.append(f"next: {d['next']}")
    _out(args, d, "\n".join(lines), warnings=d["warnings"])
    return 0


def cmd_contract(args: argparse.Namespace) -> int:
    if getattr(args, "markdown", False):
        from .contract import contract_markdown  # noqa: PLC0415

        sys.stdout.write(contract_markdown(build_parser()))
        return 0
    c = contract(build_parser())
    _out(
        args,
        c,
        "\n".join(f"{n:<10} [{i['tier']}] {' '.join(i['flags'])}" for n, i in c["commands"].items())
        + f"\nerror kinds: {', '.join(c['error_kinds'])}",
    )
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .serve.main import serve  # noqa: PLC0415

    return serve(args)


class _Parser(argparse.ArgumentParser):
    """Usage errors become a RushesError so --json callers get an envelope; human mode keeps argparse's output."""

    json_mode = False

    def error(self, message: str) -> None:  # type: ignore[override]
        if _Parser.json_mode:
            cmd = self.prog.removeprefix("rushes").strip() or "rushes"
            raise RushesError("usage", message, fix=f"rushes {cmd} --help".replace("  ", " "))
        super().error(message)


def build_parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="rushes", description="Raw footage in, finished video out.")
    ap.add_argument("--version", action="version", version=f"rushes {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser, profile: bool = True) -> None:
        p.add_argument("--json", action="store_true", help="machine-readable output")
        if profile:
            p.add_argument("--profile", "-p", default="talking-head", help="profile name or path (default talking-head)")
            p.add_argument("--profile-path", action="append", default=[], help="extra profile directory (repeatable)")
            p.add_argument("--hardware", help="hardware preset to overlay (cpu, nvidia, amd, intel, apple)")
            p.add_argument(
                "--set", action="append", default=[], metavar="KEY=VALUE", help="override one profile key, e.g. cut.max_pause=0.6"
            )

    p = sub.add_parser("run", help="run the pipeline on a take folder")
    p.add_argument("take")
    common(p)
    p.add_argument("--out", help="output folder (default <take>/_rushes/<profile>)")
    p.add_argument("--from", dest="from_", help="first stage")
    p.add_argument("--to", help="last stage")
    p.add_argument("--only", nargs="+", help="run only these stages")
    p.add_argument("--force", action="store_true", help="ignore the cache")
    p.add_argument(
        "--events",
        metavar="TARGET",
        help="stream progress events (rushes.event/1) as JSON lines: - (stdout, envelope last), fd:N or a file path",
    )
    p.add_argument("--no-signoff", action="store_true", help="render without the sign-offs review.signoff asks for")
    p.add_argument(
        "--serial", action="store_true", help="one stage at a time in the layer order (default: stages run as a graph)"
    )
    p.add_argument(
        "--tier", choices=["full", "draft"], default="full", help="full (default) or draft: the same as `rushes draft`"
    )
    p.add_argument("--height", type=int, choices=[480, 720], help="--tier draft: proxy height (default 480)")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser(
        "draft", help="fast review proxy (480p/720p, no matte/skin/bokeh, placeholder graphics) in work/draft/, never out/"
    )
    p.add_argument("take")
    common(p)
    p.add_argument("--out", help="run folder (default <take>/_rushes/<profile>)")
    p.add_argument("--height", type=int, choices=[480, 720], default=480, help="proxy height (default 480)")
    p.add_argument("--force", action="store_true", help="ignore the cache")
    p.set_defaults(fn=cmd_draft)

    p = sub.add_parser("status", help="stage table for a take")
    p.add_argument("take")
    common(p)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("stages", help="list stages")
    common(p, profile=False)
    p.set_defaults(fn=cmd_stages)

    p = sub.add_parser("profile", help="list, show, explain, diff, validate, create or suggest profiles")
    p.add_argument("action", choices=["list", "show", "explain", "diff", "validate", "new", "suggest", "schema"])
    p.add_argument("name", nargs="?")
    p.add_argument("other", nargs="?", help="second profile for diff")
    p.add_argument("--profile-path", action="append", default=[])
    p.add_argument("--hardware")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--keys", nargs="+", help="explain: only these keys/sections")
    p.add_argument("--extends", help="new: base profile (default talking-head)")
    p.add_argument("--dir", help="new: destination folder (hand-written default: ./profiles; --ask default: user profiles)")
    p.add_argument("--description")
    p.add_argument("--ask", action="store_true", help="new: ask first-run questions (default destination: user profiles folder)")
    p.add_argument("--answers", help="new: read the first-run answers from a JSON object instead of prompting")
    p.add_argument("--markdown", action="store_true", help="schema: print the reference as markdown")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_profile)

    p = sub.add_parser("doctor", help="detect hardware, accelerators and tools")
    p.add_argument("run", nargs="?", help="run folder: show an examples check hint when it belongs to a known example")
    p.add_argument("target", nargs="?", help="doctor sync: take folder or video file")
    p.add_argument("--rush", choices=["cam", "main"], help="doctor sync: rush role from a take (default cam when present)")
    p.add_argument("--landmarker", help="doctor sync: face_landmarker.task override (default: models registry)")
    p.add_argument(
        "--accel",
        choices=["auto", "cpu", "cuda", "rocm", "vulkan", "vaapi", "qsv", "amf", "metal", "videotoolbox", "directml", "openvino"],
    )
    p.add_argument("--profile", help="profile whose stage plan to show (default talking-head)")
    p.add_argument(
        "--wake-remote",
        action="store_true",
        help="wake the remote worker's machine (RUSHES_REMOTE_WAKE) and use the configured probe timeout; this can take "
        "up to 600 s for the wake command plus RUSHES_REMOTE_WAKE_TIMEOUT (default 180 s) of retries. By default doctor "
        "asks the worker once with a 5 s timeout per network step and wakes nothing",
    )
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("deps", help="component registry: check for updates, bump pins, generate docs")
    p.add_argument("action", choices=["check", "bump", "docs"])
    p.add_argument("ids", nargs="*")
    p.add_argument("--to", help="bump: version to pin (default: latest)")
    p.add_argument("--tier", action="append", help="check: only these licence tiers (core, plugin, reference)")
    p.add_argument("--fail-outdated", action="store_true", help="check: exit 3 when anything is outdated")
    p.add_argument("--dir", help="docs: destination (default docs/components)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_deps)

    p = sub.add_parser("models", help="model weights: list, fetch (the only network use, hash-verified), path")
    p.add_argument("action", choices=["list", "fetch", "path"])
    p.add_argument("id", nargs="?")
    p.add_argument("--accept-licence", action="store_true", help="fetch: accept a non-permissive (plugin-tier) model licence")
    p.add_argument("--core", action="store_true", help="fetch: every missing model of the core set (small, permissive)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_models)

    p = sub.add_parser("showcase", help="build a deterministic layer-by-layer reel from a passed run")
    p.add_argument("run", help="finished run folder (contains state.json, work/ and a passing out/qa.json)")
    p.add_argument("--length", type=_showcase_length, default=75, metavar="SECONDS", help="target length, 60-90 (default 75)")
    p.add_argument("--layers", help="comma-separated layer ids (default: every enabled layer)")
    p.add_argument("--out", help="output video (default <run>/out/showcase.mp4)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_showcase)

    p = sub.add_parser("examples", help="reproducible examples: list, fetch public media by hash, or check a run")
    example_commands = p.add_subparsers(dest="action", required=True)
    q = example_commands.add_parser("list", help="list registered examples and licences without network access")
    q.add_argument("--json", action="store_true")
    q.set_defaults(fn=cmd_examples)
    q = example_commands.add_parser("fetch", help="fetch one example into the user cache by size and sha256")
    q.add_argument("slug")
    q.add_argument("--json", action="store_true")
    q.set_defaults(fn=cmd_examples)
    q = example_commands.add_parser("check", help="compare one run with an example's recorded decisions and QA")
    q.add_argument("slug")
    q.add_argument("run", help="run folder to compare")
    q.add_argument("--json", action="store_true")
    q.set_defaults(fn=cmd_examples)

    p = sub.add_parser("tools", help="pinned Node tools: install (the only network use besides models fetch) or status")
    p.add_argument("action", choices=["install", "status"])
    p.add_argument("tool", choices=["hyperframes"])
    p.add_argument("--force", action="store_true", help="install: reinstall even when the pinned install is complete")
    p.add_argument(
        "--yes",
        action="store_true",
        help="install: without Node 22.19+, fetch Rushes' pinned private Node without asking",
    )
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_tools)

    p = sub.add_parser("publish", help="upload the passed master (private by default; privacy read back)")
    p.add_argument("take")
    common(p)
    p.add_argument("--out")
    p.add_argument("--privacy", choices=["private", "unlisted", "public"])
    p.add_argument("--confirm-public", action="store_true", help="required for a public upload")
    p.add_argument("--short", type=int, help="upload short N instead of the master")
    p.add_argument("--dry-run", action="store_true", help="print the request body, upload nothing")
    p.set_defaults(fn=cmd_publish)

    p = sub.add_parser(
        "review", help="write out/review/: contact sheet, a filmstrip + waveform at each cut, gate table, transcript"
    )
    p.add_argument("take")
    common(p)
    p.add_argument("--out", help="run folder (default <take>/_rushes/<profile>)")
    p.add_argument("--frames", type=int, default=8, help="frames per cut strip (default 8)")
    p.set_defaults(fn=cmd_review)

    p = sub.add_parser(
        "signoff", help="sign off cut, look, then package for the current stage keys (the render gate), or show status"
    )
    p.add_argument("action", choices=["cut", "look", "package", "status"])
    p.add_argument("take")
    common(p)
    p.add_argument("--out", help="run folder (default <take>/_rushes/<profile>)")
    p.add_argument("--note", help="free text kept with the sign-off")
    p.add_argument("--sample", help="what was reviewed (look: the sample of pieces judged at full quality)")
    p.set_defaults(fn=cmd_signoff)

    p = sub.add_parser(
        "review-pack",
        help="write work/draft/review.json + review.md: cuts, chapters, captions, graphics, overlays with stable decision ids",
    )
    p.add_argument("take")
    common(p)
    p.add_argument("--out", help="run folder (default <take>/_rushes/<profile>)")
    p.add_argument("--dest", help="folder for review.json and review.md (default <run>/work/draft)")
    p.set_defaults(fn=cmd_review_pack)

    p = sub.add_parser(
        "feedback",
        help="apply <take>/feedback.json (approve / reject / change by decision id) to edits.json, each change with its "
        "id; a decision changed since review is a conflict: exit 0, listed in data.conflicts (check it). save --file "
        "checks a feedback document and writes it; show prints the current one",
    )
    p.add_argument("action", choices=["apply", "save", "show"])
    p.add_argument("take")
    common(p)
    p.add_argument("--out", help="run folder (default <take>/_rushes/<profile>)")
    p.add_argument("--file", help="save: the feedback JSON to check and write as <take>/feedback.json (- reads stdin)")
    p.add_argument("--force", action="store_true", help="apply decisions whose rev changed since they were reviewed")
    p.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    p.add_argument("--propose", action="store_true", help="ask the LLM port for proposals from notes and text (never applied)")
    p.set_defaults(fn=cmd_feedback)

    p = sub.add_parser("cache", help="per-piece range cache of heavy engines: info, or gc (prune least recently used)")
    p.add_argument("action", choices=["info", "gc"])
    common(p)
    p.add_argument("--max-gb", type=float, help="size cap in GB (default: the profile's cache.range_max_gb)")
    p.set_defaults(fn=cmd_cache)

    p = sub.add_parser(
        "bench", help="benchmark every engine and backend of a stage on a clip (matte: speed, memory, stability, halo)"
    )
    p.add_argument("stage", choices=["matte"])
    p.add_argument("--clip", help="the benchmark clip (default with --utilization: a synthetic 1080p clip)")
    p.add_argument("--engines", nargs="+", help="engine ids, optionally with params: matte/birefnet:model=portrait")
    p.add_argument("--backend", action="append", help="only this backend (repeatable; remote:cuda = the remote worker's)")
    p.add_argument("--no-remote", action="store_true", help="ignore RUSHES_REMOTE_URL: local backends only")
    p.add_argument("--start", type=float, default=0.0, help="first second of the sub-range (default 0)")
    p.add_argument("--seconds", type=float, help="length of the sub-range (default: to the end)")
    p.add_argument("--out", help="output folder for bench-<stage>.json and the alphas (default ./bench-out)")
    p.add_argument("--seed-mask", help="first-frame subject mask (greyscale image) for engines that take one")
    p.add_argument("--sheet", help="also write a labelled side-by-side JPEG of crops from one frame")
    p.add_argument("--frame", type=int, help="sheet: source frame index (default: the middle of the range)")
    p.add_argument("--crop", action="append", help="sheet: name=x,y,w,h as fractions of the frame (repeatable)")
    p.add_argument("--utilization", action="store_true", help="record utilization and fail rows below the CPU/GPU target")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("qa", help="the QA verdict of a take's run (out/qa.json): pass, failed and warned gates")
    p.add_argument("take")
    common(p)
    p.add_argument("--out", help="run folder (default <take>/_rushes/<profile>)")
    p.set_defaults(fn=cmd_qa)

    p = sub.add_parser("mcp", help="serve the Rushes tools to an agent over MCP on stdio (spike; needs rushes[agent])")
    p.add_argument("--list", action="store_true", help="print the tool table instead of serving")
    p.add_argument("--root", help="session folder: every path argument must be inside it (default: the current folder)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_mcp)

    p = sub.add_parser("agent", help="run your own logged-in agent CLI with the Rushes tools (spike)")
    p.add_argument("--prompt", required=True, help="what to ask the agent")
    p.add_argument("--adapter", help="claude-code (default; or RUSHES_AGENT) or fake")
    p.add_argument("--max-turns", type=int, default=8, help="turn limit passed to the agent (default 8)")
    p.add_argument("--timeout", type=float, default=3600.0, help="stop the session after this many seconds (default 3600)")
    p.add_argument("--model", help="model name passed to the agent program")
    p.add_argument("--cwd", help="working folder of the session (default: the current folder)")
    p.add_argument("--script", help="fake adapter: a JSON list of [tool, arguments] calls to play")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_agent)

    p = sub.add_parser(
        "serve", help="local API and web UI for a folder of takes: 127.0.0.1 (or a private LAN address), session token"
    )
    p.add_argument("--root", default=".", help="folder whose subfolders are takes (default: the current folder)")
    p.add_argument("--host", default="127.0.0.1", help="bind address: loopback (default) or a private LAN address")
    p.add_argument("--port", type=int, default=0, help="port (default 0: a free one)")
    p.add_argument("--new-token", action="store_true", help="replace this root's saved server token")
    p.add_argument("--open", action="store_true", help="open the default browser on the tokenised URL")
    p.add_argument("--ui", help="folder of the built web UI (default: the packaged one, else a placeholder page)")
    p.add_argument("--profile-path", action="append", default=[], help="extra profile directory (repeatable)")
    p.add_argument("--json", action="store_true", help="errors as a JSON envelope (the ready line is always JSON)")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("contract", help="the JSON contract: commands, flags, error kinds, exit codes")
    p.add_argument("--json", action="store_true")
    p.add_argument("--markdown", action="store_true", help="the contract as the docs/reference/cli.md page")
    p.set_defaults(fn=cmd_contract)
    return ap


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    _Parser.json_mode = "--json" in raw or _events_on_stdout(raw)  # --events -: stdout is JSON lines only
    args = None
    try:
        args = build_parser().parse_args(raw)
        return int(args.fn(args) or 0)
    except (Exception, KeyboardInterrupt) as e:  # noqa: BLE001
        err = _as_error(e)
    if _Parser.json_mode:
        return emit(envelope(_command(args) if args else _argv_command(raw), False, {}, err), compact=_events_on_stdout(raw))
    prefix = {"profile_invalid": "profile error: ", "publish_refused": "publish refused: "}.get(err.kind, "")
    print(prefix + err.message, file=sys.stderr)
    return EXIT[err.envelope_kind]


def _read_bounded(name: str, limit: int) -> bytes:
    """``name`` (``-``: stdin) read whole, refused once it is known to pass ``limit`` bytes: a regular file by its
    size before reading, any stream by reading at most ``limit + 1`` bytes."""
    too_big = RushesError("usage", f"{name} is too large (over {limit} bytes)", fix="keep feedback to ids, votes and short notes")
    try:
        if name == "-":
            raw = sys.stdin.buffer.read(limit + 1)
        else:
            with open(name, "rb") as f:
                st = os.fstat(f.fileno())
                if stat.S_ISREG(st.st_mode) and st.st_size > limit:
                    raise too_big
                raw = f.read(limit + 1)
    except OSError as e:
        raise RushesError("usage", f"cannot read {name} ({e.strerror})", fix="pass a readable JSON file") from None
    if len(raw) > limit:
        raise too_big
    return raw


def _as_error(e: BaseException) -> RushesError:
    if isinstance(e, ProfileError):
        return RushesError(
            "profile_invalid", str(e), fix="run `rushes profile validate <name>` or `rushes profile explain <name>`"
        )
    if isinstance(e, RushesError):
        return e
    if isinstance(e, KeyboardInterrupt):
        return RushesError("interrupted", "interrupted (Ctrl-C)", fix="re-run the command")
    traceback.print_exception(e, file=sys.stderr)
    return RushesError("internal", str(e), fix="re-run without --json to see the traceback, or report a bug")


def call(argv: list[str]) -> tuple[dict, int]:
    """Run ``rushes <argv> --json`` in this process and return the envelope it would print and its exit code. The
    local API (``rushes serve``) answers through this, so its JSON is the CLI's JSON by construction."""
    from .contract import CAPTURE  # noqa: PLC0415

    raw = [*argv, "--json"] if "--json" not in argv else list(argv)
    _Parser.json_mode = True
    sink: list[dict] = []
    token = CAPTURE.set(sink)
    args = None
    try:
        try:
            args = build_parser().parse_args(raw)
            rc = int(args.fn(args) or 0)
        except (Exception, KeyboardInterrupt) as e:  # noqa: BLE001
            rc = emit(envelope(_command(args) if args else _argv_command(raw), False, {}, _as_error(e)))
        if not sink:
            rc = emit(envelope(_argv_command(raw), False, {}, RushesError("internal", "the command printed no envelope")))
        return sink[-1], rc
    finally:
        CAPTURE.reset(token)


def _argv_command(raw: list[str]) -> str:
    words = [a for a in raw if not a.startswith("-")]
    return words[0] if words else "rushes"
