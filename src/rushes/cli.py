"""rushes: raw footage in, finished video out.

  rushes run <take-dir> --profile talking-head      run the pipeline (cached; re-runs only what changed)
  rushes status <take-dir> --profile talking-head   stage table
  rushes stages                                     the stages, their layer and the profile keys each reads
  rushes profile list|show|explain|diff|validate|new|schema
  rushes doctor                                     hardware, accelerators and installed tools
  rushes deps check|bump|docs                       component registry and update tracker
  rushes publish <take-dir> --profile ...           upload (private by default, read back)

Every command takes --json for machine-readable output (agents).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .profiles import ProfileError


def _out(args: argparse.Namespace, data: object, text: str) -> None:
    print(json.dumps(data, indent=1, default=str) if getattr(args, "json", False) else text)


def _outdir(take: Path, profile: str, out: str | None) -> Path:
    return Path(out).resolve() if out else (take / "_rushes" / profile)


def _load(args: argparse.Namespace):  # noqa: ANN202
    from .profiles import load  # noqa: PLC0415

    return load(args.profile, args.profile_path, getattr(args, "hardware", None), getattr(args, "set", None))


def cmd_run(args: argparse.Namespace) -> int:
    from .pipeline import STAGE_NAMES, Ctx, load_state, run  # noqa: PLC0415

    take = Path(args.take).resolve()
    if not take.is_dir():
        print(f"take folder not found: {take}", file=sys.stderr)
        return 2
    prof = _load(args)
    for s in (args.from_, args.to, *(args.only or [])):
        if s and s not in STAGE_NAMES:
            print(f"unknown stage {s}; stages: {' '.join(STAGE_NAMES)}", file=sys.stderr)
            return 2
    ctx = Ctx(take=take, outdir=_outdir(take, prof.name, args.out), profile=prof)
    ok = run(ctx, args.from_, args.to, args.force, args.only)
    st = load_state(ctx)
    summary = {
        "ok": ok,
        "outdir": str(ctx.outdir),
        "stages": {k: v.get("status") for k, v in st["stages"].items()},
        "master": str(ctx.outdir / "out" / "master.mp4") if (ctx.outdir / "out" / "master.mp4").exists() else None,
    }
    failed = [k for k, v in st["stages"].items() if v.get("status") == "failed"]
    if failed:
        summary["error"] = st["stages"][failed[0]].get("error")
    _out(args, summary, f"{'OK' if ok else 'FAILED'}: {ctx.outdir}" + (f"\n{summary.get('error')}" if not ok else ""))
    return 0 if ok else 1


def cmd_status(args: argparse.Namespace) -> int:
    from .pipeline import STAGE_NAMES, Ctx, load_state  # noqa: PLC0415

    take = Path(args.take).resolve()
    prof = _load(args)
    st = load_state(Ctx(take=take, outdir=_outdir(take, prof.name, args.out), profile=prof))
    rows = [(k, st["stages"].get(k, {})) for k in STAGE_NAMES]
    _out(args, st, "\n".join(f"{k:<11} {s.get('status', '-'):<8} {s.get('at', ''):<21} {s.get('secs', '')}" for k, s in rows))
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
    if a == "new":
        dest = Path(args.dir or "profiles")
        p = P.new(args.name, args.extends or "talking-head", dest, args.description or "")
        print(p)
        return 0
    if not args.name:
        print("profile name required", file=sys.stderr)
        return 2
    if a == "diff":
        pa, pb = P.load(args.name, args.profile_path), P.load(args.other, args.profile_path)
        rows = P.diff(pa, pb)
        _out(
            args,
            [{"key": k, args.name: x, args.other: y} for k, x, y in rows],
            "\n".join(f"{k:<32} {json.dumps(x):<30} {json.dumps(y)}" for k, x, y in rows) or "identical",
        )
        return 0
    try:
        prof = P.load(args.name, args.profile_path, args.hardware, args.set, validate_it=(a != "validate"))
    except ProfileError as e:
        print(e, file=sys.stderr)
        return 1
    if a == "validate":
        errs = P.validate(prof)
        _out(args, {"ok": not errs, "errors": errs}, "valid" if not errs else "\n".join(errs))
        return 0 if not errs else 1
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
    return 2


def cmd_doctor(args: argparse.Namespace) -> int:
    from .hardware import STAGE_BACKENDS, asr_device, detect, ort_providers, pick_encoder, suggest_profile  # noqa: PLC0415

    caps = detect(probe_encoders=True)
    accel = args.accel or "auto"
    enc = pick_encoder(accel, "h264", caps)
    plan = {
        "render/shorts encode": f"{enc[1]} ({enc[0]})",
        "transcribe (faster-whisper)": "/".join(asr_device(accel, caps)),
        "models (onnxruntime)": ", ".join(ort_providers(accel, caps)),
    }
    data = {"caps": caps, "suggested_hardware_profile": suggest_profile(caps), "plan": plan, "stage_backends": STAGE_BACKENDS}
    if args.json:
        _out(args, data, "")
        return 0 if caps["tools"]["ffmpeg"] else 1
    L = [f"rushes {__version__} on {caps['os']} {caps['machine']}, {caps['cpu_count']} CPUs"]
    L.append("GPUs: " + (", ".join(f"{k}: {'; '.join(v['devices'])}" for k, v in caps["gpus"].items()) or "none (CPU baseline)"))
    L.append(f"Vulkan: {'yes' if caps['vulkan'] else 'no'}   VAAPI device: {caps['vaapi_device'] or 'none'}")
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
    L.append("python extras: " + ", ".join(f"{k}{'' if v else ' (-)'}" for k, v in caps["python"].items()))
    if caps["onnxruntime_providers"]:
        L.append(f"onnxruntime providers: {', '.join(caps['onnxruntime_providers'])}")
    L.append(
        f"suggested hardware profile: {data['suggested_hardware_profile']}  (rushes run ... --hardware {data['suggested_hardware_profile']})"
    )
    L.append(f"with accel={accel}: " + "; ".join(f"{k}: {v}" for k, v in plan.items()))
    print("\n".join(L))
    return 0 if caps["tools"]["ffmpeg"] else 1


def cmd_deps(args: argparse.Namespace) -> int:
    from . import deps  # noqa: PLC0415

    if args.action == "check":
        rows = deps.check(args.ids or None, args.tier or None)
        if args.json:
            print(json.dumps(rows, indent=1))
        else:
            for r in rows:
                print(
                    f"{r['status']:<9} {r['id']:<34} pinned {r['pinned'][:28]:<30} latest {r['latest']}"
                    + (f"  ({r.get('error')})" if r.get("error") else "")
                )
            out = sum(r["status"] == "outdated" for r in rows)
            print(f"{len(rows)} components, {out} outdated, {sum(r['status'] == 'error' for r in rows)} errors")
        return 3 if args.fail_outdated and any(r["status"] == "outdated" for r in rows) else 0
    if args.action == "bump":
        if not args.ids:
            print("deps bump <id> [--to VERSION]", file=sys.stderr)
            return 2
        for cid in args.ids:
            to = args.to
            if not to:
                r = deps.check([cid])[0]
                to = r["latest"]
                if not to:
                    print(f"{cid}: no latest version found ({r.get('error', r['status'])})", file=sys.stderr)
                    return 1
            old, new = deps.bump(cid, to)
            print(f"{cid}: {old} -> {new}")
        return 0
    if args.action == "docs":
        dest = Path(args.dir or "docs/components")
        dest.mkdir(parents=True, exist_ok=True)
        for name, md in deps.docs_markdown().items():
            (dest / name).write_text(md)
        print(f"wrote {dest}")
        return 0
    return 2


def cmd_publish(args: argparse.Namespace) -> int:
    from .publish.youtube import PublishError, build_body, upload  # noqa: PLC0415
    from .util import jload  # noqa: PLC0415

    take = Path(args.take).resolve()
    prof = _load(args)
    outdir = _outdir(take, prof.name, args.out)
    meta_p = outdir / "out" / "meta.json"
    qa_p = outdir / "out" / "qa.json"
    if not meta_p.exists() or not qa_p.exists() or not jload(qa_p).get("pass"):
        print("publish needs a passed run (out/qa.json pass) and out/meta.json; run `rushes run` first", file=sys.stderr)
        return 2
    meta = jload(meta_p)
    if args.short:
        sh = jload(outdir / "out" / "shorts.json")
        if not sh:
            print("no shorts in this run", file=sys.stderr)
            return 2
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
        print(f"publish refused: {e}", file=sys.stderr)
        return 3
    _out(args, res, f"uploaded {res['video_id']} privacy {res['read_back']} (requested {res['requested']})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rushes", description="Raw footage in, finished video out.")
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
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("status", help="stage table for a take")
    p.add_argument("take")
    common(p)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("stages", help="list stages")
    common(p, profile=False)
    p.set_defaults(fn=cmd_stages)

    p = sub.add_parser("profile", help="list, show, explain, diff, validate or create profiles")
    p.add_argument("action", choices=["list", "show", "explain", "diff", "validate", "new", "schema"])
    p.add_argument("name", nargs="?")
    p.add_argument("other", nargs="?", help="second profile for diff")
    p.add_argument("--profile-path", action="append", default=[])
    p.add_argument("--hardware")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--keys", nargs="+", help="explain: only these keys/sections")
    p.add_argument("--extends", help="new: base profile (default talking-head)")
    p.add_argument("--dir", help="new: destination folder (default ./profiles)")
    p.add_argument("--description")
    p.add_argument("--markdown", action="store_true", help="schema: print the reference as markdown")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_profile)

    p = sub.add_parser("doctor", help="detect hardware, accelerators and tools")
    p.add_argument(
        "--accel",
        choices=["auto", "cpu", "cuda", "rocm", "vulkan", "vaapi", "qsv", "amf", "metal", "videotoolbox", "directml", "openvino"],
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

    p = sub.add_parser("publish", help="upload the passed master (private by default; privacy read back)")
    p.add_argument("take")
    common(p)
    p.add_argument("--out")
    p.add_argument("--privacy", choices=["private", "unlisted", "public"])
    p.add_argument("--confirm-public", action="store_true", help="required for a public upload")
    p.add_argument("--short", type=int, help="upload short N instead of the master")
    p.add_argument("--dry-run", action="store_true", help="print the request body, upload nothing")
    p.set_defaults(fn=cmd_publish)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except ProfileError as e:
        print(f"profile error: {e}", file=sys.stderr)
        return 2
