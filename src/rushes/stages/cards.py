"""Source cards: present user-supplied, offline source material over a blurred A-roll plate."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import shutil
from datetime import date
from pathlib import Path

from .. import cards as C
from .. import overlays
from ..artifacts import read_artifact, schema_id, write_artifact
from ..engines.graphics import GraphicsReq
from ..engines.ports import EngineError
from ..media import count_frames
from ..pipeline import Ctx, StageFailed, stage
from ..templates import FONTS_DIR, RUNTIME_DIR, fill_params, load_spec, resolve
from ..templates.lint import lint_template
from ..timeline import from_dicts, output_fps
from ..util import log

INSTALL_FIX = "pip install 'rushes[cards]' && playwright install chromium"


def playwright_available() -> bool:
    try:
        return importlib.util.find_spec("playwright.sync_api") is not None
    except (ImportError, ModuleNotFoundError):
        return False


def browser_info() -> dict:
    """Cache-safe Playwright/Chromium identity without launching the browser."""
    try:
        installed = importlib.metadata.version("playwright")
    except importlib.metadata.PackageNotFoundError:
        installed = "missing"
    info = {"playwright": installed, "chromium_exists": False}
    if not playwright_available():
        return info
    try:
        sync_playwright = importlib.import_module("playwright.sync_api").sync_playwright
        with sync_playwright() as pw:
            executable = Path(pw.chromium.executable_path)
    except Exception:  # noqa: BLE001 - an incomplete optional install is a cache input, not a crash
        return info | {"chromium_error": "browser inspection failed"}
    info["chromium_path"] = hashlib.sha256(str(executable).encode()).hexdigest()[:16]
    info["chromium_exists"] = executable.is_file()
    if executable.is_file():
        stat = executable.stat()
        info["chromium_file"] = [stat.st_size, stat.st_mtime_ns]
    return info


def cards_edits(ctx: Ctx) -> list[Path]:
    """A keyed copy of edits.json's source-card entries and vetoes, isolated from unrelated edit changes."""
    path = ctx.w("edits_cards.json")
    items = []
    for source in ctx.edits().get("cards") or []:
        item = C.safe_card_data(dict(source))
        if "url" in item:
            item["url"] = C.safe_url(item["url"])
        items.append(item)
    if not items:
        path.unlink(missing_ok=True)
        return []
    wanted = {"schema": schema_id("edits_cards"), "cards": items}
    try:
        same = json.loads(path.read_text()) == wanted
    except (OSError, ValueError):
        same = False
    if not same:
        write_artifact(path, "edits_cards", {"cards": items})
    return [path]


def _source(source: dict, base: Path) -> dict:
    """Resolve user-supplied material relative to the file that declared it."""
    item = dict(source)
    for key in ("html", "screenshot"):
        if item.get(key):
            path = Path(str(item[key])).expanduser()
            item[key] = str((base / path).absolute() if not path.is_absolute() else path.absolute())
    return item


def _sources(ctx: Ctx, edit_cards: list[dict] | None = None) -> list[dict]:
    profile_base = ctx.profile.path.parent
    profile_sources = [_source(item, profile_base) for item in ctx.p("cards.sources") or []]
    edits = edit_cards if edit_cards is not None else ctx.edits().get("cards") or []
    edit_sources = [_source(item, ctx.take) for item in edits if item.get("phrase") or item.get("trigger")]
    return [*profile_sources, *edit_sources]


def _inputs(ctx: Ctx) -> list[Path]:
    if not ctx.p("cards.enabled", False):
        return []
    edits = cards_edits(ctx)
    sources = _sources(ctx)
    dependencies: list[Path] = []
    if any(source.get("html") for source in sources):
        dependency = ctx.w("cards_playwright.txt")
        stamp = json.dumps(browser_info(), sort_keys=True) + "\n"
        if not dependency.exists() or dependency.read_text() != stamp:
            dependency.write_text(stamp)
        dependencies.append(dependency)
    local_files: list[Path] = []
    for source in sources:
        for key in ("html", "screenshot"):
            if not source.get(key):
                continue
            path = Path(source[key])
            if key == "html":
                local_files.extend(C.local_page_files(path, lambda message: log(f"WARNING: cards: {message}")))
            elif not path.name.startswith(".") and path.suffix.casefold() in C.LOCAL_PAGE_EXTENSIONS:
                local_files.append(path)
            else:
                log("WARNING: cards: ignored supplied screenshot with a dotfile name or disallowed extension")
    template = resolve("source-card/clean")
    assets = sorted(p for p in template.rglob("*") if p.is_file())
    assets += sorted(p for p in RUNTIME_DIR.iterdir() if p.is_file())
    assets += sorted(p for p in FONTS_DIR.iterdir() if p.is_file())
    font_dir = ctx.p("brand_values.font_dir")
    if font_dir and Path(font_dir).is_dir():
        assets += sorted(p for p in Path(font_dir).iterdir() if p.is_file())
    return (
        [
            ctx.w("edl.json"),
            ctx.w("words.json"),
            ctx.w("sentences.json"),
        ]
        + edits
        + dependencies
        + local_files
        + assets
    )


def _record(ctx: Ctx, reason: str | None, cards: list[dict] | None = None, dropped: list[dict] | None = None, **extra) -> None:  # noqa: ANN003
    write_artifact(
        ctx.w("cards.json"),
        "cards",
        C.safe_card_data({"reason": reason, "cards": cards or [], "dropped": dropped or [], **extra}),
    )


def load_cards(ctx: Ctx) -> list[dict]:
    path = ctx.w("cards.json")
    return list(read_artifact(path, "cards").get("cards") or []) if path.exists() else []


def cards_input(ctx: Ctx) -> list[Path]:
    """Cards manifest for later picture stages, only when at least one card was placed."""
    try:
        return [ctx.w("cards.json")] if load_cards(ctx) else []
    except Exception:  # noqa: BLE001
        return [ctx.w("cards.json")]


def opaque_frames(ctx: Ctx) -> list[list]:
    """Output frame ranges where the card scene owns the picture and camera moves must stop."""
    path = ctx.w("cards.json")
    doc = read_artifact(path, "cards") if path.exists() else {}
    fps = float(doc.get("fps") or 30.0)
    return [[int(c["f0"]), int(c["f1"]), str(c["id"]), round(float(c.get("fade") or 0.35) * fps)] for c in doc.get("cards") or []]


def _notice(ctx: Ctx, message: str, fix: str) -> None:
    log(f"WARNING: {message}; fix: {fix}")
    ctx.events.notice("warning", message, fix=fix)


def _events(ctx: Ctx, considered: list[dict]) -> None:
    for k, raw in enumerate(considered):
        c = C.safe_card_data(raw)
        ctx.events.considering(c["subject"], c["candidates"], c["criteria"], c["scores"])
        ctx.events.decided(
            c["subject"],
            c["reason"],
            chosen=c["chosen"],
            decision_id=c["decision_id"],
            rejected=c["rejected"],
            confidence=c["confidence"],
        )
        ctx.events.progress(piece=k, pieces=len(considered))


@stage(
    "cards",
    reads=["cards", "render.width", "render.height", "brand_values"],
    inputs=_inputs,
    outputs=["work/cards.json"],
    engine="graphics",
    tool="ffmpeg",
)
def cards(ctx: Ctx) -> None:
    """Render local source material named in the kept transcript, without network access."""
    shutil.rmtree(ctx.w("cards"), ignore_errors=True)
    if not ctx.p("cards.enabled", False):
        _record(ctx, "cards.enabled = false")
        return
    edl = read_artifact(ctx.w("edl.json"), "edl")
    words = read_artifact(ctx.w("words.json"), "words") if ctx.w("words.json").exists() else []
    sentences = read_artifact(ctx.w("sentences.json"), "sentences") if ctx.w("sentences.json").exists() else []
    edit_cards = (read_artifact(ctx.w("edits_cards.json"), "edits_cards") if ctx.w("edits_cards.json").exists() else {}).get(
        "cards"
    ) or []
    sources = _sources(ctx, edit_cards)
    fps = output_fps(edl)
    p = C.plan(
        words,
        sentences,
        from_dicts(edl["pieces"], fps),
        float(edl["runtime"]),
        fps,
        sources,
        min_s=float(ctx.p("cards.min_s", 3.0)),
        max_s=float(ctx.p("cards.max_s", 6.0)),
        vetoes=[c for c in edit_cards if "t" in c],
    )
    if not p.cards:
        _events(ctx, p.considered)
        _record(ctx, "no source trigger placed a card", dropped=p.dropped)
        return

    material_fix = 'add html = "path/to/page.html" or screenshot = "path/to/page.png" to the named source'
    renderable = []
    dropped = list(p.dropped)
    for card in p.cards:
        kinds = [key for key in ("_html", "_screenshot") if card.get(key)]
        if len(kinds) != 1:
            detail = "supply exactly one local HTML file or screenshot image; network capture is unavailable in rc3"
            dropped.append(card | {"reason": detail})
            _notice(ctx, f"cards: {C.safe_url(card['url'])} skipped ({detail})", material_fix)
            continue
        material = Path(card[kinds[0]])
        if not material.is_file():
            detail = f"supplied local {kinds[0][1:]} file was not found"
            dropped.append(card | {"reason": detail})
            _notice(ctx, f"cards: {C.safe_url(card['url'])} skipped ({detail})", material_fix)
            continue
        renderable.append(card)
    if not renderable:
        _record(ctx, "no named source supplied usable local material", dropped=dropped)
        return

    needs_browser = any(card.get("_html") for card in renderable)
    browser = browser_info() if needs_browser else None
    if browser is not None and (browser["playwright"] == "missing" or not browser["chromium_exists"]):
        missing = "Playwright is not installed" if browser["playwright"] == "missing" else "Chromium is not installed"
        skipped = sum(bool(card.get("_html")) for card in renderable)
        msg = f"cards: {missing}; {skipped} local HTML source card(s) skipped"
        _notice(ctx, msg, INSTALL_FIX)
        screenshots = [card for card in renderable if card.get("_screenshot")]
        dropped.extend({**card, "reason": missing} for card in renderable if card.get("_html"))
        renderable = screenshots
    if not renderable:
        _record(
            ctx,
            msg,
            dropped=dropped,
            notice={"message": msg, "fix": INSTALL_FIX},
        )
        raise StageFailed(msg, fix=INSTALL_FIX)
    try:
        engine = ctx.engines.select("graphics")
    except EngineError as e:
        msg = f"cards: graphics engine unavailable; {len(renderable)} source card(s) skipped"
        _notice(ctx, msg, e.fix or "rushes tools install hyperframes")
        _record(
            ctx,
            msg,
            dropped=dropped + [{**c, "reason": "graphics engine unavailable"} for c in renderable],
            notice={"message": msg, "fix": e.fix},
        )
        return

    template = resolve("source-card/clean")
    errors = lint_template(template)
    if errors:
        raise StageFailed(
            f"template {template} fails the lint: {'; '.join(errors[:5])}", kind="gate_failed", fix="fix the template"
        )
    spec = load_spec(template)
    W, H = int(ctx.p("render.width")), int(ctx.p("render.height"))
    box = C.CARD_BOX
    bw, bh = max(2, round(box[2] * W / 2) * 2), max(2, round(box[3] * H / 2) * 2)
    brand = ctx.profile.section("brand_values")
    accent = str(ctx.p("cards.accent", "#e7c85b"))
    extra: dict = {"scale": H / 1080, "colors": {"accent": accent}}
    if brand.get("font") and brand.get("font_dir"):
        extra |= {"font_family": brand["font"], "font_dir": str(brand["font_dir"])}
    folder = ctx.w("cards")
    folder.mkdir(parents=True, exist_ok=True)
    done = []
    browser_failure = None
    today = date.today().isoformat()
    for n, card in enumerate(renderable):
        try:
            capture_image = folder / f"capture-{n:04d}.png"
            if card.get("_html"):
                capture = C.capture_html(Path(card["_html"]), card["phrase"], capture_image)
            else:
                capture = C.capture_screenshot(Path(card["_screenshot"]), capture_image, len(card.get("marker") or []))
            boxes = list(capture.get("boxes") or [])
            timing = list(card.get("marker") or [])
            if not boxes:
                raise RuntimeError("the trigger phrase was not found in the captured page text")
            markers = [{**b, **timing[min(i, len(timing) - 1)]} for i, b in enumerate(boxes)] if timing else []
            params = fill_params(
                spec,
                {
                    "source_caption": C.source_caption(card["url"], capture.get("metadata"), today),
                    "marker_json": json.dumps(markers, separators=(",", ":")),
                    "image_width": str(int(capture["width"])),
                    "image_height": str(int(capture["height"])),
                    "tilt_deg": str(float(ctx.p("cards.tilt_deg", 4.5))),
                },
            )
            req = GraphicsReq(
                template,
                {**params, **extra},
                (card["f1"] - card["f0"]) / fps,
                fps,
                bw,
                bh,
                assets={"page.png": Path(capture["image"])},
            )
            result, _backend, scratch = engine.attempt(req, ctx)
            clip = folder / f"card-{n:04d}.mov"
            shutil.copyfile(result.clip, clip)
            if scratch is not None:
                shutil.rmtree(scratch, ignore_errors=True)
            expected = card["f1"] - card["f0"]
            if count_frames(clip) != expected:
                raise StageFailed(f"{clip.name}: source card clip is not {expected} frames", kind="gate_failed")
            overlay_id = f"source-card-{n:04d}"
            overlays.register(
                ctx,
                overlay_id,
                "source-card",
                card["out0"],
                card["out1"],
                box,
                clip,
                18,
                fade=(float(card["fade"]), float(card["fade"])),
                plate={"blur": 18.0, "dim": 0.48},
            )
            done.append(
                card
                | {
                    "overlay": overlay_id,
                    "clip": str(clip),
                    "capture": str(capture["image"]),
                    "capture_kind": str(capture["kind"]),
                    "metadata": capture.get("metadata") or {},
                    "source_caption": params["source_caption"],
                    "tilt_deg": float(params["tilt_deg"]),
                    "accent": accent,
                }
            )
        except (EngineError, StageFailed):
            raise
        except Exception as e:  # noqa: BLE001 - one bad local source does not lose the rest of the cards
            detail = C.safe_error(e)
            reason = f"capture/render failed: {detail}"
            dropped.append(card | {"reason": reason})
            browser_missing = isinstance(e, (ImportError, ModuleNotFoundError))
            if browser_missing:
                browser_failure = reason
            _notice(
                ctx,
                f"cards: {C.safe_url(card['url'])} skipped ({detail})",
                INSTALL_FIX if browser_missing else "check the supplied local source file",
            )
    _events(ctx, [c for c in p.considered if c.get("decision_id") in {d["id"] for d in done}])
    reason = None if done else "no local source material could be rendered"
    _record(ctx, reason, done, dropped, engine=engine.manifest.id, fps=fps)
    if browser_failure:
        raise StageFailed(f"cards: browser unavailable: {browser_failure}", fix=INSTALL_FIX)
    log(f"cards: {len(done)} placed, {len(dropped)} skipped")
