"""Offline source cards tied to a spoken, named source."""

from __future__ import annotations

import json
import ntpath
import nturl2path
import os
import socket
import subprocess
import sys
import threading
import time
from html.parser import HTMLParser
from pathlib import Path, PureWindowsPath
from urllib.request import url2pathname

import pytest
from PIL import Image

from rushes.captions_place import place_cues
from rushes.timeline import frame_pieces

FPS = 30.0
FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "source_cards"


def _words(text: str, start: float = 0.0, step: float = 0.5) -> list[dict]:
    return [{"w": word, "t0": start + i * step, "t1": start + i * step + 0.35, "i": i} for i, word in enumerate(text.split())]


class _VisibleHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hidden = 0
        self.tags: set[str] = set()
        self.text: list[str] = []

    def handle_starttag(self, tag, _attrs):  # noqa: ANN001
        self.tags.add(tag)
        if tag in ("script", "style"):
            self.hidden += 1

    def handle_endtag(self, tag):  # noqa: ANN001
        if tag in ("script", "style"):
            self.hidden -= 1

    def handle_data(self, data):  # noqa: ANN001
        if not self.hidden and data.strip():
            self.text.append(data.strip())


def test_detects_named_local_source_and_spoken_url_without_fetching():
    from rushes.cards import detect

    words = _words("read the field note and then https://example.com/second today")
    sources = [
        {
            "phrase": "the field note",
            "url": "https://example.com/note",
            "html": "/local/note.html",
        }
    ]
    got = detect(words, sources)
    assert [(item["phrase"], item["url"], item["w0"], item["w1"]) for item in got] == [
        ("the field note", "https://example.com/note", 1, 3),
        ("https://example.com/second", "https://example.com/second", 6, 6),
    ]
    assert got[0]["_html"] == "/local/note.html"
    assert "_html" not in json.dumps(__import__("rushes.cards", fromlist=["safe_card_data"]).safe_card_data(got[0]))


def test_clean_url_is_only_a_safe_source_label():
    from rushes.cards import clean_url, safe_url

    assert clean_url("https://EXAMPLE.com/note?token=secret#fragment") == "https://example.com/note"
    assert clean_url("https://user:secret@example.com/note") == ""
    assert clean_url("file:///tmp/note.html") == ""
    assert safe_url("https://[") == "invalid HTTP(S) URL"


def test_card_timing_is_three_to_six_seconds_and_sentence_bounded():
    from rushes.cards import plan

    words = _words("please read the field note carefully today . another sentence follows here", start=1.0)
    sentences = [
        {"id": 0, "w0": 0, "w1": 7, "t0": words[0]["t0"], "t1": words[7]["t1"]},
        {"id": 1, "w0": 8, "w1": 11, "t0": words[8]["t0"], "t1": words[11]["t1"]},
    ]
    [card] = plan(
        words,
        sentences,
        frame_pieces([(0.0, 12.0)], FPS),
        12.0,
        FPS,
        [{"phrase": "the field note", "url": "https://example.com/note", "screenshot": "/local/note.png"}],
    ).cards
    assert 3.0 <= card["out1"] - card["out0"] <= 6.0
    assert card["out1"] <= words[7]["t1"] + 1 / FPS
    assert card["f0"] == round(card["out0"] * FPS)
    assert card["f1"] == round(card["out1"] * FPS)
    assert card["reason"] == "trigger phrase 'the field note' names https://example.com/note"


def test_two_cards_at_the_same_position_are_never_scheduled_on_top_of_each_other():
    from rushes.cards import plan

    words = _words("the first source and the second source are both useful today", start=1.0)
    got = plan(
        words,
        [{"id": 0, "w0": 0, "w1": len(words) - 1}],
        frame_pieces([(0.0, 12.0)], FPS),
        12.0,
        FPS,
        [
            {"phrase": "the first source", "url": "https://example.com/one", "screenshot": "/one.png"},
            {"phrase": "the second source", "url": "https://example.com/two", "screenshot": "/two.png"},
        ],
    )
    assert len(got.cards) == 1 and len(got.dropped) == 1
    assert "overlaps" in got.dropped[0]["reason"]


def test_short_sentence_drops_instead_of_crossing_its_boundary():
    from rushes.cards import plan

    words = _words("the field note . unrelated words continue", start=1.0)
    sentences = [
        {"id": 0, "w0": 0, "w1": 3, "t0": words[0]["t0"], "t1": words[3]["t1"]},
        {"id": 1, "w0": 4, "w1": 6, "t0": words[4]["t0"], "t1": words[6]["t1"]},
    ]
    got = plan(
        words,
        sentences,
        frame_pieces([(0.0, 8.0)], FPS),
        8.0,
        FPS,
        [{"phrase": "the field note", "url": "https://example.com/note", "html": "/note.html"}],
    )
    assert got.cards == []
    assert got.dropped[0]["out1"] <= words[3]["t1"] + 1 / FPS


def test_marker_sweep_uses_the_spoken_words_relative_to_the_card():
    from rushes.cards import marker_timing

    words = _words("the field note", start=4.0, step=0.4)
    got = marker_timing(words, 0, 2, card_out0=3.5, pieces=frame_pieces([(0.0, 10.0)], FPS))
    assert got == [
        {"word": "the", "t0": 0.5, "t1": 0.85, "progress": 1 / 3},
        {"word": "field", "t0": 0.9, "t1": 1.25, "progress": 2 / 3},
        {"word": "note", "t0": 1.3, "t1": 1.65, "progress": 1.0},
    ]


def test_card_box_moves_a_caption_clear():
    from rushes.cards import CARD_BOX

    cfg = {
        "place": "auto",
        "position": 0.915,
        "candidates": [0.82, 0.7, 0.16],
        "busy": 0.06,
        "halo_above": 150,
        "size": 0.045,
        "max_chars": 32,
        "lines": 1,
    }
    x, y, w, h = CARD_BOX
    overlay = {
        "id": "card-0000",
        "owner": "cards",
        "out0": 1.0,
        "out1": 5.0,
        "box": {"x": x, "y": y, "w": w, "h": h},
        "z": 18,
    }
    [placed] = place_cues(
        [{"t0": 2.0, "t1": 3.0, "text": "A readable caption line"}],
        {"samples": []},
        [overlay],
        None,
        cfg,
        1920,
        1080,
    )
    assert placed["baseline"] == 0.16
    assert not placed.get("warning")


@pytest.mark.parametrize(
    ("fixture_name", "phrase", "content_tag"),
    [
        ("github_readme.html", "bounded source capture", "article"),
        ("docs_page.html", "deterministic profile layers", "main"),
        ("news_article.html", "local transit project", "article"),
    ],
)
def test_js_off_page_fixtures_are_server_rendered_and_capture_ready(fixture_name, phrase, content_tag):  # noqa: ANN001
    html = (FIXTURE_ROOT / fixture_name).read_text()
    parsed = _VisibleHTML()
    parsed.feed(html)
    visible = " ".join(parsed.text).casefold()
    assert "<script" not in html.casefold()
    assert {"html", "head", "style", "body", content_tag} <= parsed.tags
    assert phrase in visible
    assert len(visible) > 180


@pytest.mark.parametrize(
    ("fixture_name", "phrase"),
    [
        ("github_readme.html", "bounded source capture"),
        ("docs_page.html", "deterministic profile layers"),
        ("news_article.html", "local transit project"),
    ],
)
def test_js_off_page_fixtures_render_offline_in_chromium(tmp_path, fixture_name, phrase):  # noqa: ANN001
    from rushes.cards import BrowserUnavailableError, browser_info, capture_html

    browser = browser_info()
    if browser["playwright"] == "missing":
        pytest.skip("Playwright is not installed")
    if not browser["chromium_exists"]:
        pytest.skip("Chromium is not installed")
    screenshot = tmp_path / f"{Path(fixture_name).stem}.png"
    try:
        got = capture_html(FIXTURE_ROOT / fixture_name, phrase, screenshot)
    except BrowserUnavailableError as error:
        pytest.skip(f"Chromium cannot start in this environment: {type(error).__name__}")
    assert got["kind"] == "html" and got["boxes"]
    with Image.open(screenshot) as image:
        assert image.width >= 1000 and image.height >= 700


def test_local_html_browser_cannot_open_a_loopback_socket(tmp_path):
    from rushes.cards import browser_info, capture_html

    browser = browser_info()
    if not browser["chromium_exists"]:
        pytest.skip("Chromium is not installed")

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = listener.getsockname()[1]
    target = f"http://127.0.0.1:{port}"
    html = tmp_path / "hostile.html"
    html.write_text(
        f"""<!doctype html><html><head>
        <link rel="preconnect" href="{target}">
        <link rel="dns-prefetch" href="//127.0.0.1:{port}">
        </head><body><p>offline field note</p><img src="{target}/image.png">
        <script>fetch('{target}/fetch'); new WebSocket('ws://127.0.0.1:{port}/socket');</script>
        </body></html>"""
    )
    try:
        capture_html(html, "offline field note", tmp_path / "capture.png", timeout_ms=5_000)
        listener.settimeout(0.25)
        with pytest.raises(TimeoutError):
            listener.accept()
    finally:
        listener.close()


def test_chromium_launch_replaces_playwright_disable_features_with_merged_switch(monkeypatch):
    from rushes.cards import (
        _DISABLED_BROWSER_FEATURES,
        _PLAYWRIGHT_DISABLED_BROWSER_FEATURES,
        _RUSHES_DISABLED_BROWSER_FEATURES,
    )
    from rushes.cards_browser import _chromium_launch_options

    monkeypatch.setattr("rushes.cards_browser.importlib.metadata.version", lambda _name: "1.65.3")
    options = _chromium_launch_options(5_000, 1234)
    disable_features = [arg for arg in options["args"] if arg.startswith("--disable-features=")]
    assert len(disable_features) == 1
    features = set(disable_features[0].partition("=")[2].split(","))
    assert features == set(_DISABLED_BROWSER_FEATURES)
    assert "MediaRouter" in features
    assert set(_RUSHES_DISABLED_BROWSER_FEATURES) <= features
    assert options["ignore_default_args"] == [f"--disable-features={','.join(_PLAYWRIGHT_DISABLED_BROWSER_FEATURES)}"]


def test_chromium_launch_refuses_unknown_playwright_minor_outside_namespace(monkeypatch):
    from rushes.cards import UNSUPPORTED_PLAYWRIGHT_ERROR
    from rushes.cards_browser import _chromium_launch_options

    monkeypatch.setattr("rushes.cards_browser.importlib.metadata.version", lambda _name: "1.66.0")
    monkeypatch.delenv("_RUSHES_CARDS_NETWORK_NAMESPACE", raising=False)

    with pytest.raises(RuntimeError, match=f"^{UNSUPPORTED_PLAYWRIGHT_ERROR}$"):
        _chromium_launch_options(5_000, 1234)


def test_chromium_launch_allows_unknown_playwright_minor_inside_namespace(monkeypatch):
    from rushes.cards import _DISABLED_BROWSER_FEATURES
    from rushes.cards_browser import _chromium_launch_options

    monkeypatch.setattr("rushes.cards_browser.importlib.metadata.version", lambda _name: "1.66.0")
    monkeypatch.setenv("_RUSHES_CARDS_NETWORK_NAMESPACE", "1")
    monkeypatch.setattr("rushes.cards_browser.sys.platform", "linux")

    options = _chromium_launch_options(5_000, 1234)
    disable_features = [arg for arg in options["args"] if arg.startswith("--disable-features=")]
    assert disable_features == [f"--disable-features={','.join(_DISABLED_BROWSER_FEATURES)}"]


def test_local_html_resource_hints_are_removed_before_loading(tmp_path):
    from rushes.cards import _sanitize_local_html

    html = tmp_path / "page.html"
    html.write_text(
        """<link rel="stylesheet" href="page.css">
        <link rel="preconnect" href="https://example.com">
        <link rel="DNS-PREFETCH" href="https://example.com">
        <link rel="prefetch" href="https://example.com/a">
        <link rel="prerender" href="https://example.com/b">
        <link rel="modulepreload" href="https://example.com/c">"""
    )

    sanitized = _sanitize_local_html(html)

    assert 'rel="stylesheet"' in sanitized
    assert not any(
        rel in sanitized.casefold() for rel in ("preconnect", "dns-prefetch", "prefetch", "prerender", "modulepreload")
    )


def test_local_page_files_include_only_referenced_bounded_assets(tmp_path):
    from rushes.cards import local_page_files

    root = tmp_path / "source"
    (root / "styles").mkdir(parents=True)
    (root / "images").mkdir()
    (root / "fonts").mkdir()
    html = root / "index.html"
    html.write_text(
        """<link rel="stylesheet" href="styles/main.css">
        <style>.hero { background: url('images/inline.webp') }</style>
        <img src="images/main.png" srcset="images/two.jpg 2x, images/three.gif 3x">
        <img src=".secret.png"><img src="unrelated.txt"><img src="escape.png">"""
    )
    (root / "styles" / "main.css").write_text(
        "@import 'theme.css'; .icon { background: url('../images/icon.svg') } @font-face { src: url('../fonts/body.woff2') }"
    )
    (root / "styles" / "theme.css").write_text("body { background: url('../images/nested.png') }")
    for name in ("inline.webp", "main.png", "two.jpg", "three.gif", "icon.svg", "nested.png"):
        (root / "images" / name).write_bytes(b"asset")
    (root / "fonts" / "body.woff2").write_bytes(b"font")
    (root / ".secret.png").write_bytes(b"secret")
    (root / "unrelated.txt").write_text("unrelated")
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"outside")
    (root / "escape.png").symlink_to(outside)
    notices = []

    got = local_page_files(html, notices.append)

    assert {path.relative_to(root).as_posix() for path in got} == {
        "index.html",
        "styles/main.css",
        "styles/theme.css",
        "images/inline.webp",
        "images/main.png",
        "images/two.jpg",
        "images/three.gif",
        "images/icon.svg",
        "fonts/body.woff2",
    }
    assert root / "images" / "nested.png" not in got  # imported CSS is not followed a second level
    assert notices and any("dotfile" in notice for notice in notices)
    assert any("outside" in notice for notice in notices)
    assert any("extension" in notice for notice in notices)


def test_local_page_files_enforce_file_and_byte_caps(tmp_path):
    from rushes.cards import LOCAL_PAGE_MAX_BYTES, LOCAL_PAGE_MAX_FILES, local_page_files

    html = tmp_path / "index.html"
    names = [f"image-{number}.png" for number in range(LOCAL_PAGE_MAX_FILES)]
    html.write_text("".join(f'<img src="{name}">' for name in names) + '<img src="huge.png">')
    for name in names:
        (tmp_path / name).write_bytes(b"x")
    with (tmp_path / "huge.png").open("wb") as file:
        file.truncate(LOCAL_PAGE_MAX_BYTES + 1)
    notices = []

    got = local_page_files(html, notices.append)

    assert len(got) == LOCAL_PAGE_MAX_FILES
    assert any("file-count cap" in notice for notice in notices)

    html.write_text('<img src="huge.png">')
    notices.clear()
    assert local_page_files(html, notices.append) == [html.resolve()]
    assert any("size cap" in notice for notice in notices)


def test_cards_inputs_do_not_walk_the_html_directory(ctx_factory, tmp_path, monkeypatch):
    from rushes.stages import cards as stage

    html = tmp_path / "page.html"
    image = tmp_path / "shown.png"
    unrelated = tmp_path / "unrelated.png"
    html.write_text('<img src="shown.png">')
    image.write_bytes(b"shown")
    unrelated.write_bytes(b"unrelated")
    ctx = ctx_factory(
        **{
            "cards.enabled": True,
            "cards.sources": [{"phrase": "page", "url": "https://example.com", "html": str(html)}],
        }
    )
    monkeypatch.setattr(stage, "browser_info", lambda: {"playwright": "test", "chromium_exists": True})

    inputs = stage._inputs(ctx)

    assert html.resolve() in inputs and image.resolve() in inputs
    assert unrelated.resolve() not in inputs


def test_local_route_allows_only_discovered_page_files(tmp_path):
    from rushes.cards import _local_route

    root = tmp_path / "source"
    root.mkdir()
    html = root / "index.html"
    inside = root / "style.css"
    unreferenced = root / "unreferenced.css"
    outside = tmp_path / "secret.css"
    html.write_text('<link rel="stylesheet" href="style.css">')
    inside.write_text("body {}")
    unreferenced.write_text("body {}")
    outside.write_text("secret")
    actions = []

    class Route:
        def continue_(self):
            actions.append("allow")

        def abort(self, reason):  # noqa: ANN001
            actions.append(("block", reason))

    guard = _local_route(html)
    for url in (
        html.as_uri(),
        inside.as_uri(),
        unreferenced.as_uri(),
        outside.as_uri(),
        "https://example.com/style.css",
        "data:text/plain,test",
    ):
        guard(Route(), type("Request", (), {"url": url})())
    assert actions == [
        "allow",
        "allow",
        ("block", "blockedbyclient"),
        ("block", "blockedbyclient"),
        ("block", "blockedbyclient"),
        ("block", "blockedbyclient"),
    ]


@pytest.mark.parametrize(
    ("url", "decoder", "path_type", "expected"),
    [
        ("file:///tmp/source%20card.html", url2pathname, Path, Path("/tmp/source card.html")),
        (
            "file:///C:/source%20card.html",
            nturl2path.url2pathname,
            PureWindowsPath,
            PureWindowsPath(ntpath.join("C:\\", "source card.html")),
        ),
        ("file://server/share/card.html", url2pathname, Path, None),
        ("file://server/share/card.html", nturl2path.url2pathname, PureWindowsPath, None),
    ],
)
def test_file_url_path_uses_os_semantics_and_refuses_hosts(url, decoder, path_type, expected):  # noqa: ANN001
    from rushes.cards import _file_url_path

    assert _file_url_path(url, decoder=decoder, path_type=path_type) == expected


def test_capture_deadline_kills_a_wedged_start_process_group(tmp_path, monkeypatch):
    from rushes.cards import capture_html

    html = tmp_path / "page.html"
    output = tmp_path / "capture.png"
    group_file = tmp_path / "group"
    html.write_text("<p>field note</p>")
    monkeypatch.setenv("_RUSHES_TEST_CARDS_WEDGE_START", str(group_file))
    started = time.monotonic()

    with pytest.raises(TimeoutError, match="deadline"):
        capture_html(html, "field note", output, timeout_ms=500)

    assert time.monotonic() - started < 1.5
    group = int(group_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.killpg(group, 0)
    assert not output.exists() and not output.with_suffix(".part.png").exists()


def test_browser_info_deadline_kills_a_wedged_start_process_group(tmp_path, monkeypatch):
    from rushes.cards import browser_info

    group_file = tmp_path / "group"
    monkeypatch.setenv("_RUSHES_TEST_CARDS_WEDGE_START", str(group_file))
    started = time.monotonic()

    got = browser_info(timeout_ms=500)

    assert time.monotonic() - started < 1.5
    assert got["chromium_error"] == "browser inspection timed out"
    group = int(group_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.killpg(group, 0)


def test_worker_exit_kills_a_detached_child(tmp_path, monkeypatch):
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux subreaper test")

    from rushes.cards import _run_browser

    marker = tmp_path / "detached-pid"
    monkeypatch.setenv("_RUSHES_TEST_CARDS_DETACHED_CHILD", str(marker))

    _run_browser({"operation": "info"}, 2_000)

    pid = int(marker.read_text())
    deadline = time.monotonic() + 2
    while Path(f"/proc/{pid}").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not Path(f"/proc/{pid}").exists()


def _process_label(pid: int) -> str:
    if sys.platform.startswith("linux"):
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0", 1)[0].decode(errors="replace")
            name = Path(f"/proc/{pid}/comm").read_text().strip()
            return f"{name} {command}"
        except OSError:
            return ""
    try:
        result = subprocess.run(
            ["ps", "-o", "comm=", "-p", str(pid)],
            check=False,
            capture_output=True,
            text=True,
            timeout=1,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip()


def test_capture_deadline_kills_chromium_started_in_a_detached_group(tmp_path, monkeypatch):
    if os.name != "posix":
        pytest.skip("POSIX process inspection test")

    from rushes.cards import BrowserUnavailableError, _descendant_pids, browser_info, capture_html

    browser = browser_info()
    if browser["playwright"] == "missing":
        pytest.skip("Playwright is not installed")
    if not browser["chromium_exists"]:
        pytest.skip("Chromium is not installed")

    html = tmp_path / "page.html"
    output = tmp_path / "capture.png"
    wedge_file = tmp_path / "page-wedge"
    html.write_text("<p>field note</p>")
    monkeypatch.setenv("_RUSHES_TEST_CARDS_WEDGE_PAGE", str(wedge_file))
    errors: list[BaseException] = []

    def capture() -> None:
        try:
            capture_html(html, "field note", output, timeout_ms=5_000)
        except BaseException as error:  # noqa: BLE001 - the exception crosses the test thread boundary
            errors.append(error)

    thread = threading.Thread(target=capture)
    thread.start()
    marker_deadline = time.monotonic() + 5
    while not wedge_file.is_file() and thread.is_alive() and time.monotonic() < marker_deadline:
        time.sleep(0.01)
    if errors and isinstance(errors[0], BrowserUnavailableError):
        pytest.skip(f"Chromium cannot start in this environment: {type(errors[0]).__name__}")
    assert wedge_file.is_file(), errors

    worker_pid = int(wedge_file.read_text())
    launched = {
        pid: label
        for pid in _descendant_pids({worker_pid})
        if "chrome" in (label := _process_label(pid)).casefold() or "headless_shell" in label.casefold()
    }
    assert launched, {pid: _process_label(pid) for pid in _descendant_pids({worker_pid})}

    thread.join(timeout=7)
    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], TimeoutError)
    survival_deadline = time.monotonic() + 2
    survivors = launched
    while survivors and time.monotonic() < survival_deadline:
        survivors = {pid: label for pid, label in launched.items() if _process_label(pid) == label}
        if survivors:
            time.sleep(0.02)
    assert not survivors
    assert not output.exists() and not output.with_suffix(".part.png").exists()


def test_user_screenshot_is_copied_and_gets_word_timed_marker_boxes(tmp_path):
    from rushes.cards import capture_screenshot

    source = tmp_path / "provided.png"
    copied = tmp_path / "work" / "capture.png"
    Image.new("RGB", (1200, 800), "navy").save(source)
    got = capture_screenshot(source, copied, 3)
    assert got["kind"] == "screenshot" and got["width"] == 1200 and got["height"] == 800
    assert len(got["boxes"]) == 3 and copied.is_file()


def test_source_caption_prefers_local_html_metadata():
    from rushes.cards import source_caption

    assert (
        source_caption(
            "https://example.com/notes/field",
            {"publisher": "Field Desk", "date": "2026-10-22"},
            "2026-12-10",
        )
        == "FIELD DESK - EXAMPLE.COM/NOTES/FIELD - 22 OCTOBER 2026"
    )


def _write_card_timeline(ctx, *, text: str = "the field note is useful for this example today") -> None:  # noqa: ANN001
    from rushes.artifacts import write_artifact
    from rushes.stages.cut import timeline

    words = _words(text, start=1.0)
    pieces = [{"src0": 0.0, "src1": 8.0, "sids": [0]}]
    timeline(pieces, FPS)
    write_artifact(ctx.w("words.json"), "words", words)
    write_artifact(
        ctx.w("sentences.json"),
        "sentences",
        [{"id": 0, "w0": 0, "w1": len(words) - 1, "t0": 1.0, "t1": words[-1]["t1"], "text": text}],
    )
    write_artifact(
        ctx.w("edl.json"),
        "edl",
        {
            "engine": "words",
            "fps": FPS,
            "out_fps": FPS,
            "source": "take.mp4",
            "pieces": pieces,
            "runtime": 8.0,
            "source_duration": 8.0,
            "cut_sentences": [],
            "kept_sentences": [0],
            "chapters": [],
            "reject": [],
            "warnings": [],
        },
    )


def test_source_without_local_material_skips_with_clear_notice_and_no_browser(ctx_factory, monkeypatch):
    from rushes.artifacts import read_artifact
    from rushes.pipeline import load_stages, run_stage
    from rushes.stages import cards as stage

    ctx = ctx_factory(**{"cards.enabled": True, "cards.sources": [{"phrase": "field note", "url": "https://example.com/note"}]})
    _write_card_timeline(ctx)
    monkeypatch.setattr(
        stage, "browser_info", lambda: pytest.fail("missing local material must never launch or inspect a browser")
    )
    assert run_stage(ctx, load_stages()["cards"])
    doc = read_artifact(ctx.w("cards.json"), "cards")
    assert doc["cards"] == []
    assert doc["reason"] == "no named source supplied usable local material"
    assert "network capture is unavailable in rc3" in doc["dropped"][0]["reason"]


def test_missing_playwright_skips_local_html_with_exact_notice(ctx_factory, tmp_path, monkeypatch):
    from rushes.artifacts import read_artifact
    from rushes.pipeline import load_stages, run_stage
    from rushes.stages import cards as stage

    html = tmp_path / "note.html"
    html.write_text("<html><body>field note</body></html>")
    ctx = ctx_factory(
        **{
            "cards.enabled": True,
            "cards.sources": [{"phrase": "field note", "url": "https://example.com/note", "html": str(html)}],
        }
    )
    _write_card_timeline(ctx)
    monkeypatch.setattr(stage, "browser_info", lambda: {"playwright": "missing", "chromium_exists": False})
    assert not run_stage(ctx, load_stages()["cards"])
    doc = read_artifact(ctx.w("cards.json"), "cards")
    assert doc["cards"] == []
    assert doc["notice"]["fix"] == "pip install 'rushes[cards]' && playwright install chromium"


def test_cards_edits_copy_sanitizes_url_but_keeps_local_material(ctx_factory, monkeypatch):
    from rushes.artifacts import read_artifact
    from rushes.stages.cards import cards_edits

    ctx = ctx_factory()
    monkeypatch.setattr(
        ctx,
        "edits",
        lambda: {
            "cards": [
                {
                    "phrase": "see https://example.com/note?token=secret#part",
                    "url": "https://example.com/note?token=secret#part",
                    "screenshot": "sources/note.png",
                }
            ]
        },
    )
    [path] = cards_edits(ctx)
    assert "secret" not in path.read_text()
    assert read_artifact(path, "edits_cards")["cards"] == [
        {"phrase": "see https://example.com/note", "url": "https://example.com/note", "screenshot": "sources/note.png"}
    ]


def test_review_pack_has_vetoable_card_decision():
    from rushes.feedback import apply
    from rushes.review_pack import pack

    edl = {
        "out_fps": FPS,
        "runtime": 8.0,
        "source_duration": 8.0,
        "pieces": [{"rush": "main", "src0": 0.0, "src1": 8.0, "out0": 0.0, "out1": 8.0, "f0": 0, "f1": 240}],
    }
    card = {
        "id": "card:0123456789",
        "key": ["https://example.com/note", 1000],
        "url": "https://example.com/note",
        "phrase": "the field note",
        "src": 1.0,
        "out0": 1.0,
        "out1": 5.0,
        "f0": 30,
        "f1": 150,
        "reason": "trigger phrase 'the field note' names https://example.com/note",
    }
    got = pack(edl, cards=[card])
    [entry] = got["cards"]
    assert entry["id"].startswith("card:")
    assert entry["phrase"] == "the field note" and entry["url"] == "https://example.com/note"
    mapped = apply(
        got,
        {"decisions": [{"id": entry["id"], "action": "reject", "rev": entry["rev"], "key": entry["key"]}]},
        {"cards": [{"phrase": "the field note", "url": "https://example.com/note", "screenshot": "note.png"}]},
    )
    assert mapped["edits"]["cards"] == [
        {"url": "https://example.com/note", "t": 1.0, "hide": True},
        {"phrase": "the field note", "url": "https://example.com/note", "screenshot": "note.png"},
    ]
