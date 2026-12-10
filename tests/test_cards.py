"""Source cards: external page captures tied to the spoken source phrase."""

from __future__ import annotations

import gzip
import json
import ntpath
import nturl2path
import os
import socket
import ssl
import subprocess
import sys
import threading
import time
from html.parser import HTMLParser
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from urllib.request import url2pathname

import pytest
from PIL import Image

from rushes.captions_place import place_cues
from rushes.timeline import frame_pieces

FPS = 30.0
FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "source_cards"


def _public_resolver(host, port, **_kwargs):  # noqa: ANN001
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


class _WireSocket:
    def __init__(self, chunks):  # noqa: ANN001
        self.chunks = [bytearray(chunk) for chunk in chunks]
        self.writes: list[bytes] = []
        self.connections: list[tuple] = []
        self.timeouts: list[float] = []
        self.recv_calls = 0
        self.closed = False

    def settimeout(self, timeout):  # noqa: ANN001
        self.timeouts.append(timeout)

    def connect(self, endpoint):  # noqa: ANN001
        self.connections.append(endpoint)

    def recv(self, max_bytes):
        self.recv_calls += 1
        if self.closed or not self.chunks:
            return b""
        chunk = self.chunks[0]
        data = bytes(chunk[:max_bytes])
        del chunk[:max_bytes]
        if not chunk:
            self.chunks.pop(0)
        return data

    def sendall(self, buffer):  # noqa: ANN001
        self.writes.append(bytes(buffer))

    def do_handshake(self):
        pass

    def shutdown(self, _how):  # noqa: ANN001
        pass

    def close(self):
        self.closed = True


class _WireBackend:
    def __init__(self, chunks, socket_class=_WireSocket):  # noqa: ANN001
        self.stream = socket_class(chunks)
        self.sni: list[str | None] = []
        self.check_hostname = None
        self.verify_mode = None

    def socket(self, family, kind):  # noqa: ANN001
        assert family in (socket.AF_INET, socket.AF_INET6)
        assert kind == socket.SOCK_STREAM
        return self.stream

    def ssl_context(self):
        return self

    def wrap_socket(self, stream, *, server_hostname, do_handshake_on_connect):  # noqa: ANN001
        assert stream is self.stream
        assert do_handshake_on_connect is False
        self.sni.append(server_hostname)
        return stream

    @property
    def fetch_args(self) -> dict:
        return {"socket_factory": self.socket, "ssl_context_factory": self.ssl_context}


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


def test_detects_explicit_source_and_a_spoken_url():
    from rushes.cards import detect, safe_card_data

    words = _words("read the field note and then https://example.com/second today")
    sources = [{"phrase": "the field note", "url": "https://example.com/note", "html": "/local/note.html"}]
    got = detect(words, sources)
    assert [(x["phrase"], x["url"], x["w0"], x["w1"]) for x in got] == [
        ("the field note", "https://example.com/note", 1, 3),
        ("https://example.com/second", "https://example.com/second", 6, 6),
    ]
    assert got[0]["_html"] == "/local/note.html"
    assert "_html" not in json.dumps(safe_card_data(got[0]))


def test_spoken_url_phrase_never_keeps_its_query_token():
    from rushes.cards import detect, plan

    words = _words("read https://example.com/note?token=secret for the complete field note today", start=1.0)
    [hit] = detect(words)
    assert hit["phrase"] == "https://example.com/note"
    assert "secret" not in json.dumps(hit)
    got = plan(
        words,
        [{"id": 0, "w0": 0, "w1": len(words) - 1}],
        frame_pieces([(0.0, 10.0)], FPS),
        10.0,
        FPS,
        None,
    )
    assert got.cards and got.considered
    assert "secret" not in json.dumps({"cards": got.cards, "events": got.considered})


def test_clean_url_strips_secrets_and_malformed_urls_do_not_crash_planning():
    from rushes.cards import clean_url, plan

    assert clean_url("https://EXAMPLE.com/note?token=secret#fragment") == "https://example.com/note"
    assert clean_url("https://[") == ""
    got = plan(
        _words("the field note remains useful for this example today"),
        [{"id": 0, "w0": 0, "w1": 8}],
        frame_pieces([(0.0, 8.0)], FPS),
        8.0,
        FPS,
        [{"phrase": "the field note", "url": "https://["}],
    )
    assert got.cards == [] and len(got.dropped) == 1
    assert got.dropped[0]["url"] == "invalid HTTP(S) URL"
    assert "invalid source URL" in got.dropped[0]["reason"]


def test_public_url_validation_checks_every_resolved_address():
    from rushes.cards import validate_public_url

    def mixed(host, port, **_kwargs):  # noqa: ANN001
        assert host == "example.com"
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", port)),
        ]

    with pytest.raises(ValueError, match="non-public"):
        validate_public_url("https://example.com/path?token=secret", resolver=mixed)


@pytest.mark.parametrize("url", ["http://example.com:8080/path", "https://example.com:8443/path"])
def test_browser_fetches_allow_only_http_ports_80_and_443(url):
    from rushes.cards import validate_public_url

    with pytest.raises(ValueError, match="disallowed port"):
        validate_public_url(url, resolver=_public_resolver)


@pytest.mark.parametrize(
    ("url", "address"),
    [
        ("http://localhost/a", "127.0.0.1"),
        ("http://router.local/a", "192.168.1.1"),
        ("http://example.com/a", "10.0.0.8"),
        ("http://metadata.google.internal/compute", "169.254.169.254"),
    ],
)
def test_public_url_validation_rejects_non_public_targets(url, address):
    from rushes.cards import validate_public_url

    resolver = lambda _host, port, **_kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]
    with pytest.raises(ValueError):
        validate_public_url(url, resolver=resolver)


@pytest.mark.parametrize(
    ("address", "allowed"),
    [
        ("224.0.0.1", False),
        ("ff02::1", False),
        ("fec0::1", False),
        ("64:ff9b:1::a00:1", False),
        ("64:ff9b:1::808:808", False),
        ("::ffff:10.0.0.1", False),
        ("2002:0a00:0001::1", False),
        ("2001:0000:0808:0808:0000:0000:f5ff:fffe", False),
        ("2606:4700:4700:0:0:5efe:a00:1", False),
        ("2606:4700:4700:0:200:5efe:808:808", False),
        ("0.0.0.0", False),
        ("100.64.0.1", False),
        ("198.18.0.1", False),
        ("8.8.8.8", True),
        ("1.1.1.1", True),
        ("2606:4700:4700::1111", True),
        ("2001:4860:4860::8888", True),
        ("::ffff:8.8.8.8", True),
        ("2002:0808:0808::1", True),
        ("2001:0000:0808:0808:0000:0000:f7f7:f7f7", True),
        ("64:ff9b::808:808", True),
    ],
)
def test_address_allowlist_rejects_everything_except_effectively_global_unicast(address, allowed):
    from rushes.cards import _public_address

    assert _public_address(address) is allowed


@pytest.mark.parametrize(
    "url",
    [
        "http://2130706433/private",
        "http://0177.0.0.1/private",
        "http://0x7f000001/private",
        "http://127.1/private",
        "http://[::1]/private",
        "http://[::127.0.0.1]/private",
        "http://[::ffff:127.0.0.1]/private",
        "http://[64:ff9b::127.0.0.1]/private",
    ],
)
def test_public_url_validation_rejects_every_private_ip_literal_form_without_dns(url):
    from rushes.cards import validate_public_url

    def no_dns(*_args, **_kwargs):
        raise AssertionError("an IP literal must not be delegated to DNS")

    with pytest.raises(ValueError, match="non-public"):
        validate_public_url(url, resolver=no_dns)


def test_card_timing_is_three_to_six_seconds_and_sentence_bounded():
    from rushes.cards import plan

    words = _words("please read the field note carefully today . another sentence follows here", start=1.0)
    sentences = [
        {"id": 0, "w0": 0, "w1": 7, "t0": words[0]["t0"], "t1": words[7]["t1"]},
        {"id": 1, "w0": 8, "w1": 11, "t0": words[8]["t0"], "t1": words[11]["t1"]},
    ]
    pieces = frame_pieces([(0.0, 12.0)], FPS)
    sources = [{"phrase": "the field note", "url": "https://example.com/note"}]
    [card] = plan(words, sentences, pieces, 12.0, FPS, sources, min_s=3.0, max_s=6.0).cards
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
            {"phrase": "the first source", "url": "https://example.com/one"},
            {"phrase": "the second source", "url": "https://example.com/two"},
        ],
    )
    assert len(got.cards) == 1 and len(got.dropped) == 1
    assert "overlaps" in got.dropped[0]["reason"] and got.cards[0]["id"] in got.dropped[0]["reason"]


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
        [{"phrase": "the field note", "url": "https://example.com/note"}],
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
def test_js_off_page_fixtures_render_offline_in_chromium(tmp_path, monkeypatch, fixture_name, phrase):  # noqa: ANN001
    from rushes.cards import BrowserUnavailableError, _FetchedResponse, browser_info, capture_page

    browser_info = browser_info()
    if browser_info["playwright"] == "missing":
        pytest.skip("Playwright is not installed")
    if not browser_info["chromium_exists"]:
        pytest.skip("Chromium is not installed")
    html = (FIXTURE_ROOT / fixture_name).read_bytes()
    monkeypatch.setattr(
        "rushes.cards._fetch_once",
        lambda _url, **_kwargs: _FetchedResponse(200, {"content-type": "text/html"}, html),
    )
    try:
        capture = capture_page(
            "https://example.com/page",
            phrase,
            day="2026-12-10",
            root=tmp_path / Path(fixture_name).stem,
            timeout_ms=5000,
            resolver=_public_resolver,
        )
    except BrowserUnavailableError as error:
        pytest.skip(f"Chromium cannot start in this environment: {type(error).__name__}")
    assert capture["boxes"]
    with Image.open(capture["image"]) as image:
        assert image.width >= 1000 and image.height >= 700


def test_capture_uses_a_fresh_4k_dark_context_and_daily_cache(tmp_path, monkeypatch):
    from rushes import cards
    from rushes.cards import capture_page

    calls = []

    def run_browser(request, timeout_ms, **_kwargs):  # noqa: ANN001
        calls.append((request, timeout_ms))
        Image.new("RGB", (3840, 2160), "white").save(request["image"])
        return {
            "boxes": [{"x": 20, "y": 40, "w": 160, "h": 32}],
            "metadata": {"title": "Field note", "publisher": "Example", "date": "2026-10-22"},
        }

    monkeypatch.setattr(cards, "_run_browser", run_browser)

    got = capture_page(
        "https://example.com/note#fragment",
        "https://example.com/note?token=secret",
        day="2026-10-22",
        root=tmp_path,
        timeout_ms=4321,
        resolver=_public_resolver,
    )
    assert got["width"] == 3840 and got["height"] == 2160
    assert got["boxes"] == [{"x": 20, "y": 40, "w": 160, "h": 32}]
    [(request, timeout_ms)] = calls
    assert request["url"] == "https://example.com/note"
    assert request["phrase"] == "https://example.com/note"
    assert request["operation"] == "capture" and timeout_ms == 4321
    assert "secret" not in next(tmp_path.glob("*/capture.json")).read_text()

    before = list(calls)
    cached = capture_page(
        "https://example.com/note",
        "https://example.com/note?token=secret",
        day="2026-10-22",
        root=tmp_path,
        resolver=_public_resolver,
    )
    assert cached["cached"] is True
    assert calls == before


def test_non_linux_network_fetch_fails_cleanly_but_cached_capture_still_works(tmp_path, monkeypatch):
    from rushes import cards
    from rushes.cards import NETWORK_CAPTURE_LINUX_ERROR, _CardByteBudget, _serve_browser_fetch, capture_page

    fetched = []
    monkeypatch.setattr(cards.sys, "platform", "darwin")
    response = _serve_browser_fetch(
        {"type": "fetch", "id": 0, "url": "https://example.com/page", "method": "GET", "headers": {}, "body": None},
        root=tmp_path,
        resolver=_public_resolver,
        fetcher=lambda *_args, **_kwargs: fetched.append(True),
        deadline=time.monotonic() + 1,
        budget=_CardByteBudget(cards.MAX_CARD_BYTES),
    )
    assert response == {
        "type": "fetch_response",
        "id": 0,
        "ok": False,
        "error_kind": "runtime",
        "error": NETWORK_CAPTURE_LINUX_ERROR,
    }
    assert fetched == []

    folder = cards.cache_path("https://example.com/page", "2026-12-10", tmp_path / "cache")
    folder.mkdir(parents=True)
    Image.new("RGB", (3840, 2160), "white").save(folder / "page.png")
    (folder / "capture.json").write_text(
        json.dumps(
            {
                "url": "https://example.com/page",
                "phrase": "field note",
                "date_key": "2026-12-10",
                "width": 3840,
                "height": 2160,
            }
        )
    )
    monkeypatch.setattr(cards, "_run_browser", lambda *_args, **_kwargs: pytest.fail("cached capture started browser"))
    cached = capture_page(
        "https://example.com/page",
        "field note",
        day="2026-12-10",
        root=tmp_path / "cache",
    )
    assert cached["cached"] is True
    with pytest.raises(RuntimeError, match=NETWORK_CAPTURE_LINUX_ERROR):
        capture_page("https://example.com/page", "field note", day="2026-12-11", root=tmp_path / "cache")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="network capture is Linux-only")
def test_wedged_dns_worker_is_killed_by_deadline_without_leaking_a_thread_or_process(tmp_path, monkeypatch):
    from rushes.cards import _resolve_public_target

    pid_file = tmp_path / "dns-pid"
    monkeypatch.setenv("_RUSHES_TEST_CARDS_WEDGE_DNS", str(pid_file))
    threads_before = set(threading.enumerate())
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="deadline"):
        _resolve_public_target("https://example.com/page", deadline=started + 0.1)
    assert time.monotonic() - started < 1.1
    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert set(threading.enumerate()) == threads_before


def test_capture_deadline_kills_a_wedged_browser_start_process_group(tmp_path, monkeypatch):
    from rushes.cards import capture_page

    group_file = tmp_path / "group"
    monkeypatch.setenv("_RUSHES_TEST_CARDS_WEDGE_START", str(group_file))
    started = time.monotonic()

    with pytest.raises(TimeoutError, match="deadline"):
        capture_page(
            "https://example.com/page",
            "field note",
            day="2026-12-10",
            root=tmp_path / "cache",
            timeout_ms=500,
            resolver=_public_resolver,
        )

    assert time.monotonic() - started < 1.5
    group = int(group_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.killpg(group, 0)
    assert "playwright.sync_api" not in sys.modules


def test_supervisor_reports_unavailable_user_namespaces_without_starting_browser(tmp_path, monkeypatch):
    from rushes import cards_supervisor
    from rushes.cards import NETWORK_CAPTURE_NAMESPACE_ERROR

    result_path = tmp_path / "result.json"
    monkeypatch.setattr(cards_supervisor, "_become_child_subreaper", lambda: None)
    monkeypatch.setattr(
        cards_supervisor,
        "_isolate_browser_network",
        lambda: (_ for _ in ()).throw(PermissionError("user namespaces disabled")),
    )
    monkeypatch.setattr(cards_supervisor.sys, "argv", ["cards_supervisor", str(tmp_path / "request.json"), str(result_path)])
    monkeypatch.setattr(cards_supervisor.subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("browser worker started"))

    assert cards_supervisor.main() == 0
    assert json.loads(result_path.read_text()) == {
        "ok": False,
        "error_kind": "runtime",
        "error": NETWORK_CAPTURE_NAMESPACE_ERROR,
        "playwright_error": False,
    }


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux subreaper containment")
def test_browser_worker_exit_kills_a_detached_child(tmp_path, monkeypatch):
    from rushes.cards import _run_browser

    child_file = tmp_path / "detached-child"
    monkeypatch.setenv("_RUSHES_TEST_CARDS_DETACHED_CHILD", str(child_file))

    _run_browser({"operation": "info"}, 2000)

    child = int(child_file.read_text())
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.02)
    else:
        pytest.fail(f"detached browser child {child} survived supervisor cleanup")


@pytest.mark.skipif(os.name != "posix", reason="POSIX process inspection; Windows cleanup is taskkill /T /F")
def test_capture_deadline_kills_chromium_after_it_has_started(tmp_path, monkeypatch):
    from rushes.cards import BrowserUnavailableError, browser_info, capture_page

    info = browser_info()
    if info["playwright"] == "missing" or not info["chromium_exists"]:
        pytest.skip("Playwright Chromium is not installed")
    wedge_file = tmp_path / "browser-processes.json"
    monkeypatch.setenv("_RUSHES_TEST_CARDS_WEDGE_PAGE", str(wedge_file))
    try:
        with pytest.raises(TimeoutError, match="deadline"):
            capture_page(
                "https://example.com/page",
                "field note",
                day="2026-12-10",
                root=tmp_path / "cache",
                timeout_ms=5000,
                resolver=_public_resolver,
            )
    except BrowserUnavailableError as error:
        pytest.skip(f"Chromium cannot start in this environment: {type(error).__name__}")

    processes = json.loads(wedge_file.read_text())["descendants"]

    def process_name(pid):  # noqa: ANN001
        result = subprocess.run(["ps", "-o", "comm=", "-p", str(pid)], check=False, capture_output=True, text=True, timeout=1)
        return Path(result.stdout.strip()).name.casefold()

    chromium = {
        process["pid"]
        for process in processes
        if any(name in process["name"].casefold() for name in ("chrome", "chromium", "headless_shell"))
    }
    assert chromium, processes
    deadline = time.monotonic() + 2
    alive = set(chromium)
    while alive and time.monotonic() < deadline:
        alive = {pid for pid in alive if process_name(pid)}
        if alive:
            time.sleep(0.02)
    assert not alive


def test_python_fetch_pins_the_connection_to_the_validated_ip_during_rebinding():
    from rushes.cards import _fetch_once

    resolutions = []

    def rebinding_resolver(host, port, **_kwargs):  # noqa: ANN001
        resolutions.append((host, port))
        address = "93.184.216.34" if len(resolutions) == 1 else "169.254.169.254"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]

    backend = _WireBackend([b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 15\r\n\r\npublic response"])

    got = _fetch_once(
        "https://example.com/a?token=secret",
        method="GET",
        headers={},
        body=None,
        timeout_s=4.0,
        resolver=rebinding_resolver,
        **backend.fetch_args,
    )
    assert got.body == b"public response"
    assert resolutions == [("example.com", 443)]
    assert backend.stream.connections == [("93.184.216.34", 443)]
    assert backend.stream.timeouts[0] == pytest.approx(4.0, rel=0.01)


def test_python_fetch_refuses_an_oversize_response_before_reading_its_body():
    from rushes.cards import MAX_RESPONSE_BYTES, _fetch_once

    backend = _WireBackend([f"HTTP/1.1 200 OK\r\nContent-Length: {MAX_RESPONSE_BYTES + 1}\r\n\r\n".encode()])
    with pytest.raises(RuntimeError, match="response exceeds"):
        _fetch_once(
            "https://example.com/large",
            method="GET",
            headers={},
            body=None,
            timeout_s=10.0,
            resolver=_public_resolver,
            **backend.fetch_args,
        )
    assert backend.stream.recv_calls == 1


def test_python_fetch_counts_a_response_header_flood_before_reading_the_body():
    from rushes.cards import MAX_RESPONSE_BYTES, _fetch_once

    backend = _WireBackend([b"HTTP/1.1 200 OK\r\nX-Flood: " + b"x" * MAX_RESPONSE_BYTES + b"\r\n\r\nbody"])
    with pytest.raises(RuntimeError, match="response exceeds"):
        _fetch_once(
            "https://example.com/header-flood",
            method="GET",
            headers={},
            body=None,
            timeout_s=10.0,
            resolver=_public_resolver,
            **backend.fetch_args,
        )


def test_python_fetch_counts_a_100_continue_header_flood_before_http_parsing():
    from rushes.cards import MAX_RESPONSE_BYTES, _fetch_once

    flood_line = b"X-Flood: " + b"x" * 65_000 + b"\r\n"
    interim = b"HTTP/1.1 100 Continue\r\n" + flood_line + b"\r\n"
    wire = interim * 81 + b"HTTP/1.1 200 OK\r\n\r\n"

    charged = []

    with pytest.raises(RuntimeError, match="response exceeds"):
        _fetch_once(
            "https://example.com/header-flood",
            method="GET",
            headers={},
            body=None,
            timeout_s=10.0,
            resolver=_public_resolver,
            **_WireBackend([wire]).fetch_args,
            charge_bytes=charged.append,
        )
    assert sum(charged) == MAX_RESPONSE_BYTES + 1


def test_h11_transport_counts_chunk_framing_and_trailers_below_the_parser():
    from rushes.cards import _fetch_once

    body_wire = b"1;extension=value\r\nx\r\n0\r\nX-Trailer: value\r\n\r\n"
    wire = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + body_wire
    charged = []
    backend = _WireBackend([wire])
    response = _fetch_once(
        "https://example.com/chunked",
        method="GET",
        headers={},
        body=None,
        timeout_s=10.0,
        resolver=_public_resolver,
        **backend.fetch_args,
        charge_bytes=charged.append,
    )
    assert response.body == b"x"
    assert sum(charged) == len(wire)


@pytest.mark.parametrize("content_encoding", ["gzip", "gzip, deflate"])
def test_python_fetch_requests_identity_and_refuses_encoded_responses_without_reading_the_body(content_encoding):
    from rushes.cards import _fetch_once

    compressed = gzip.compress(b"body must never be decoded")
    head = (f"HTTP/1.1 200 OK\r\nContent-Encoding: {content_encoding}\r\nContent-Length: {len(compressed)}\r\n\r\n").encode()
    backend = _WireBackend([head, compressed])

    with pytest.raises(RuntimeError, match="response encoding blocked"):
        _fetch_once(
            "https://example.com/encoded",
            method="GET",
            headers={"Accept-Encoding": "gzip", "Cookie": "session=secret"},
            body=None,
            timeout_s=10.0,
            resolver=_public_resolver,
            **backend.fetch_args,
        )
    request = b"".join(backend.stream.writes)
    assert b"Accept-Encoding: identity\r\n" in request
    assert b"cookie" not in request.lower()
    assert backend.stream.recv_calls == 1


def test_python_fetch_accepts_an_explicit_identity_response():
    from rushes.cards import _fetch_once

    plain = b"<html><body>identity response</body></html>"
    wire = f"HTTP/1.1 200 OK\r\nContent-Encoding: identity\r\nContent-Length: {len(plain)}\r\n\r\n".encode() + plain
    backend = _WireBackend([wire])

    response = _fetch_once(
        "https://example.com/identity",
        method="GET",
        headers={},
        body=None,
        timeout_s=10.0,
        resolver=_public_resolver,
        **backend.fetch_args,
    )
    assert response.body == plain
    assert "content-encoding" not in response.headers
    assert "content-length" not in response.headers


def test_python_fetch_stops_an_unbounded_stream_at_one_byte_over_the_response_cap():
    from rushes.cards import MAX_RESPONSE_BYTES, _fetch_once

    class EndlessBody(_WireSocket):
        body_bytes = 0

        def recv(self, max_bytes):
            if self.chunks:
                return super().recv(max_bytes)
            self.recv_calls += 1
            self.body_bytes += max_bytes
            return b"x" * max_bytes

    backend = _WireBackend([b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n"], socket_class=EndlessBody)
    with pytest.raises(RuntimeError, match="response exceeds"):
        _fetch_once(
            "https://example.com/unbounded",
            method="GET",
            headers={},
            body=None,
            timeout_s=10.0,
            resolver=_public_resolver,
            **backend.fetch_args,
        )
    assert backend.stream.body_bytes <= MAX_RESPONSE_BYTES


def test_python_fetch_cuts_off_a_slow_drip_at_the_absolute_request_deadline():
    from rushes.cards import _fetch_once

    class Clock:
        now = 0.0

        def __call__(self):
            return self.now

    clock = Clock()

    class SlowBody(_WireSocket):
        reads = 0

        def recv(self, max_bytes):
            if self.chunks:
                return super().recv(max_bytes)
            self.recv_calls += 1
            self.reads += 1
            clock.now += 1.1
            return b"x"

    backend = _WireBackend([b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n"], socket_class=SlowBody)
    with pytest.raises(RuntimeError, match="wall-clock deadline exceeded"):
        _fetch_once(
            "https://example.com/slow",
            method="GET",
            headers={},
            body=None,
            timeout_s=10.0,
            resolver=_public_resolver,
            **backend.fetch_args,
            clock=clock,
        )
    assert backend.stream.reads == 10
    assert len(backend.stream.timeouts) >= backend.stream.recv_calls


def test_python_fetch_watchdog_interrupts_a_close_delimited_slow_body():
    from rushes.cards import _fetch_once

    released = threading.Event()

    class SlowCloseDelimitedStream(_WireSocket):
        def recv(self, max_bytes):
            if self.chunks:
                return super().recv(max_bytes)
            released.wait(1.0)
            return b""

        def close(self):
            super().close()
            released.set()

    backend = _WireBackend([b"HTTP/1.0 200 OK\r\nConnection: close\r\n\r\nx"], socket_class=SlowCloseDelimitedStream)

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="wall-clock deadline exceeded"):
        _fetch_once(
            "https://example.com/slow-close",
            method="GET",
            headers={},
            body=None,
            timeout_s=0.05,
            resolver=_public_resolver,
            **backend.fetch_args,
        )
    assert released.is_set()
    assert time.monotonic() - started < 0.5


def test_pinned_h11_transport_sends_the_hostname_as_http_host_and_tls_sni():
    from rushes.cards import _fetch_once

    backend = _WireBackend([b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"])
    _fetch_once(
        "https://example.com/path",
        method="GET",
        headers={},
        body=None,
        timeout_s=3.0,
        resolver=_public_resolver,
        **backend.fetch_args,
    )
    assert b"Host: example.com\r\n" in b"".join(backend.stream.writes)
    assert backend.stream.connections == [("93.184.216.34", 443)]
    assert backend.sni == ["example.com"]
    assert backend.check_hostname is True
    assert backend.verify_mode is ssl.CERT_REQUIRED


def test_two_hop_public_redirect_chain_to_private_ip_is_never_fulfilled_to_chromium():
    from rushes.cards import _FetchedResponse, _guarded_goto

    actions, fetched = [], []

    class Page:
        def route(self, pattern, handler):
            assert pattern == "**/*"
            self.handler = handler

        def route_web_socket(self, pattern, handler):
            assert pattern == "**/*"
            self.websocket_handler = handler

        def goto(self, url, **_kwargs):
            request = SimpleNamespace(
                url=url,
                method="GET",
                headers={},
                post_data_buffer=None,
                redirected_from=None,
                is_navigation_request=lambda: True,
            )
            route = SimpleNamespace(
                fulfill=lambda **kwargs: actions.append(("fulfilled", kwargs)),
                abort=lambda *_args: actions.append(("aborted",)),
            )
            self.handler(route, request)
            if actions and actions[-1][0] == "aborted":
                raise RuntimeError("navigation aborted at http://169.254.169.254/?token=secret")

    def fetcher(url, **_kwargs):  # noqa: ANN001
        fetched.append(url)
        if url.endswith("/start"):
            return _FetchedResponse(302, {"location": "https://example.org/middle"}, b"")
        return _FetchedResponse(302, {"location": "http://169.254.169.254/?token=secret"}, b"")

    with pytest.raises(ValueError, match="non-public") as error:
        _guarded_goto(Page(), "https://example.com/start", 1000, _public_resolver, fetcher=fetcher)
    assert actions == [("aborted",)]
    assert fetched == ["https://example.com/start", "https://example.org/middle"]
    assert "token" not in str(error.value)


def test_public_redirects_are_consumed_by_python_and_only_the_terminal_response_is_fulfilled():
    from rushes.cards import _FetchedResponse, _guarded_goto

    actions, fetched = [], []

    class Page:
        def route(self, _pattern, handler):
            self.handler = handler

        def route_web_socket(self, _pattern, _handler):
            pass

        def goto(self, url, **_kwargs):
            request = SimpleNamespace(url=url, method="GET", headers={}, post_data_buffer=None)
            route = SimpleNamespace(
                fulfill=lambda **response: actions.append(("fulfilled", response["status"], response["body"])),
                abort=lambda *_args: actions.append(("aborted",)),
            )
            self.handler(route, request)

    def fetcher(url, **_kwargs):  # noqa: ANN001
        fetched.append(url)
        if url.endswith("/start"):
            return _FetchedResponse(302, {"location": "https://example.org/middle"}, b"first redirect")
        if url.endswith("/middle"):
            return _FetchedResponse(307, {"location": "/final"}, b"second redirect")
        return _FetchedResponse(200, {"content-type": "text/html"}, b"<main>terminal page</main>")

    _guarded_goto(Page(), "https://example.com/start", 1000, _public_resolver, fetcher=fetcher)
    assert fetched == ["https://example.com/start", "https://example.org/middle", "https://example.org/final"]
    assert actions == [("fulfilled", 200, b"<main>terminal page</main>")]


def test_redirect_hop_is_freshly_resolved_and_dns_rebinding_is_refused():
    from rushes.cards import _FetchedResponse, _guarded_goto

    resolutions, actions, fetched = [], [], []

    def rebinding_resolver(host, port, **_kwargs):  # noqa: ANN001
        resolutions.append((host, port))
        address = "93.184.216.34" if len(resolutions) == 1 else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]

    class Page:
        def route(self, _pattern, handler):
            self.handler = handler

        def route_web_socket(self, _pattern, _handler):
            pass

        def goto(self, url, **_kwargs):
            request = SimpleNamespace(url=url, method="GET", headers={}, post_data_buffer=None)
            route = SimpleNamespace(
                fulfill=lambda **_kwargs: actions.append("fulfilled"),
                abort=lambda *_args: actions.append("aborted"),
            )
            self.handler(route, request)
            if actions[-1] == "aborted":
                raise RuntimeError("navigation aborted")

    def fetcher(url, **_kwargs):  # noqa: ANN001
        fetched.append(url)
        return _FetchedResponse(302, {"location": "/second"}, b"")

    with pytest.raises(ValueError, match="non-public"):
        _guarded_goto(Page(), "https://example.com/start", 1000, rebinding_resolver, fetcher=fetcher)
    assert resolutions == [("example.com", 443), ("example.com", 443)]
    assert fetched == ["https://example.com/start"]
    assert actions == ["aborted"]


def test_card_total_response_budget_aborts_before_a_fourth_large_fulfillment():
    from rushes.cards import _FetchedResponse, _guarded_goto

    actions = []
    body = b"x" * (4 * 1024 * 1024)

    class Page:
        def route(self, _pattern, handler):
            self.handler = handler

        def route_web_socket(self, _pattern, _handler):
            pass

        def goto(self, _url, **_kwargs):
            for number in range(4):
                request = SimpleNamespace(
                    url=f"https://example.com/resource-{number}", method="GET", headers={}, post_data_buffer=None
                )
                route = SimpleNamespace(
                    fulfill=lambda **_response: actions.append("fulfilled"),
                    abort=lambda *_args: actions.append("aborted"),
                )
                self.handler(route, request)
                if actions[-1] == "aborted":
                    raise RuntimeError("navigation aborted")

    def fetcher(_url, **_kwargs):  # noqa: ANN001
        return _FetchedResponse(200, {"content-type": "application/octet-stream"}, body)

    with pytest.raises(ValueError, match="total limit"):
        _guarded_goto(Page(), "https://example.com/start", 1000, _public_resolver, fetcher=fetcher)
    assert actions == ["fulfilled", "fulfilled", "fulfilled", "aborted"]


def test_failed_fetch_still_debits_the_card_response_budget():
    from rushes.cards import MAX_RESPONSE_BYTES, _FetchedResponse, _guarded_goto

    actions, calls = [], []

    class Page:
        def route(self, _pattern, handler):
            self.handler = handler

        def route_web_socket(self, _pattern, _handler):
            pass

        def goto(self, _url, **_kwargs):
            for number in range(4):
                request = SimpleNamespace(
                    url=f"https://example.com/resource-{number}", method="GET", headers={}, post_data_buffer=None
                )
                route = SimpleNamespace(
                    fulfill=lambda **_response: actions.append("fulfilled"),
                    abort=lambda *_args: actions.append("aborted"),
                )
                self.handler(route, request)

    def fetcher(_url, **kwargs):  # noqa: ANN001
        calls.append(True)
        kwargs["charge_bytes"](MAX_RESPONSE_BYTES)
        if len(calls) == 1:
            raise RuntimeError("failed after reading a response")
        return _FetchedResponse(200, {}, b"", accounted_bytes=MAX_RESPONSE_BYTES)

    with pytest.raises(RuntimeError, match="source card operation failed"):
        _guarded_goto(Page(), "https://example.com/start", 1000, _public_resolver, fetcher=fetcher)
    assert len(calls) == 3
    assert actions == ["aborted", "fulfilled", "fulfilled", "aborted"]


def test_non_http_browser_request_is_aborted_without_fetching():
    from rushes.cards import _guarded_goto

    actions, fetched = [], []

    class Page:
        def route(self, _pattern, handler):
            self.handler = handler

        def route_web_socket(self, _pattern, _handler):
            pass

        def goto(self, _url, **_kwargs):
            request = SimpleNamespace(url="file:///etc/passwd", redirected_from=None, is_navigation_request=lambda: False)
            route = SimpleNamespace(
                fulfill=lambda **_kwargs: actions.append("fulfilled"), abort=lambda *_args: actions.append("aborted")
            )
            self.handler(route, request)
            raise RuntimeError("navigation aborted")

    def fetcher(*_args, **_kwargs):
        fetched.append(True)

    with pytest.raises(ValueError, match="invalid request URL"):
        _guarded_goto(Page(), "https://example.com/start", 1000, _public_resolver, fetcher=fetcher)
    assert actions == ["aborted"] and fetched == []


@pytest.mark.parametrize(
    "private_url",
    ["http://2130706433/admin", "http://0177.0.0.1/admin", "http://[::ffff:127.0.0.1]/admin"],
)
def test_route_handler_blocks_private_ip_literals_before_the_python_fetcher(private_url):
    from rushes.cards import _guarded_goto

    actions, fetched = [], []

    class Page:
        def route(self, _pattern, handler):
            self.handler = handler

        def route_web_socket(self, _pattern, _handler):
            pass

        def goto(self, _url, **_kwargs):
            request = SimpleNamespace(url=private_url, method="GET", headers={}, post_data_buffer=None)
            route = SimpleNamespace(
                fulfill=lambda **_kwargs: actions.append("fulfilled"),
                abort=lambda *_args: actions.append("aborted"),
            )
            self.handler(route, request)
            raise RuntimeError("navigation aborted with a secret query that must not be retained")

    with pytest.raises(ValueError, match="non-public"):
        _guarded_goto(
            Page(),
            "https://example.com/start",
            1000,
            _public_resolver,
            fetcher=lambda *_args, **_kwargs: fetched.append(True),
        )
    assert actions == ["aborted"] and fetched == []


def test_browser_proxy_drops_request_credentials_and_response_auth_or_speculation_headers():
    from rushes.cards import _FetchedResponse, _guarded_goto

    forwarded, fulfilled = [], []

    class Page:
        def route(self, _pattern, handler):
            self.handler = handler

        def route_web_socket(self, _pattern, _handler):
            pass

        def goto(self, url, **_kwargs):
            request = SimpleNamespace(
                url=url,
                method="GET",
                headers={
                    "Accept": "text/html",
                    "Authorization": "Bearer secret",
                    "Cookie": "session=secret",
                    "Proxy-Authorization": "Basic secret",
                    "Referer": "https://example.com/?token=secret",
                    "X-Auth": "secret",
                    "X-Api-Key": "secret",
                    "X-Session-Token": "secret",
                    "X-Token": "secret",
                },
                post_data_buffer=None,
            )
            route = SimpleNamespace(
                fulfill=lambda **response: fulfilled.append(response),
                abort=lambda *_args: None,
            )
            self.handler(route, request)

    def fetcher(_url, **kwargs):  # noqa: ANN001
        forwarded.append(kwargs["headers"])
        return _FetchedResponse(
            200,
            {
                "content-type": "text/html",
                "link": "<http://127.0.0.1:8080>; rel=preconnect",
                "set-cookie": "session=secret",
                "set-cookie2": "session2=secret",
                "www-authenticate": "Basic realm=secret",
                "authentication-info": "nextnonce=secret",
                "alt-svc": 'h3="127.0.0.1:443"',
                "speculation-rules": '"http://127.0.0.1/rules.json"',
                "x-dns-prefetch-control": "on",
                "x-auth": "secret",
            },
            b"<html></html>",
        )

    _guarded_goto(Page(), "https://example.com/start", 1000, _public_resolver, fetcher=fetcher)
    assert forwarded == [{"Accept": "text/html"}]
    assert fulfilled[0]["headers"] == {"content-type": "text/html"}


def test_html_resource_hints_are_removed_before_browser_fulfillment():
    from rushes.cards import _strip_resource_hints

    body = b"""<!doctype html><head>
      <link href="/style.css" rel="stylesheet">
      <LINK REL='PRECONNECT stylesheet' href='http://127.0.0.1'>
      <link href=/dns rel=dns-prefetch>
      <link rel="pre&#x63;onnect" href=/encoded>
      <link rel=prefetch href=/prefetch>
      <link rel=prerender href=/prerender>
      <link rel=modulepreload href=/module.js>
    </head><main>kept</main>"""
    cleaned = _strip_resource_hints(body, {"Content-Type": "text/html; charset=utf-8"})

    assert b"stylesheet" in cleaned and b"<main>kept</main>" in cleaned
    assert b"127.0.0.1" not in cleaned
    assert b"dns-prefetch" not in cleaned
    assert b"encoded" not in cleaned
    assert b"prefetch" not in cleaned
    assert b"prerender" not in cleaned
    assert b"modulepreload" not in cleaned
    assert _strip_resource_hints(body, {"content-type": "application/octet-stream"}) == body


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="network capture is Linux-only")
def test_browser_network_namespace_cannot_reach_test_process_loopback(tmp_path, monkeypatch):
    from rushes import cards
    from rushes.cards import BrowserUnavailableError, _FetchedResponse, browser_info, capture_page

    info = browser_info()
    if info["playwright"] == "missing" or not info["chromium_exists"]:
        pytest.skip("Playwright Chromium is not installed")

    accepted = threading.Event()
    stopped = threading.Event()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(0.05)
        port = listener.getsockname()[1]

        def accept_connections() -> None:
            while not stopped.is_set():
                try:
                    connection, _address = listener.accept()
                except TimeoutError:
                    continue
                with connection:
                    accepted.set()
                return

        acceptor = threading.Thread(target=accept_connections)
        acceptor.start()
        endpoint = f"127.0.0.1:{port}"
        html = f"""<!doctype html><html><head>
          <link rel="preconnect" href="http://{endpoint}">
          <link rel="dns-prefetch" href="//{endpoint}">
        </head><body>
          <main>network namespace field note</main>
          <img src="http://{endpoint}/pixel.png">
          <script>
            fetch("http://{endpoint}/fetch");
            new WebSocket("ws://{endpoint}/socket");
          </script>
        </body></html>""".encode()
        monkeypatch.setattr(
            cards,
            "_fetch_once",
            lambda _url, **_kwargs: _FetchedResponse(200, {"content-type": "text/html"}, html),
        )
        try:
            try:
                capture_page(
                    "https://example.com/page",
                    "network namespace field note",
                    day="2026-12-10",
                    root=tmp_path / "cache",
                    timeout_ms=5000,
                    resolver=_public_resolver,
                )
            except BrowserUnavailableError as error:
                pytest.skip(f"Chromium is unavailable: {type(error).__name__}")
            except ValueError as error:
                assert cards.safe_error(error) == "network port blocked"
        finally:
            stopped.set()
            acceptor.join(timeout=1)

    assert not acceptor.is_alive()
    assert not accepted.is_set()


def test_persisted_card_errors_use_only_the_fixed_vocabulary():
    from rushes.cards import NETWORK_CAPTURE_LINUX_ERROR, NETWORK_CAPTURE_NAMESPACE_ERROR, safe_error

    raw = RuntimeError("https://user:password@example.com/path?token=secret Authorization: Bearer secret")
    assert safe_error(raw) == "source card operation failed"
    assert safe_error(RuntimeError("response encoding blocked")) == "response encoding blocked"
    assert safe_error(RuntimeError(NETWORK_CAPTURE_LINUX_ERROR)) == NETWORK_CAPTURE_LINUX_ERROR
    assert safe_error(RuntimeError(NETWORK_CAPTURE_NAMESPACE_ERROR)) == NETWORK_CAPTURE_NAMESPACE_ERROR


def test_context_route_blocks_a_private_popup_request():
    from rushes.cards import _FetchedResponse, _guarded_goto, _resolve_public_target

    actions, fetched = [], []

    class Context:
        def route(self, _pattern, handler):
            self.handler = handler

        def route_web_socket(self, _pattern, handler):
            self.websocket_handler = handler

    class Page:
        context = Context()

        def route(self, _pattern, handler):
            self.handler = handler

        def route_web_socket(self, _pattern, handler):
            self.websocket_handler = handler

        def goto(self, url, **_kwargs):
            main = SimpleNamespace(
                url=url,
                method="GET",
                headers={},
                post_data_buffer=None,
                redirected_from=None,
                is_navigation_request=lambda: True,
            )
            self.handler(
                SimpleNamespace(fulfill=lambda **_kwargs: actions.append("main_fulfilled"), abort=lambda *_args: None), main
            )
            popup = SimpleNamespace(
                url="http://127.0.0.1/admin",
                redirected_from=None,
                is_navigation_request=lambda: True,
            )
            self.context.handler(
                SimpleNamespace(
                    fulfill=lambda **_kwargs: actions.append("popup_fulfilled"),
                    abort=lambda *_args: actions.append("popup_aborted"),
                ),
                popup,
            )

    def fetcher(url, **kwargs):  # noqa: ANN001
        _resolve_public_target(url, resolver=kwargs["resolver"])
        fetched.append(url)
        return _FetchedResponse(200, {"content-type": "text/html"}, b"<html></html>")

    with pytest.raises(ValueError, match="non-public"):
        _guarded_goto(Page(), "https://example.com/start", 1000, _public_resolver, fetcher=fetcher)
    assert fetched == ["https://example.com/start"]
    assert actions == ["main_fulfilled", "popup_aborted"]


def test_websocket_attempt_is_closed_and_never_reaches_the_http_fetcher():
    from rushes.cards import _FetchedResponse, _guarded_goto

    actions, fetched, direct_browser_network = [], [], []

    class Page:
        def route(self, _pattern, handler):
            self.handler = handler

        def route_web_socket(self, _pattern, handler):
            self.websocket_handler = handler

        def goto(self, url, **_kwargs):
            websocket = SimpleNamespace(close=lambda **kwargs: actions.append(("websocket_closed", kwargs)))
            self.websocket_handler(websocket)
            request = SimpleNamespace(
                url=url,
                method="GET",
                headers={},
                post_data_buffer=None,
                redirected_from=None,
                is_navigation_request=lambda: True,
            )
            route = SimpleNamespace(
                fulfill=lambda **_kwargs: actions.append(("http_fulfilled",)),
                abort=lambda *_args: actions.append(("http_aborted",)),
                continue_=lambda: direct_browser_network.append(url),
            )
            self.handler(route, request)

    def fetcher(url, **_kwargs):  # noqa: ANN001
        fetched.append(url)
        return _FetchedResponse(200, {"content-type": "text/html"}, b"<html></html>")

    _guarded_goto(Page(), "https://example.com/start", 1000, _public_resolver, fetcher=fetcher)
    assert fetched == ["https://example.com/start"]
    assert actions == [("websocket_closed", {}), ("http_fulfilled",)]
    assert direct_browser_network == []


def test_huge_page_dom_evaluation_script_is_bounded():
    from rushes.cards import _BOXES_JS

    assert "words.length < 12000" in _BOXES_JS
    assert "want.length > 24" in _BOXES_JS
    assert "nodes++ < 20000" in _BOXES_JS


def test_browser_stamp_and_card_cache_key_follow_chromium_templates_and_fonts(ctx_factory, tmp_path, monkeypatch):
    from rushes.cards import browser_executable_info
    from rushes.pipeline import cache_key, load_stages
    from rushes.stages import cards as stage

    executable = tmp_path / "chromium"
    missing = {"playwright": "1.2.3"} | browser_executable_info(executable)
    executable.write_bytes(b"browser")
    present = {"playwright": "1.2.3"} | browser_executable_info(executable)
    assert missing != present and not missing["chromium_exists"] and present["chromium_exists"]

    template = tmp_path / "template"
    runtime = tmp_path / "runtime"
    fonts = tmp_path / "fonts"
    brand = tmp_path / "brand"
    for folder in (template, runtime, fonts, brand):
        folder.mkdir()
    (template / "index.html").write_text("v1")
    (template / "params.json").write_text("{}")
    (runtime / "rushes-motion.js").write_text("v1")
    (fonts / "Inter.ttf").write_bytes(b"v1")
    (brand / "Brand.ttf").write_bytes(b"v1")
    monkeypatch.setattr(stage, "resolve", lambda _name: template)
    monkeypatch.setattr(stage, "RUNTIME_DIR", runtime)
    monkeypatch.setattr(stage, "FONTS_DIR", fonts)
    monkeypatch.setattr(stage, "browser_info", lambda: present)
    ctx = ctx_factory(**{"cards.enabled": True, "brand_values.font_dir": str(brand)})
    st = load_stages()["cards"]
    key = cache_key(ctx, st)
    (template / "index.html").write_text("v2")
    template_key = cache_key(ctx, st)
    assert template_key != key
    (brand / "Brand.ttf").write_bytes(b"v2")
    assert cache_key(ctx, st) != template_key


def test_cards_edits_copy_never_persists_a_url_query_token(ctx_factory, monkeypatch):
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
        {
            "phrase": "see https://example.com/note",
            "url": "https://example.com/note",
            "screenshot": "sources/note.png",
        }
    ]


@pytest.mark.parametrize("local_html", [False, True])
def test_missing_playwright_skips_with_exact_notice(ctx_factory, tmp_path, monkeypatch, local_html):
    from rushes.artifacts import read_artifact, write_artifact
    from rushes.pipeline import load_stages, run_stage
    from rushes.stages import cards as stage
    from rushes.stages.cut import timeline

    source = {"phrase": "field note", "url": "https://example.com/note"}
    if local_html:
        html = tmp_path / "note.html"
        html.write_text("<html><body>field note</body></html>")
        source["html"] = str(html)
    ctx = ctx_factory(**{"cards.enabled": True, "cards.sources": [source]})
    words = _words("the field note is useful for this example today", start=1.0)
    pieces = [{"src0": 0.0, "src1": 8.0, "sids": [0]}]
    timeline(pieces, FPS)
    write_artifact(ctx.w("words.json"), "words", words)
    write_artifact(
        ctx.w("sentences.json"),
        "sentences",
        [
            {
                "id": 0,
                "w0": 0,
                "w1": 8,
                "t0": 1.0,
                "t1": words[8]["t1"],
                "text": "the field note is useful for this example today",
            }
        ],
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
    monkeypatch.setattr(stage, "browser_info", lambda: {"playwright": "missing", "chromium_exists": False})
    assert not run_stage(ctx, load_stages()["cards"])
    doc = read_artifact(ctx.w("cards.json"), "cards")
    assert doc["cards"] == []
    assert doc["notice"]["fix"] == "pip install 'rushes[cards]' && playwright install chromium"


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
    assert entry["reason"] == card["reason"]
    mapped = apply(
        got,
        {"decisions": [{"id": entry["id"], "action": "reject", "rev": entry["rev"], "key": entry["key"]}]},
        {"cards": [{"phrase": "the field note", "url": "https://example.com/note", "screenshot": "note.png"}]},
    )
    assert mapped["edits"]["cards"] == [
        {"url": "https://example.com/note", "t": 1.0, "hide": True},
        {"phrase": "the field note", "url": "https://example.com/note", "screenshot": "note.png"},
    ]


def test_review_pack_defensively_sanitizes_a_legacy_card_phrase_and_reason():
    from rushes.review_pack import markdown, pack

    secret_url = "https://example.com/note?token=secret"
    edl = {
        "out_fps": FPS,
        "runtime": 8.0,
        "source_duration": 8.0,
        "pieces": [{"rush": "main", "src0": 0.0, "src1": 8.0, "out0": 0.0, "out1": 8.0, "f0": 0, "f1": 240}],
    }
    card = {
        "id": "card:0123456789",
        "key": [secret_url, 1000],
        "url": secret_url,
        "phrase": f"read {secret_url}",
        "src": 1.0,
        "out0": 1.0,
        "out1": 5.0,
        "f0": 30,
        "f1": 150,
        "reason": f"trigger phrase 'read {secret_url}' names {secret_url}",
    }
    got = pack(edl, cards=[card])
    assert "secret" not in json.dumps(got)
    assert "secret" not in markdown(got)


def test_safe_error_is_idempotent_on_its_vocabulary():
    """A message already in the vocabulary (relayed from the browser worker) maps to itself, not the catch-all."""
    from rushes import cards

    for message in cards._SAFE_ERRORS.values():
        assert cards.safe_error(ValueError(message)) == message
        assert cards.safe_error(ValueError(cards.safe_error(ValueError(message)))) == message


@pytest.mark.parametrize(
    ("fixture_name", "phrase"),
    [
        ("github_readme.html", "bounded source capture"),
        ("docs_page.html", "deterministic profile layers"),
        ("news_article.html", "local transit project"),
    ],
)
def test_local_js_off_page_fixtures_render_offline_in_chromium(tmp_path, fixture_name, phrase):  # noqa: ANN001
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

    from rushes.cards import BrowserUnavailableError, _descendant_processes, browser_info, capture_html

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
        for pid in _descendant_processes({worker_pid})
        if "chrome" in (label := _process_label(pid)).casefold() or "headless_shell" in label.casefold()
    }
    assert launched, {pid: _process_label(pid) for pid in _descendant_processes({worker_pid})}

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


def test_default_resolver_is_looked_up_at_call_time(monkeypatch):
    """The default resolver is the system one at call time, never a function captured when the module was imported."""
    import inspect

    from rushes import cards

    for fn in (cards._resolve_public_target, cards.validate_public_url, cards._run_browser):
        assert inspect.signature(fn).parameters["resolver"].default is None
