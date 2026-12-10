"""Source cards: external page captures tied to the spoken source phrase."""

from __future__ import annotations

import socket
import sys
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

from rushes.captions_place import place_cues
from rushes.timeline import frame_pieces

FPS = 30.0


def _public_resolver(host, port, **_kwargs):  # noqa: ANN001
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


def _words(text: str, start: float = 0.0, step: float = 0.5) -> list[dict]:
    return [{"w": word, "t0": start + i * step, "t1": start + i * step + 0.35, "i": i} for i, word in enumerate(text.split())]


def test_detects_explicit_source_and_a_spoken_url():
    from rushes.cards import detect

    words = _words("read the field note and then https://example.com/second today")
    sources = [{"phrase": "the field note", "url": "https://example.com/note"}]
    got = detect(words, sources)
    assert [(x["phrase"], x["url"], x["w0"], x["w1"]) for x in got] == [
        ("the field note", "https://example.com/note", 1, 3),
        ("https://example.com/second", "https://example.com/second", 6, 6),
    ]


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


def test_capture_uses_a_fresh_4k_dark_context_and_daily_cache(tmp_path, monkeypatch):
    from rushes.cards import capture_page

    calls = []
    fixture = tmp_path / "page.html"
    fixture.write_text(
        '<html><head><meta property="og:site_name" content="Example"></head>'
        "<body><p>The field note is local test content.</p></body></html>"
    )

    class Page:
        def route(self, _pattern, handler):
            self.handler = handler

        def set_default_timeout(self, timeout):
            calls.append(("timeout", timeout))

        def goto(self, url, **kwargs):
            calls.append(("goto", url, kwargs))
            request = SimpleNamespace(url=url, redirected_from=None, resource_type="document", is_navigation_request=lambda: True)
            route = SimpleNamespace(continue_=lambda: None, abort=lambda *_args: None)
            self.handler(route, request)
            self.html = fixture.read_text()  # mocked navigation is fulfilled from a local static file

        def screenshot(self, *, path, **kwargs):
            calls.append(("screenshot", kwargs))
            Image.new("RGB", (3840, 2160), "white").save(path)

        def evaluate(self, script, arg=None):
            if arg:
                assert arg["phrase"].casefold() in self.html.casefold()
                return [{"x": 20, "y": 40, "w": 160, "h": 32}]
            return {"title": "Field note", "publisher": "Example", "date": "2026-10-22"}

    class Context:
        def clear_cookies(self):
            calls.append(("clear_cookies",))

        def new_page(self):
            return Page()

        def close(self):
            calls.append(("context_close",))

    class Browser:
        def new_context(self, **kwargs):
            calls.append(("context", kwargs))
            return Context()

        def close(self):
            calls.append(("browser_close",))

    class Playwright:
        chromium = SimpleNamespace(launch=lambda **kwargs: (calls.append(("launch", kwargs)), Browser())[1])

    class Manager:
        def __enter__(self):
            return Playwright()

        def __exit__(self, *_args):
            return None

    package = ModuleType("playwright")
    api = ModuleType("playwright.sync_api")
    api.sync_playwright = Manager
    monkeypatch.setitem(sys.modules, "playwright", package)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", api)

    got = capture_page(
        "https://example.com/note#fragment",
        "field note",
        day="2026-10-22",
        root=tmp_path,
        timeout_ms=4321,
        resolver=_public_resolver,
    )
    assert got["width"] == 3840 and got["height"] == 2160
    assert got["boxes"] == [{"x": 20, "y": 40, "w": 160, "h": 32}]
    context = next(value for name, value in calls if name == "context")
    assert context["viewport"] == {"width": 1920, "height": 1080}
    assert context["device_scale_factor"] == 2 and context["color_scheme"] == "dark"
    assert context["storage_state"] is None and context["service_workers"] == "block" and ("clear_cookies",) in calls
    assert ("timeout", 4321) in calls
    assert next(call[1] for call in calls if call[0] == "goto") == "https://example.com/note"

    before = list(calls)
    cached = capture_page("https://example.com/note", "field note", day="2026-10-22", root=tmp_path, resolver=_public_resolver)
    assert cached["cached"] is True
    assert calls == before


def test_capture_rechecks_redirects_and_caps_the_chain_without_network(tmp_path, monkeypatch):
    from rushes.cards import MAX_REDIRECTS, capture_page

    resolved, visited = [], []

    def resolver(host, port, **_kwargs):  # noqa: ANN001
        resolved.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    class Request:
        resource_type = "document"

        def __init__(self, url, previous=None):
            self.url, self.redirected_from = url, previous

        def is_navigation_request(self):
            return True

    class Page:
        def route(self, _pattern, handler):
            self.handler = handler

        def set_default_timeout(self, _timeout):
            pass

        def goto(self, _url, **_kwargs):
            previous = None
            for n in range(MAX_REDIRECTS + 2):
                request = Request(f"https://hop{n}.example/path?token=secret", previous)
                route = SimpleNamespace(
                    continue_=lambda request=request: visited.append(request.url),
                    abort=lambda *_args: visited.append("aborted"),
                )
                self.handler(route, request)
                previous = request
            raise RuntimeError("navigation aborted at https://hop6.example/path?token=secret")

        def screenshot(self, **_kwargs):
            raise AssertionError("redirect failure must stop before a screenshot")

        def evaluate(self, *_args):
            raise AssertionError("redirect failure must stop before evaluation")

    page = Page()
    context = SimpleNamespace(clear_cookies=lambda: None, new_page=lambda: page, close=lambda: None)
    browser = SimpleNamespace(new_context=lambda **_kwargs: context, close=lambda: None)
    playwright = SimpleNamespace(chromium=SimpleNamespace(launch=lambda **_kwargs: browser))

    class Manager:
        def __enter__(self):
            return playwright

        def __exit__(self, *_args):
            return None

    api = ModuleType("playwright.sync_api")
    api.sync_playwright = Manager
    monkeypatch.setitem(sys.modules, "playwright", ModuleType("playwright"))
    monkeypatch.setitem(sys.modules, "playwright.sync_api", api)
    with pytest.raises(ValueError, match="too many redirects") as error:
        capture_page("https://start.example/path", "phrase", root=tmp_path, resolver=resolver)
    assert visited.count("aborted") == 1
    assert resolved == ["start.example", *[f"hop{n}.example" for n in range(MAX_REDIRECTS + 2)]]
    assert "token" not in str(error.value)


def test_browser_stamp_and_card_cache_key_follow_chromium_templates_and_fonts(ctx_factory, tmp_path, monkeypatch):
    from rushes.pipeline import cache_key, load_stages
    from rushes.stages import cards as stage

    executable = tmp_path / "chromium"
    fake_pw = SimpleNamespace(chromium=SimpleNamespace(executable_path=str(executable)))

    class Manager:
        def __enter__(self):
            return fake_pw

        def __exit__(self, *_args):
            return None

    api = ModuleType("playwright.sync_api")
    api.sync_playwright = Manager
    monkeypatch.setitem(sys.modules, "playwright", ModuleType("playwright"))
    monkeypatch.setitem(sys.modules, "playwright.sync_api", api)
    monkeypatch.setattr(stage, "playwright_available", lambda: True)
    monkeypatch.setattr(stage.importlib.metadata, "version", lambda _name: "1.2.3")
    missing = stage.browser_info()
    executable.write_bytes(b"browser")
    present = stage.browser_info()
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
        lambda: {"cards": [{"phrase": "field note", "url": "https://example.com/note?token=secret#part"}]},
    )
    [path] = cards_edits(ctx)
    assert "secret" not in path.read_text()
    assert read_artifact(path, "edits_cards")["cards"] == [{"phrase": "field note", "url": "https://example.com/note"}]


def test_missing_playwright_skips_with_exact_notice(ctx_factory, monkeypatch):
    from rushes.artifacts import read_artifact, write_artifact
    from rushes.pipeline import load_stages, run_stage
    from rushes.stages import cards as stage
    from rushes.stages.cut import timeline

    ctx = ctx_factory(**{"cards.enabled": True, "cards.sources": [{"phrase": "field note", "url": "https://example.com/note"}]})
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
    monkeypatch.setattr(stage, "playwright_available", lambda: False)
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
        {"cards": [{"phrase": "the field note", "url": "https://example.com/note"}]},
    )
    assert mapped["edits"]["cards"] == [
        {"url": "https://example.com/note", "t": 1.0, "hide": True},
        {"phrase": "the field note", "url": "https://example.com/note"},
    ]
