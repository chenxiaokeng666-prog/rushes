"""Source cards: external page captures tied to the spoken source phrase."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

from PIL import Image

from rushes.captions_place import place_cues
from rushes.timeline import frame_pieces

FPS = 30.0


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
        def set_default_timeout(self, timeout):
            calls.append(("timeout", timeout))

        def goto(self, url, **kwargs):
            calls.append(("goto", url, kwargs))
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
    )
    assert got["width"] == 3840 and got["height"] == 2160
    assert got["boxes"] == [{"x": 20, "y": 40, "w": 160, "h": 32}]
    context = next(value for name, value in calls if name == "context")
    assert context["viewport"] == {"width": 1920, "height": 1080}
    assert context["device_scale_factor"] == 2 and context["color_scheme"] == "dark"
    assert context["storage_state"] is None and ("clear_cookies",) in calls
    assert ("timeout", 4321) in calls
    assert next(call[1] for call in calls if call[0] == "goto") == "https://example.com/note"

    before = list(calls)
    cached = capture_page("https://example.com/note", "field note", day="2026-10-22", root=tmp_path)
    assert cached["cached"] is True
    assert calls == before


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
    assert run_stage(ctx, load_stages()["cards"])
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
