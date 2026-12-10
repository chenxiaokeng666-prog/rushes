from rushes.lint import captions, chapters, lint_text, youtube_metadata
from rushes.stages.scan import luhn, scan_text


def test_youtube_metadata_rules():
    assert youtube_metadata("Fine title", "desc", ["a", "b"]) == []
    errs = youtube_metadata("x" * 101, "<b>bad</b>", ["t" * 300, "u" * 300])
    assert any("title" in e for e in errs) and any("< or >" in e for e in errs) and any("tags" in e for e in errs)
    assert youtube_metadata("", "d", []) == ["title is empty"]


def test_chapter_rules():
    ok = [{"t": 0, "title": "A"}, {"t": 20, "title": "B"}, {"t": 40, "title": "C"}]
    assert chapters(ok, 60) == []
    assert chapters([{"t": 5, "title": "A"}] + ok[1:], 60)
    assert chapters(ok[:2], 60)
    assert chapters([{"t": 0, "title": "A"}, {"t": 5, "title": "B"}, {"t": 40, "title": "C"}], 60)


def test_caption_lint():
    assert captions([(0, 2, "short line")], 32, 20) == []
    assert captions([(0, 0.5, "a very long caption line that keeps going and going")], 32, 20)


def test_banned_words():
    hard, soft = lint_text("This is an INSANE trick from Acme", banned=[r"\bacme\b"], soft=[r"\binsane\b"])
    assert hard == [("banned", "Acme")] and soft == [("soft", "INSANE")]


def test_scan_secrets_and_pii():
    fake_key = "AKIA" + "ABCDEFGHIJKLMNOP"  # split so secret scanners do not flag the fixture
    hits = scan_text(f"my password is hunter2 and the key {fake_key}, mail me at someone@example.org")
    rules = {h["rule"] for h in hits}
    assert {"spoken-password", "aws-access-key", "email"} <= rules
    assert not scan_text("nothing to see here, just 42 apples")


def test_openai_style_key_requires_a_separator_and_key_length():
    key = "sk-" + "A1_" * 7
    assert any(h["rule"] == "openai-style-key" and h["match"] == key for h in scan_text(f"key={key}"))
    assert not scan_text("/srv/dev-disk-by-uuid-1234/x task-runner desk-notes sk-short")
    assert not scan_text("prefix" + key)


def test_luhn():
    assert luhn("4111 1111 1111 1111") and not luhn("4111 1111 1111 1112")


def test_caption_lint_can_leave_reading_speed_to_the_timing_rules():
    fast = [(0, 0.5, "a very fast caption line here")]
    assert any("chars/s" in e for e in captions(fast, 32, 17))
    assert captions(fast, 32, 17, check_cps=False) == []
