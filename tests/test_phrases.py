"""Real-phrase rules for topics and titles (rushes.phrases): POS-free, drawn from the transcript, never a keyword bag."""

import re

from hypothesis import given, settings
from hypothesis import strategies as st

from rushes.phrases import (
    NEUTRAL_TITLE,
    human_title,
    is_function,
    pick_phrase,
    proposal_problems,
    rules_title,
    tokens,
)

NASA = [
    "So the way that we keep track of what's going on is we use temperature anomalies.",
    "And it turns out that if you have a weather station that's say here in New York City and you compare it to a "
    "weather station in Washington DC or Montreal, they tell very different stories about the absolute temperature.",
    "So Montreal is colder, Washington DC is often warmer.",
    "But when they move up and down, when there's a warm month or a cold month, they move together.",
    "So the temperature anomalies are much more coherent than the absolute temperatures.",
]


def _sub(span: list[str], seq: list[str]) -> bool:
    n = len(span)
    return any(seq[i : i + n] == span for i in range(len(seq) - n + 1))


def test_keyword_bag_is_not_a_phrase():
    """The clean-install finding: 'have agents what' (three frequent words) must never be a rules topic."""
    assert is_function("have") and is_function("what")
    assert proposal_problems("have agents what", "topic")  # dangling 'what', one content word
    t = pick_phrase(["What do we have here? We have agents, and the agents do what we ask."])
    assert t is None or not is_function(t.words[0]) and not is_function(t.words[-1])


def test_nasa_topic_is_a_transcript_phrase():
    p = pick_phrase(NASA)
    assert p is not None
    ws = p.words
    assert 3 <= len(ws) <= 8 and not is_function(ws[0]) and not is_function(ws[-1])
    assert _sub([w.lower() for w in ws], [w.lower() for w in tokens(" ".join(NASA))])
    assert "temperature" in p.text.lower()  # the most repeated content word is in the chosen span


def test_rules_title_sentence_case_and_neutral_fallback():
    title, why = rules_title(NASA)
    assert title[0].isupper() and title != NEUTRAL_TITLE and "transcript" in why
    assert rules_title([]) == (NEUTRAL_TITLE, "no transcript")
    t, why = rules_title(["Um, uh, so, yeah.", "It is what it is."])
    assert t == NEUTRAL_TITLE and "no phrase" in why


def test_fillers_break_spans_and_no_adjacent_repeats():
    p = pick_phrase(["The global um temperature record record keeps rising"])
    assert p is None or ("um" not in [w.lower() for w in p.words] and "record record" not in p.text.lower())


def test_avoid_words_steer_to_a_different_phrase():
    first = pick_phrase(NASA)
    other = pick_phrase(NASA, min_words=2, max_words=4, avoid={w.lower() for w in first.words})
    assert other is None or not {w.lower() for w in other.words} & {w.lower() for w in first.words if not is_function(w)}


def test_human_folder_names():
    assert human_title("How Weather Stations Agree") == "How Weather Stations Agree"
    for bad in (
        "Project test",
        "take_03",
        "untitled",
        "2026-12-09 recording",
        "my video",
        "Final cut v2",
        "Clip 7",
        "IMG 2034",
        "raw",
    ):
        assert human_title(bad) is None, bad


def test_proposal_problems_per_kind():
    assert proposal_problems("How NASA measures global warming", "title") == []
    assert proposal_problems("Temperature anomalies explained", "topic") == []
    assert proposal_problems("Why stations agree", "chapter") == []
    assert proposal_problems("Warmer", "thumb", max_words=4) == []
    assert any("end" in p for p in proposal_problems("How NASA measures the", "title"))
    assert any("words" in p for p in proposal_problems("one two three four five six", "thumb", max_words=4))
    assert any("URL" in p for p in proposal_problems("see https://example.org now", "title"))
    assert any("<" in p for p in proposal_problems("a <b> title here", "title"))
    assert any("chars" in p for p in proposal_problems("x" * 30 + " global temperature", "title", max_chars=20))
    assert any("repeat" in p for p in proposal_problems("Global global warming", "topic"))


# ---------------------------------------------------------------------------------------------- property tests
VOCAB = [
    "the", "a", "of", "and", "to", "we", "it", "is", "what", "have", "um", "uh", "so", "that", "you", "in",
    "temperature", "station", "anomalies", "warmer", "Montreal", "record", "climate", "global", "data", "measure",
    "agents", "model", "ocean", "satellite", "NASA", "York", "rising", "maps",
]  # fmt: skip
sentence = st.lists(st.sampled_from(VOCAB), min_size=0, max_size=25).map(" ".join)
punct = st.sampled_from(["", ".", ",", "?", "!"])
transcripts = st.lists(st.tuples(sentence, punct).map("".join), min_size=0, max_size=8)


@settings(max_examples=300, deadline=None)
@given(transcripts)
def test_rules_title_is_a_phrase_from_the_transcript_or_neutral(sents):
    title, why = rules_title(sents)
    if title == NEUTRAL_TITLE:
        return
    ws = tokens(title)
    assert 3 <= len(ws) <= 8, title
    assert len(title) <= 70
    assert not is_function(ws[0]) and not is_function(ws[-1]), title
    assert sum(1 for w in ws if not is_function(w)) >= 2
    flat = [w.lower() for s in sents for w in tokens(s)]
    assert _sub([w.lower() for w in ws], flat), (title, sents)
    assert not re.search(r"\b(um|uh)\b", title.lower())


@settings(max_examples=200, deadline=None)
@given(transcripts, st.integers(1, 4), st.integers(0, 4))
def test_pick_phrase_respects_any_limits(sents, lo, extra):
    hi = lo + extra
    p = pick_phrase(sents, min_words=lo, max_words=hi)
    if p is None:
        return
    assert lo <= len(p.words) <= hi
    assert not is_function(p.words[0]) and not is_function(p.words[-1])
