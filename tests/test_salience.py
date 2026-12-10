"""Per-sentence salience (rushes.salience, work/salience.json): what is worth a camera move, rules first."""

import json

from hypothesis import given, settings
from hypothesis import strategies as st

from rushes.salience import REASONS, merge_model, rules_salience


def _s(i, text):
    return {"id": i, "t0": i * 5.0, "t1": i * 5.0 + 4.5, "text": text}


SENTS = [
    _s(0, "So we started looking at the weather stations."),
    _s(1, "The record goes back to 1880 and covers about 7,000 stations."),
    _s(2, "But it turns out the absolute temperatures tell different stories."),
    _s(3, "This is the most important thing to understand about the record."),
    _s(4, "Um, yeah, so, okay."),
    _s(5, "And that is why the anomalies agree everywhere."),
]


def _by_id(items):
    return {x["id"]: x for x in items}


def test_rules_tag_numbers_turns_emphasis_and_topic_ends():
    got = _by_id(rules_salience(SENTS, chapter_starts={0, 6}, keywords=["anomalies", "stations", "record"]))
    assert got[1]["reason"] == "number" and got[1]["score"] >= 0.3
    assert got[2]["reason"] == "turn" and "turns out" in got[2]["cues"]
    assert got[3]["reason"] == "emphasis"
    assert got[5]["reason"] in ("punchline", "key_point") and "ends a topic" in got[5]["cues"]
    assert got[4]["reason"] == "none" and got[4]["score"] < 0.15
    assert all(0.0 <= x["score"] <= 1.0 and x["reason"] in REASONS and x["source"] == "rules" for x in got.values())


def test_model_proposals_merge_and_bad_items_drop():
    rules = rules_salience(SENTS, chapter_starts={0}, keywords=[])
    props = [
        {"id": 3, "score": 0.95, "reason": "key_point"},
        {"id": 99, "score": 0.9, "reason": "number"},  # not a kept sentence: dropped
        {"id": 1, "score": 1.7, "reason": "number"},  # out of range: dropped
        {"id": 2, "score": 0.5, "reason": "shouting"},  # unknown reason: dropped
    ]
    out, dropped = merge_model(rules, props, "local")
    got = _by_id(out)
    assert got[3] == {**got[3], "score": 0.95, "reason": "key_point", "source": "local"}
    assert got[1]["source"] == "rules" and got[1]["score"] <= 0.4  # unlisted: rules score, capped under the picks
    assert len(dropped) == 3 and len(out) == len(SENTS)


WORDS = ["the", "but", "turns", "out", "most", "1880", "percent", "really", "stations", "record", "um", "and", "best"]
texts = st.lists(st.lists(st.sampled_from(WORDS), min_size=0, max_size=14).map(" ".join), min_size=0, max_size=12)


@settings(max_examples=200, deadline=None)
@given(texts, st.sets(st.integers(0, 12)))
def test_rules_salience_is_total_bounded_and_deterministic(ts, starts):
    sents = [_s(i, t + ("." if t else "")) for i, t in enumerate(ts)]
    a = rules_salience(sents, chapter_starts=starts, keywords=["stations", "record"])
    b = rules_salience(sents, chapter_starts=starts, keywords=["stations", "record"])
    assert a == b
    assert [x["id"] for x in a] == [s["id"] for s in sents]
    assert all(0.0 <= x["score"] <= 1.0 and x["reason"] in REASONS for x in a)
    assert all((x["reason"] == "none") == (x["score"] < 0.15) for x in a)
    json.dumps(a)


def test_plan_writes_salience(tmp_path):
    from rushes.artifacts import read_artifact, write_artifact
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.plan import plan

    prof = load("talking-head", hardware="cpu")
    take = tmp_path / "take"
    take.mkdir()
    ctx = Ctx(take=take, outdir=take / "_rushes" / "t", profile=prof)
    write_artifact(ctx.w("sentences.json"), "sentences", SENTS)
    write_artifact(ctx.w("flags.json"), "flags", {"4": ["filler"]})
    plan(ctx)
    sal = read_artifact(ctx.w("salience.json"), "salience")
    assert sal["source"] == "rules" and [x["id"] for x in sal["sentences"]] == [0, 1, 2, 3, 5]  # cut sentence left out


def test_plan_merges_model_salience_and_drops_bad_picks(tmp_path, monkeypatch):
    from rushes import llm
    from rushes.artifacts import read_artifact, write_artifact
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.plan import plan
    from tests.fake_llm import FakeLLM

    f = FakeLLM([json.dumps({
        "topic": "How the temperature record works",
        "chapters": [{"id": 0, "title": "Intro"}, {"id": 3, "title": "The key idea"}],
        "salient": [{"id": 3, "score": 0.9, "reason": "key_point"}, {"id": 4, "score": 0.8, "reason": "turn"}],
    })])  # fmt: skip
    try:
        prof = load("talking-head", hardware="cpu")
        prof.values.update({"llm.provider": "openai-compatible", "llm.base_url": f.url})
        take = tmp_path / "take"
        take.mkdir()
        ctx = Ctx(take=take, outdir=take / "_rushes" / "t", profile=prof)
        write_artifact(ctx.w("sentences.json"), "sentences", SENTS)
        write_artifact(ctx.w("flags.json"), "flags", {"4": ["filler"]})
        llm.reset_probes()
        plan(ctx)
        sal = read_artifact(ctx.w("salience.json"), "salience")
        got = {x["id"]: x for x in sal["sentences"]}
        assert sal["source"] == "local" and got[3]["source"] == "local" and got[3]["score"] == 0.9
        assert sal["dropped"] == [{"id": 4, "score": 0.8, "reason": "turn"}]  # a cut sentence: not kept
        assert all(x["score"] <= 0.4 for i, x in got.items() if i != 3)
    finally:
        f.close()
