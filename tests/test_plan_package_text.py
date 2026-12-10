"""plan and package text: rules give real phrases; the model tier proposes, validators decide, tiers are recorded."""

import json
import time

import pytest

from rushes import llm
from rushes.artifacts import read_artifact, write_artifact
from rushes.phrases import NEUTRAL_TITLE, is_function, tokens
from rushes.pipeline import Ctx
from rushes.profiles import load
from rushes.stages.package import fallback_title, package
from rushes.stages.plan import plan, rule_chapters
from tests.fake_llm import FakeLLM, closed_port_url

SENTS = [
    "So the way that we keep track of what's going on is we use temperature anomalies.",
    "And it turns out that if you have a weather station in New York City and you compare it to a weather station in "
    "Montreal, they tell very different stories about the absolute temperature.",
    "So Montreal is colder, New York is often warmer.",
    "But when there's a warm month, it's basically the same in all three locations.",
    "So by looking at the anomalies at all those different points, you can average those.",
    "It turns out that you can fill out the gaps in the temperature record much more effectively.",
]


def _ctx(tmp_path, name="take", **values):
    prof = load("talking-head", hardware="cpu")
    prof.values.update(values)
    take = tmp_path / name
    take.mkdir(exist_ok=True)
    return Ctx(take=take, outdir=take / "_rushes" / "t", profile=prof)


def _sentences(ctx, texts=SENTS, step=30.0):
    sents = [{"id": i, "t0": i * step, "t1": i * step + step - 1, "text": t} for i, t in enumerate(texts)]
    write_artifact(ctx.w("sentences.json"), "sentences", sents)
    return sents


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setenv(llm.DETECT_ENV, "1")
    llm.reset_probes()
    f = FakeLLM()
    yield f
    f.close()
    llm.reset_probes()


def _decided(ctx, monkeypatch):
    seen = []
    monkeypatch.setattr(ctx.events, "decided", lambda msg, reason, **k: seen.append({"message": msg, "reason": reason, **k}))
    return seen


# ----------------------------------------------------------------------------------------------------- plan, rules
def test_rules_topic_and_chapters_are_phrases(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, **{"plan.chapter_every": 40.0})
    _sentences(ctx)
    seen = _decided(ctx, monkeypatch)
    plan(ctx)
    p = read_artifact(ctx.w("plan.json"), "plan")
    ws = tokens(p["topic"])
    assert 3 <= len(ws) <= 8 and not is_function(ws[0]) and not is_function(ws[-1]), p["topic"]
    assert p["topic_source"] == "rules" and p["text_tier"]["tier"] == "rules"
    assert "detection off" in p["text_tier"]["why"]  # plan.llm is on by default; the test session turns detection off
    assert p["chapters"][0]["title"] == "Intro" and len(p["chapters"]) >= 3
    for c in p["chapters"][1:]:
        cw = tokens(c["title"])
        assert c["title"].startswith("Part ") or (not is_function(cw[0]) and not is_function(cw[-1])), c
    assert all(not is_function(k) for k in p["keywords"])
    assert [d["message"] for d in seen] == ["chapter titles", "topic line"]
    assert seen[1]["chosen"]["tier"] == "rules"


def test_rules_chapter_title_never_a_keyword_bag():
    sents = [{"id": i, "t0": i * 60.0, "t1": i * 60.0 + 59, "text": t} for i, t in enumerate(
        ["Hello there.", "What do we have? We have agents, what agents have is what we have.", "And so on and so on."]
    )]  # fmt: skip
    chs = rule_chapters(sents, set(), 60.0)
    for c in chs[1:]:
        cw = tokens(c["title"])
        assert c["title"].startswith("Part ") or (not is_function(cw[0]) and not is_function(cw[-1])), c


def test_no_phrase_gives_empty_topic(tmp_path):
    ctx = _ctx(tmp_path)
    _sentences(ctx, ["Um, uh.", "So yeah, it is what it is."])
    plan(ctx)
    p = read_artifact(ctx.w("plan.json"), "plan")
    assert p["topic"] == "" and p["topic_source"] == "none"


# ------------------------------------------------------------------------------------------------ plan, model tier
def test_plan_local_proposal_accepted(tmp_path, fake, monkeypatch):
    fake.replies = [json.dumps({"topic": "How stations track temperature anomalies",
                                "chapters": [{"id": 0, "title": "Intro"}, {"id": 2, "title": "Why stations disagree"},
                                             {"id": 4, "title": "Averaging the anomalies"}]})]  # fmt: skip
    ctx = _ctx(tmp_path, **{"llm.base_url": fake.url, "llm.local_urls": []})
    _sentences(ctx)
    seen = _decided(ctx, monkeypatch)
    plan(ctx)
    p = read_artifact(ctx.w("plan.json"), "plan")
    assert p["source"] == "llm" and p["text_tier"]["tier"] == "local" and p["topic_source"] == "local"
    assert [c["title"] for c in p["chapters"]] == ["Intro", "Why stations disagree", "Averaging the anomalies"]
    assert p["topic"] == "How stations track temperature anomalies"
    assert read_artifact(ctx.w("plan_llm.json"), "plan_llm")["tier"] == "local"
    assert seen[0]["chosen"]["tier"] == "local" and "local endpoint answered" in seen[0]["reason"]


def test_plan_bad_proposal_rejected_keeps_rules(tmp_path, fake):
    bad = {"topic": "have agents what", "chapters": [{"id": 0, "title": "Intro"}, {"id": 3, "title": "the of"}]}
    fake.replies = [json.dumps(bad)]
    ctx = _ctx(tmp_path, **{"llm.base_url": fake.url, "llm.local_urls": [], "plan.chapter_every": 40.0})
    _sentences(ctx)
    plan(ctx)
    p = read_artifact(ctx.w("plan.json"), "plan")
    assert len(fake.completions) == 2  # rejected, repaired once, rejected again
    assert p["source"] == "rules" and p["text_tier"]["tier"] == "rules" and p["topic_source"] == "rules"
    assert p["topic"] != "have agents what" and "dangling" in p["text_tier"]["attempts"][0]["error"]
    assert not ctx.w("plan_llm.json").exists()


def test_plan_endpoint_down_falls_back_without_delay(tmp_path, monkeypatch):
    monkeypatch.setenv(llm.DETECT_ENV, "1")
    ctx = _ctx(tmp_path, **{"llm.provider": "openai-compatible", "llm.base_url": closed_port_url(), "llm.timeout": 300})
    _sentences(ctx)
    t0 = time.perf_counter()
    plan(ctx)
    assert time.perf_counter() - t0 < 2.0
    p = read_artifact(ctx.w("plan.json"), "plan")
    assert p["source"] == "rules" and "endpoint down" in p["text_tier"]["attempts"][0]["error"]


def test_plan_key_follows_the_local_endpoint(tmp_path, fake):
    from rushes.pipeline import cache_key, load_stages

    st = load_stages()["plan"]
    ctx = _ctx(tmp_path, **{"llm.base_url": closed_port_url(), "llm.local_urls": []})
    _sentences(ctx)
    down = cache_key(ctx, st)
    ctx2 = _ctx(tmp_path, **{"llm.base_url": fake.url, "llm.local_urls": []})
    assert cache_key(ctx2, st) != down
    vals = ctx2.profile.subset(st.reads)
    assert st.key_values(ctx2, vals)["llm.local_endpoint"] == fake.url
    assert "llm.local_endpoint" not in st.key_values(ctx2, {**vals, "plan.llm": False})  # off: never probed


# --------------------------------------------------------------------------------------------- package fallbacks
@pytest.mark.parametrize(
    ("folder", "topic", "want_tier"),
    [
        ("Project test", "Use temperature anomalies", "rules"),
        ("take_03", "", "rules"),
        ("How Weather Stations Agree", "Use temperature anomalies", "folder"),
        ("untitled", "", "neutral"),
    ],
)
def test_fallback_title_never_a_label(tmp_path, folder, topic, want_tier):
    ctx = _ctx(tmp_path, name=folder)
    sents = SENTS if want_tier != "neutral" else ["Um.", "It is what it is."]
    title, tier, why = fallback_title(ctx, topic, sents)
    assert tier == want_tier, why
    assert "test" not in title.lower() and "take" not in title.lower()
    if tier == "neutral":
        assert title == NEUTRAL_TITLE


def _pkg_ctx(take, out, **values):
    prof = load("talking-head", hardware="cpu", overrides=["render.width=640", "render.height=360"])
    prof.values.update(values)
    return Ctx(take=take, outdir=out, profile=prof)


def test_package_without_model_uses_a_transcript_phrase(sample_run, tmp_path, monkeypatch):
    take = tmp_path / "Project test"
    take.mkdir()
    ctx = _pkg_ctx(take, sample_run.out)
    seen = _decided(ctx, monkeypatch)
    package(ctx)
    meta = read_artifact(ctx.o("meta.json"), "meta")
    title = meta["snippet"]["title"]
    assert "Project test" not in title and title != NEUTRAL_TITLE
    copy = read_artifact(ctx.w("copy.json"), "copy")
    assert copy["title_source"]["tier"] == "rules" and copy["text_tier"]["tier"] == "rules"
    assert all("tier" in t for t in read_artifact(ctx.w("titles.json"), "titles"))
    assert [d["message"] for d in seen] == ["video title", "thumbnail text"]
    tt = read_artifact(ctx.w("thumb_text.json"), "thumb_text")
    assert all(len(tokens(t)) <= 4 and "Project" not in t for t in tt)


def test_package_local_proposal_accepted_and_bad_titles_dropped(sample_run, tmp_path, fake):
    fake.replies = [json.dumps({
        "titles": ["A short sample take about this pipeline and its parts", "Watch what happens when the", "x <b>"],
        "lead": "A short sample take. It shows the pipeline.", "tags": ["sample"], "thumb_text": ["Sample take", "of the"],
    })]  # fmt: skip
    take = tmp_path / "Project test"
    take.mkdir()
    ctx = _pkg_ctx(take, sample_run.out, **{"llm.base_url": fake.url, "llm.local_urls": []})
    package(ctx)
    copy = read_artifact(ctx.w("copy.json"), "copy")
    assert copy["text_tier"]["tier"] == "local"
    assert copy["titles"] == ["A short sample take about this pipeline and its parts"]
    assert set(copy["dropped_titles"]) == {"Watch what happens when the", "x <b>"}
    titles = read_artifact(ctx.w("titles.json"), "titles")
    assert {t["tier"] for t in titles} <= {"local", "rules"}
    meta = read_artifact(ctx.o("meta.json"), "meta")
    assert meta["snippet"]["title"] == "A short sample take about this pipeline and its parts"
    assert copy["title_source"]["tier"] == "local"
    tt = read_artifact(ctx.w("thumb_text.json"), "thumb_text")  # "of the" dangles; "Sample take" repeats the title
    assert "of the" not in tt and "Sample take" not in tt and copy["thumb_source"]["tier"] in ("rules", "none")


def test_package_endpoint_down_falls_back_without_delay(sample_run, tmp_path, monkeypatch):
    monkeypatch.setenv(llm.DETECT_ENV, "1")
    take = tmp_path / "take"
    take.mkdir()
    ctx = _pkg_ctx(take, sample_run.out, **{"llm.provider": "openai-compatible", "llm.base_url": closed_port_url()})
    t0 = time.perf_counter()
    package(ctx)
    assert time.perf_counter() - t0 < 3.0
    copy = read_artifact(ctx.w("copy.json"), "copy")
    assert copy["text_tier"]["tier"] == "rules" and "endpoint down" in copy["text_tier"]["attempts"][0]["error"]


def test_rules_thumb_text_complements_the_title():
    from rushes.stages.package import rules_thumb_text

    tt = rules_thumb_text(SENTS, 4, "Why NASA tracks temperature anomalies")
    assert all(not {w.lower() for w in tokens(t)} & {"temperature", "anomalies"} and len(tokens(t)) <= 4 for t in tt)
    assert rules_thumb_text(SENTS, 0, "") == []
