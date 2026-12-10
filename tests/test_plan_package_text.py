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
        ("Nasa gavin", "Use temperature anomalies", "rules"),  # finding 49: content wins over a folder name
        ("How Weather Stations Agree", "", "folder"),  # only when the transcript has no phrase
        ("untitled", "", "neutral"),
    ],
)
def test_fallback_title_never_a_label(tmp_path, folder, topic, want_tier):
    ctx = _ctx(tmp_path, name=folder)
    sents = SENTS if want_tier == "rules" else ["Um.", "It is what it is."]
    title, tier, why = fallback_title(ctx, topic, sents)
    assert tier == want_tier, why
    assert "test" not in title.lower() and "take" not in title.lower() and "gavin" not in title.lower()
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
    assert tt == [] and copy["thumb_source"]["tier"] == "none"
    assert copy["thumb_source"]["llm_configured"] is True  # no transcript/rules fallback after a configured tier fails


def test_package_reasks_short_model_copy_once_and_keeps_eight_scored_candidates(sample_run, tmp_path, fake):
    good = [
        "73% Less Waiting",
        "Queue Costs Double",
        "Three Missed Signals",
        "Before Cache Eviction",
        "Inside Worker Handoff",
        "Retries Expose Bottlenecks",
        "One Silent Fallback",
        "Latency Spikes Overnight",
    ]
    fake.replies = [
        json.dumps(
            {
                "titles": ["Why production pipelines hide their slowest failures"],
                "lead": "A practical pipeline walkthrough. It exposes the expensive handoffs.",
                "tags": ["pipeline"],
            }
        ),
        json.dumps({"thumb_text": ["Autonomous Fleet", "Pipelines Explained"]}),
        json.dumps({"thumb_text": good}),
    ]
    take = tmp_path / "take"
    take.mkdir()
    ctx = _pkg_ctx(take, sample_run.out, **{"llm.base_url": fake.url, "llm.local_urls": []})
    package(ctx)
    chosen = read_artifact(ctx.w("thumb_text.json"), "thumb_text")
    assert len(chosen) == 8 and set(chosen) == set(good)
    copy = read_artifact(ctx.w("copy.json"), "copy")
    assert copy["thumb_source"]["tier"] == "local" and copy["thumb_source"]["llm_configured"]
    assert len(copy["thumb_scores"]) == 8
    assert all(
        row["complements_title"] and row["length"] and row["concreteness"] > 0 and row["uniqueness"]
        for row in copy["thumb_scores"]
    )
    assert len(fake.completions) == 3
    repair = fake.completions[2]["body"]["messages"][-1]["content"]
    assert "is too short" in repair and "Autonomous Fleet" in repair  # the schema (8-16 options) asks again first


def test_package_copy_research_and_scoring_without_a_network_server(sample_run, tmp_path, monkeypatch):
    """Exercise the two model passes and repair contract without relying on a loopback socket."""
    from rushes.llm import TierAnswer
    from rushes.stages import package as package_mod

    good = [
        "73% Less Waiting",
        "Queue Costs Double",
        "Three Missed Signals",
        "Before Cache Eviction",
        "Inside Worker Handoff",
        "Retries Expose Bottlenecks",
        "One Silent Fallback",
        "Latency Spikes Overnight",
    ]
    calls = []

    def ask(_cfg, _system, _user, _schema, check, **kwargs):
        calls.append(kwargs)
        if kwargs["label"] == "package":
            return TierAnswer(
                {
                    "titles": ["Why production pipelines hide their slowest failures"],
                    "lead": "A practical pipeline walkthrough. It exposes expensive handoffs.",
                    "tags": ["pipeline"],
                },
                "local",
                "test tier",
            )
        rejected = {"thumb_text": ["Autonomous Fleet", "Pipelines Explained"]}
        assert "only 0 distinct candidates passed" in check(rejected)[0]
        accepted = {"thumb_text": good}
        assert check(accepted) == []
        return TierAnswer(accepted, "hosted", "best configured tier", attempts=[{"tier": "hosted", "ok": True}])

    monkeypatch.setattr(package_mod, "ask_tiers", ask)
    monkeypatch.setattr(package_mod, "tiers", lambda _cfg: ([object()], ""))
    take = tmp_path / "take"
    take.mkdir()
    ctx = _pkg_ctx(take, sample_run.out)
    package_mod.package(ctx)
    copy = read_artifact(ctx.w("copy.json"), "copy")
    assert set(read_artifact(ctx.w("thumb_text.json"), "thumb_text")) == set(good)
    assert len(copy["thumb_scores"]) == 8 and copy["thumb_source"]["tier"] == "hosted"
    assert all(x["complements_title"] and x["length"] and x["concreteness"] and x["uniqueness"] for x in copy["thumb_scores"])
    assert [x["label"] for x in calls] == ["package", "thumbnail text"]
    assert calls[1]["prefer_hosted"] is True and calls[1]["retries"] == 1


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


# ------------------------------------------------------------------------- topic-shift chapters (finding 49)
TOPICS = [
    ("ocean buoys measure sea surface temperature and the buoys drift with ocean currents.", 9),
    ("satellites orbit the planet and satellite sensors scan the atmosphere every day.", 22),
    ("glaciers retreat in the mountains and glacier ice melts into mountain rivers.", 13),
]


def _topic_sents(pause_between=2.5, dur=9.0):
    """Three topics of unequal length (81 s, 198 s, 117 s of speech), a pause before each new topic."""
    sents, t, i = [], 0.0, 0
    for k, (text, n) in enumerate(TOPICS):
        if k:
            t += pause_between
        for _ in range(n):
            sents.append({"id": i, "t0": t, "t1": t + dur, "text": text[0].upper() + text[1:]})
            t += dur + 0.3
            i += 1
    return sents


def test_chapters_start_at_topic_shifts_not_every_n_seconds():
    from rushes.stages.plan import rule_chapters

    sents = _topic_sents()
    chs = rule_chapters(sents, set(), 120.0, min_gap=10.0)
    assert [c["id"] for c in chs] == [0, 9, 31], chs  # the first sentence of each topic
    assert "Buoy" not in chs[1]["title"] and any(w in chs[1]["title"].lower() for w in ("satellite", "orbit", "sensor"))
    assert any(w in chs[2]["title"].lower() for w in ("glacier", "ice", "mountain"))


def test_chapter_rules_hold_for_any_spacing():
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from rushes.stages.plan import rule_chapters

    @settings(max_examples=60, deadline=None)
    @given(st.floats(30, 400), st.floats(5, 40), st.floats(0, 4))
    def prop(every, min_gap, pause):
        sents = _topic_sents(pause_between=pause)
        chs = rule_chapters(sents, set(), every, min_gap=min_gap)
        assert chs[0]["id"] == 0 and chs[0]["title"] == "Intro"
        starts = {s["id"]: s["t0"] for s in sents}
        ts = [starts[c["id"]] for c in chs]
        assert ts == sorted(ts) and len(set(ts)) == len(ts)
        assert all(b - a >= min_gap for a, b in zip(ts, ts[1:]))
        if len(chs) > 1:
            assert sents[-1]["t1"] - ts[-1] >= min_gap  # the last chapter is long enough too

    prop()


# --------------------------------------------------------------- profile [llm] reaches plan and package (finding 49)
def _profile_with_llm(tmp_path, url):
    d = tmp_path / "profiles"
    d.mkdir(exist_ok=True)
    (d / "mine.toml").write_text(
        f'extends = "talking-head"\n[llm]\nprovider = "openai-compatible"\nbase_url = "{url}"\n[plan]\nchapter_every = 40.0\n'
    )
    return load("mine", extra=[str(d)], hardware="cpu")


def test_profile_llm_reaches_the_planner_and_package(tmp_path, sample_run, monkeypatch):
    """The rc1 finding: a profile [llm] with a local base_url was ignored. Detection stays off here: the profile names it."""
    from rushes.stages import package as pkg_mod
    from rushes.stages import plan as plan_mod

    lines = []
    monkeypatch.setattr(plan_mod, "log", lambda *a: lines.append(" ".join(map(str, a))))
    monkeypatch.setattr(pkg_mod, "log", lambda *a: lines.append(" ".join(map(str, a))))
    f = FakeLLM(
        [
            json.dumps({"topic": "How stations track temperature anomalies", "chapters": [
                {"id": 0, "title": "Intro"}, {"id": 2, "title": "Why stations disagree"}]}),
            json.dumps({"titles": ["How weather stations agree on global warming"], "lead": "A short sample take here.",
                        "tags": ["climate"]}),
        ],
        model="profile-model",
    )  # fmt: skip
    try:
        prof = _profile_with_llm(tmp_path, f.url)
        assert prof.get("plan.llm") is True and prof.get("package.llm") is True  # inherited defaults
        ctx = Ctx(take=tmp_path / "take", outdir=tmp_path / "take" / "_rushes" / "t", profile=prof)
        (tmp_path / "take").mkdir()
        _sentences(ctx)
        plan(ctx)
        p = read_artifact(ctx.w("plan.json"), "plan")
        assert p["text_tier"]["tier"] == "local" and p["source"] == "llm"
        assert any(f.url in x and "profile-model" in x for x in lines if x.startswith("plan:")), lines
        pctx = Ctx(take=tmp_path / "take", outdir=sample_run.out, profile=prof)
        package(pctx)
        cp = read_artifact(pctx.w("copy.json"), "copy")
        assert cp["text_tier"]["tier"] == "local" and cp["title_source"]["tier"] == "local"
        assert any(f.url in x and "profile-model" in x for x in lines if x.startswith("package:")), lines
    finally:
        f.close()


def test_fallback_to_rules_says_why(tmp_path, monkeypatch):
    from rushes.stages import plan as plan_mod

    lines = []
    monkeypatch.setattr(plan_mod, "log", lambda *a: lines.append(" ".join(map(str, a))))
    ctx = _ctx(tmp_path, **{"llm.provider": "openai-compatible", "llm.base_url": closed_port_url()})
    _sentences(ctx)
    plan(ctx)
    assert any("rules" in x and "endpoint down" in x for x in lines), lines
