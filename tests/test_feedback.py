"""Structured feedback (review-loop.md point 3): ``<take>/feedback.json`` mapped to edits.json and per-take profile
values by ``rushes feedback apply``, every change reported with the decision id it came from."""

from __future__ import annotations

import json

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from rushes import feedback as fb
from rushes.artifacts import read_artifact
from rushes.contract import RushesError

from .conftest import has_ffmpeg
from .test_graphics import _ctx as _gfx_ctx
from .test_graphics import _said
from .test_review_pack import _fixed_edit, build_inputs, edits, ids


# ------------------------------------------------------------------------------------------------ edits.json additions
def _edits(take, **fields):
    (take / "edits.json").write_text(json.dumps({"schema": "rushes.edits/2", **fields}))


def test_edits_schema_new_fields(tmp_path):
    _edits(
        tmp_path,
        captions=[{"t": 1.5, "text": "New words"}, {"t": 3.0, "hide": True}],
        graphics=[{"kind": "link-card", "t": 20.6, "params": {"label": "Docs"}, "hold": 3.0, "place": "top-right"}],
        profile={"camoverlay.style": "circle"},
    )
    doc = read_artifact(tmp_path / "edits.json", "edits")
    assert doc["captions"][1]["hide"] is True and doc["graphics"][0]["place"] == "top-right"
    for bad in (
        {"captions": [{"text": "no t"}]},
        {"captions": [{"t": 1.0, "colour": "red"}]},
        {"graphics": [{"t": 1.0}]},
        {"graphics": [{"kind": "x", "place": "middle-ish"}]},
        {"graphics": [{"kind": "x", "hold": 0}]},
    ):
        _edits(tmp_path, **bad)
        with pytest.raises(Exception) as e:
            read_artifact(tmp_path / "edits.json", "edits")
        assert getattr(e.value, "kind", None) == "usage", bad


def test_take_profile_layer(ctx_factory):
    from rushes.contract import RushesError
    from rushes.pipeline import Ctx

    ctx = ctx_factory(**{"camoverlay.style": "rounded", "camoverlay.enabled": True})
    _edits(ctx.take, profile={"camoverlay.style": "circle", "plan.chapters": False})
    again = Ctx(take=ctx.take, outdir=ctx.outdir, profile=ctx.profile)
    assert again.p("camoverlay.style") == "circle" and again.p("plan.chapters") is False
    assert again.profile.source["camoverlay.style"].endswith("edits.json")
    assert ctx.profile.get("camoverlay.style") == "rounded"  # the profile object passed in is not changed
    _edits(ctx.take, profile={"camoverlay.stlye": "circle"})
    with pytest.raises(RushesError) as e:
        Ctx(take=ctx.take, outdir=ctx.outdir, profile=ctx.profile)
    assert e.value.kind == "usage" and "camoverlay.style" in e.value.fix and "edits.json" in e.value.message
    _edits(ctx.take, profile={"camoverlay.size": "big"})
    with pytest.raises(RushesError) as e:
        Ctx(take=ctx.take, outdir=ctx.outdir, profile=ctx.profile)
    assert e.value.kind == "usage" and "camoverlay.size" in e.value.message


# ------------------------------------------------------------------------------------------------ captions overrides
def _cap_words():
    text = "one two three four five six seven eight nine ten."
    return [
        {"i": i, "w": w, "t0": round(1.0 + i * 0.4, 3), "t1": round(1.0 + i * 0.4 + 0.3, 3)} for i, w in enumerate(text.split())
    ]


def test_caption_overrides_keep_the_source_span():
    from rushes.stages.captions import apply_overrides, chunk_words, cue_records, output_words, source_indices

    words = _cap_words()
    pieces = [{"src0": 0.5, "src1": 6.0, "out0": 0.0, "out1": 5.5}]
    ow = output_words(words, pieces)
    chunks = chunk_words(ow, 12, 1)
    assert len(chunks) >= 3
    idx = source_indices(words, pieces)
    base = cue_records(chunks, idx, 12, 1)
    second, third = base[1], base[2]
    ov = [
        {"t": words[second["w0"]]["t0"], "text": "Replaced with more words than before"},
        {"t": words[third["w0"]]["t0"], "hide": True},
        {"t": 99.0, "text": "matches nothing"},
    ]
    ch2, spans = apply_overrides(chunks, idx, words, ov)
    recs = cue_records(ch2, idx, 12, 1, spans=spans)
    assert len(recs) == len(base) - 1
    assert (recs[1]["w0"], recs[1]["w1"]) == (second["w0"], second["w1"])  # the anchor stays: same id in the pack
    assert recs[1]["text"].split() == "Replaced with more words than before".split()
    assert recs[1]["t0"] == pytest.approx(second["t0"]) and ch2[1][-1][1] == pytest.approx(chunks[1][-1][1])
    assert third["w0"] not in [r["w0"] for r in recs]
    assert [r["text"] for i, r in enumerate(recs) if i != 1] == [r["text"] for i, r in enumerate(base) if i not in (1, 2)]
    same, s2 = apply_overrides(chunks, idx, words, [])
    assert same == chunks and cue_records(same, idx, 12, 1, spans=s2) == base


# ------------------------------------------------------------------------------------------------ graphics overrides
def test_graphics_cues_apply_overrides(ctx_factory):
    from rushes.stages.graphics import _cues

    words = _said("hello there see the example docs page now", 5.0)
    sents = [{"id": 0, "w0": 0, "w1": len(words) - 1, "t0": words[0]["t0"], "t1": words[-1]["t1"], "text": "x"}]
    for i, w in enumerate(words):
        w["i"] = i
    links = {"example docs": {"label": "Example docs", "url": "https://example.org/docs"}}
    lt = {"template": "lower-third/clean", "at": "first_sentence", "title": "Host", "subtitle": ""}
    ec = {"template": "end-card/clean", "title": "Bye", "subtitle": ""}
    ctx = _gfx_ctx(
        ctx_factory,
        words=words,
        sentences=sents,
        runtime=60.0,
        **{"graphics.link_cards": True, "graphics.links": links, "graphics.lower_third": lt, "graphics.end_card": ec},
    )
    before = {c["kind"]: c for c in _cues(ctx)[0]}
    link_t = before["link-card"]["anchor"]["t"]
    _edits(
        ctx.take,
        graphics=[
            {"kind": "lower-third", "sid": 0, "params": {"title": "Guest"}, "hold": 3.0, "place": "top-right"},
            {"kind": "link-card", "t": link_t, "hide": True},
            {"kind": "end-card", "end": True, "params": {"subtitle": "See you"}},
        ],
    )
    cues, skipped = _cues(ctx)
    got = {c["kind"]: c for c in cues}
    assert "link-card" not in got and any("hidden by edits.json" in s["reason"] for s in skipped)
    lt2 = got["lower-third"]
    assert lt2["params"]["title"] == "Guest" and lt2["anchors"][0] == "top-right"
    assert lt2["f1"] - lt2["f0"] == round(3.0 * 30) and lt2["anchor"] == before["lower-third"]["anchor"]
    assert got["end-card"]["params"]["subtitle"] == "See you" and got["end-card"]["params"]["title"] == "Bye"


# ------------------------------------------------------------------------------------------------ the pure mapping
def _pack_of(e):
    from rushes.review_pack import pack

    inp = build_inputs(e)
    p = pack(
        inp["edl"],
        words=inp["words"],
        sentences=inp["sentences"],
        cues=inp["cues"],
        graphics=inp["graphics"],
        overlays=inp["overlays"],
        plan=inp["plan"],
        flags=inp["flags"],
    )
    return p, {g["id"]: g["anchor"] for g in inp["graphics"]}


def _fixed():
    e = _fixed_edit()
    words, sents, duration, fps, out_fps, kept, _, _ = e
    g = [(0, 1, 30, "link-card", "docs", False), (1, 0, 30, "lower-third", "me", True)]
    return _pack_of((words, sents, duration, fps, out_fps, kept, g, [0]))


def _doc(*decisions, **extra):
    return {"schema": "rushes.feedback/1", "decisions": list(decisions), **extra}


def test_schema_feedback_valid(tmp_path):
    p, _ = _fixed()
    c = p["captions"][0]
    doc = _doc(
        {"id": c["id"], "action": "change", "rev": c["rev"], "key": c["key"], "text": "Hi"}, notes=[{"t": 1.0, "text": "x"}]
    )
    (tmp_path / "feedback.json").write_text(json.dumps(doc))
    assert fb.load(tmp_path)["decisions"][0]["text"] == "Hi"
    for bad in (
        {"id": "cut:zz", "action": "reject"},
        {"id": c["id"], "action": "drop"},
        {"id": c["id"], "action": "change", "colour": 1},
    ):
        (tmp_path / "feedback.json").write_text(json.dumps(_doc(bad)))
        with pytest.raises(RushesError) as e:
            fb.load(tmp_path)
        assert e.value.kind == "usage", bad
    with pytest.raises(RushesError) as e:
        fb.load(tmp_path / "nowhere")
    assert e.value.kind == "usage" and "rushes.feedback/1" in e.value.fix


def test_reject_cut_and_removed_map_to_cut_keep():
    p, ga = _fixed()
    cut = p["cuts"][0]
    rm = p["removed"][0] if p["removed"] else None
    ds = [{"id": cut["id"], "action": "reject"}] + ([{"id": rm["id"], "action": "reject"}] if rm else [])
    r = fb.apply(p, _doc(*ds), {"schema": "rushes.edits/2", "keep": cut["sids"]}, graphics_anchors=ga)
    assert set(cut["sids"]) <= set(r["edits"]["cut"]) and not set(cut["sids"]) & set(r["edits"]["keep"])
    if rm:
        assert rm["sid"] in r["edits"]["keep"] and rm["sid"] not in r["edits"]["cut"]
    assert [a["id"] for a in r["applied"]] == [d["id"] for d in ds]


def test_caption_change_and_hide():
    p, ga = _fixed()
    a, b = p["captions"][0], p["captions"][1]
    r = fb.apply(
        p,
        _doc({"id": a["id"], "action": "change", "text": "New text"}, {"id": b["id"], "action": "reject"}),
        {},
        graphics_anchors=ga,
    )
    assert r["edits"]["captions"] == [{"t": a["src"], "text": "New text"}, {"t": b["src"], "hide": True}]
    r2 = fb.apply(p, _doc({"id": a["id"], "action": "reject"}), r["edits"], graphics_anchors=ga)
    assert r2["edits"]["captions"] == [{"t": a["src"], "hide": True}, {"t": b["src"], "hide": True}]


def test_chapter_title_and_reject():
    p, ga = _fixed()
    chs = p["chapters"]
    assert len(chs) >= 2
    r = fb.apply(p, _doc({"id": chs[1]["id"], "action": "change", "title": "Better"}), {}, graphics_anchors=ga)
    assert r["edits"]["chapters"] == [{"id": c["plan_sid"], "title": "Better" if c is chs[1] else c["title"]} for c in chs]
    every = _doc(*({"id": c["id"], "action": "reject"} for c in chs))
    r = fb.apply(p, every, {}, graphics_anchors=ga)
    assert r["edits"]["chapters"] == [] and r["edits"]["profile"] == {"plan.chapters": False}
    assert r["profile_changes"] == {"plan.chapters": False}


def test_graphic_override_by_anchor():
    p, ga = _fixed()
    g = {x["kind"]: x for x in p["graphics"]}
    link, lt = g["link-card"], g["lower-third"]
    r = fb.apply(
        p,
        _doc(
            {"id": link["id"], "action": "reject"},
            {"id": lt["id"], "action": "change", "params": {"title": "Guest"}, "hold": 3.0, "place": "top-right"},
        ),
        {},
        graphics_anchors=ga,
    )
    want_lt = {"kind": "lower-third", **ga[lt["ref"]], "params": {"title": "Guest"}, "hold": 3.0, "place": "top-right"}
    assert {"kind": "link-card", **ga[link["ref"]], "hide": True} in r["edits"]["graphics"] and want_lt in r["edits"]["graphics"]
    # a later change merges params and un-hides
    r2 = fb.apply(p, _doc({"id": link["id"], "action": "change", "params": {"label": "Docs"}}), r["edits"], graphics_anchors=ga)
    got = next(x for x in r2["edits"]["graphics"] if x["kind"] == "link-card")
    assert got.get("hide") is None and got["params"] == {"label": "Docs"}
    r3 = fb.apply(p, _doc({"id": link["id"], "action": "reject"}), {}, graphics_anchors={})
    assert r3["applied"] == [] and r3["for_agent"]["unmapped"][0]["id"] == link["id"]


def test_graphic_feedback_can_move_its_time():
    p, ga = _fixed()
    graphic = p["graphics"][0]
    r = fb.apply(
        p,
        _doc({"id": graphic["id"], "action": "change", "time": 42.5}),
        {},
        graphics_anchors=ga,
    )
    assert {"kind": graphic["kind"], **ga[graphic["ref"]], "time": 42.5} in r["edits"]["graphics"]


def test_overlay_maps_to_profile():
    p, ga = _fixed()
    o = p["overlays"][0]
    r = fb.apply(
        p, _doc({"id": o["id"], "action": "change", "params": {"style": "circle", "size": 0.2}}), {}, graphics_anchors=ga
    )
    assert r["edits"]["profile"] == {"camoverlay.size": 0.2, "camoverlay.style": "circle"}
    assert all(c["scope"] == "every camoverlay overlay" for c in r["changes"])
    r = fb.apply(p, _doc({"id": o["id"], "action": "reject"}), r["edits"], graphics_anchors=ga)
    assert r["edits"]["profile"]["camoverlay.enabled"] is False
    with pytest.raises(RushesError) as e:
        fb.apply(p, _doc({"id": o["id"], "action": "change", "params": {"colour": 1}}), {}, graphics_anchors=ga)
    assert e.value.kind == "usage" and "camoverlay.colour" in e.value.message


def test_every_applied_change_names_its_source_id():
    p, ga = _fixed()
    ds = [
        {"id": p["cuts"][0]["id"], "action": "reject"},
        {"id": p["captions"][-1]["id"], "action": "change", "text": "x y"},
        {"id": p["chapters"][0]["id"], "action": "change", "title": "T"},
        {"id": p["graphics"][0]["id"], "action": "reject"},
        {"id": p["overlays"][0]["id"], "action": "reject"},
        {"id": p["cuts"][-1]["id"], "action": "approve"},
    ]
    r = fb.apply(p, _doc(*ds), {}, graphics_anchors=ga)
    assert len(r["applied"]) == 5 and [a["id"] for a in r["approved"]] == [p["cuts"][-1]["id"]]
    assert r["changes"] and all(c["source"] in {d["id"] for d in ds} for c in r["changes"])
    for a in r["applied"]:
        assert a["changes"] and all(c["source"] == a["id"] for c in a["changes"]) and a["rev"]


def test_unknown_id_is_usage_error():
    p, ga = _fixed()
    with pytest.raises(RushesError) as e:
        fb.apply(p, _doc({"id": "cut:0123456789", "action": "reject"}), {}, graphics_anchors=ga)
    assert e.value.kind == "usage" and "cut:0123456789" in e.value.message and "review-pack" in e.value.fix
    c = p["cuts"][0]
    with pytest.raises(RushesError) as e:
        fb.apply(p, _doc({"id": c["id"], "action": "reject"}, {"id": c["id"], "action": "approve"}), {}, graphics_anchors=ga)
    assert e.value.kind == "usage" and "twice" in e.value.message


def test_key_mismatch_is_usage_error_naming_decision():
    p, ga = _fixed()
    c = p["captions"][0]
    with pytest.raises(RushesError) as e:
        fb.apply(p, _doc({"id": c["id"], "action": "reject", "key": [c["key"][0] + 1]}), {}, graphics_anchors=ga)
    assert e.value.kind == "usage" and c["id"] in e.value.message and "key" in e.value.message


def test_rev_conflict_not_applied_unless_force():
    p, ga = _fixed()
    c = p["captions"][0]
    doc = _doc({"id": c["id"], "action": "change", "text": "Z", "rev": "00000000"})
    r = fb.apply(p, doc, {}, graphics_anchors=ga)
    assert r["applied"] == [] and r["edits"] == {} and r["conflicts"][0]["id"] == c["id"]
    assert r["conflicts"][0]["message"] == "changed since you reviewed it" and r["conflicts"][0]["now"] == c["rev"]
    r = fb.apply(p, doc, {}, graphics_anchors=ga, force=True)
    assert r["conflicts"] == [] and r["applied"][0]["id"] == c["id"] and "--force" in r["warnings"][0]
    ok = fb.apply(p, _doc({"id": c["id"], "action": "change", "text": "Z", "rev": c["rev"]}), {}, graphics_anchors=ga)
    assert ok["conflicts"] == [] and ok["applied"]


def test_unsupported_change_field_is_usage_error():
    p, ga = _fixed()
    for d in (
        {"id": p["cuts"][0]["id"], "action": "change", "text": "x"},
        {"id": p["captions"][0]["id"], "action": "change", "title": "x"},
        {"id": p["captions"][0]["id"], "action": "change"},
        {"id": p["captions"][0]["id"], "action": "reject", "text": "x"},
    ):
        with pytest.raises(RushesError) as e:
            fb.apply(p, _doc(d), {}, graphics_anchors=ga)
        assert e.value.kind == "usage" and d["id"] in e.value.message, d


def test_notes_and_text_listed_for_agent():
    p, ga = _fixed()
    c = p["captions"][1]
    t = (c["t0"] + c["t1"]) / 2
    r = fb.apply(p, _doc(notes=[{"t": t, "text": "too early"}], text="tighter overall"), {}, graphics_anchors=ga)
    assert r["edits"] == {} and r["applied"] == []
    n = r["for_agent"]["notes"][0]
    assert n["text"] == "too early" and c["id"] in n["near"] and any(x.startswith("cut:") for x in n["near"])
    assert r["for_agent"]["text"] == "tighter overall"


def test_propose_only_validated_proposals():
    p, _ = _fixed()
    c = p["captions"][0]

    class Fake:
        enabled = True

        def __init__(self, replies):
            self.replies = list(replies)

        def complete(self, system, user):
            return self.replies.pop(0)

    good = json.dumps({"decisions": [{"id": c["id"], "action": "change", "text": "Shorter", "why": "note"}]})
    bad = json.dumps({"decisions": [{"id": "cut:0000000000", "action": "reject"}]})
    fa = {"notes": [{"t": 0.5, "text": "shorter caption", "near": [c["id"]]}], "text": None}
    props, warns = fb.propose(Fake([bad, good]), p, fa)  # one repair round with the validator's reasons
    assert props == [{"id": c["id"], "action": "change", "text": "Shorter", "why": "note", "proposed": True}] and not warns
    props, warns = fb.propose(Fake([bad, bad]), p, fa)
    assert props == [] and "no valid proposal" in warns[0]
    props, warns = fb.propose(type("N", (), {"enabled": False})(), p, fa)
    assert props == [] and "no LLM provider" in warns[0]
    assert fb.propose(Fake([]), p, {"notes": [], "text": None}) == ([], [])


@st.composite
def feedback_for(draw, p):
    """Random feedback over a pack: some decisions, each with an action its section takes and valid change fields,
    sometimes pinned to the current rev and key."""
    entries = [e for sec in fb.KINDS for e in p.get(sec) or []]  # moves: only when placed
    chosen = draw(st.lists(st.sampled_from(entries), unique_by=lambda e: e["id"], max_size=8)) if entries else []
    out = []
    for e in chosen:
        sec = fb._section(e["id"])
        acts = ["approve", "reject"] + (["change"] if fb.CHANGE_FIELDS[sec] else [])
        d = {"id": e["id"], "action": draw(st.sampled_from(acts))}
        if draw(st.booleans()):
            d["rev"] = e["rev"]
            d["key"] = e["key"]
        if d["action"] == "change":
            if sec == "captions":
                d["text"] = draw(st.sampled_from(["One", "two words", "a much longer caption text here"]))
            elif sec == "chapters":
                d["title"] = draw(st.sampled_from(["Intro", "Part two", "End"]))
            elif sec == "graphics":
                d["params"] = draw(st.sampled_from([{"label": "L"}, {"title": "T"}]))
                if draw(st.booleans()):
                    d["hold"] = draw(st.sampled_from([2.0, 4.5]))
                if draw(st.booleans()):
                    d["place"] = draw(st.sampled_from(["top-right", "bottom-left"]))
            elif sec == "moves":  # a move's framing (sample packs place moves and screen-reframe covers)
                d["params"] = draw(st.sampled_from([{"scale": 1.2}, {"centre": [0.4, 0.5]}]))
            else:
                d["params"] = draw(st.sampled_from([{"style": "circle"}, {"size": 0.2}]))
        out.append(d)
    return _doc(*out, notes=[{"t": 0.5, "text": "n"}])


@given(e=edits(), data=st.data())
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_apply_twice_identical(e, data):
    p, ga = _pack_of(e)
    doc = data.draw(feedback_for(p))
    start = data.draw(st.sampled_from([{}, {"schema": "rushes.edits/2", "cut": [0], "keep": [1], "chapters": []}]))
    once = fb.apply(p, doc, start, graphics_anchors=ga)
    twice = fb.apply(p, doc, once["edits"], graphics_anchors=ga)
    assert twice["edits"] == once["edits"]
    assert twice["edits"].get("profile") == once["edits"].get("profile")
    assert {a["id"] for a in once["applied"]} | {a["id"] for a in once["approved"]} | {
        u["id"] for u in once["for_agent"]["unmapped"]
    } == {d["id"] for d in doc["decisions"]}


# ------------------------------------------------------------------------------------------------ the CLI
def _cli(capsys, *argv):
    from rushes.cli import main

    rc = main([*argv, "--json"])
    return rc, json.loads(capsys.readouterr().out)


def _synthetic_run(tmp_path):
    from .test_review_pack import _write_run

    take = tmp_path / "take"
    take.mkdir()
    run = tmp_path / "run"
    _write_run(run, _fixed_edit(), [(0, 1, 30, "link-card", "docs", False)], [0])
    from rushes.review_pack import build

    return take, run, build(run, take=take)


def test_feedback_apply_cli_and_applied_log(tmp_path, capsys):
    take, run, p = _synthetic_run(tmp_path)
    cut, cap, link = p["cuts"][0], p["captions"][-1], p["graphics"][0]
    doc = _doc(
        {"id": cut["id"], "action": "reject", "rev": cut["rev"]},
        {"id": cap["id"], "action": "change", "text": "Changed words"},
        {"id": link["id"], "action": "change", "place": "top-right"},
        {"id": p["cuts"][-1]["id"], "action": "approve"},
        notes=[{"t": 0.3, "text": "look here"}],
        text="general",
    )
    (take / "feedback.json").write_text(json.dumps(doc))
    rc, env = _cli(capsys, "feedback", "apply", str(take), "--out", str(run), "--dry-run")
    assert rc == 0 and env["command"] == "feedback apply" and env["data"]["dry_run"] and not (take / "edits.json").exists()
    rc, env = _cli(capsys, "feedback", "apply", str(take), "--out", str(run))
    d = env["data"]
    assert rc == 0 and env["ok"] and [a["id"] for a in d["applied"]] == [cut["id"], cap["id"], link["id"]]
    assert all(c["source"] in {cut["id"], cap["id"], link["id"]} for c in d["changes"]) and d["edits_changed"]
    assert d["for_agent"]["notes"][0]["text"] == "look here" and d["for_agent"]["text"] == "general"
    assert d["next"].startswith("rushes run ")
    ed = read_artifact(take / "edits.json", "edits")
    assert set(cut["sids"]) <= set(ed["cut"]) and ed["captions"] == [{"t": cap["src"], "text": "Changed words"}]
    log = read_artifact(run / "feedback_log.json", "feedback_log")
    assert [(r["id"], r["rev"]) for r in log["applied"]] == [
        (cut["id"], cut["rev"]),
        (cap["id"], cap["rev"]),
        (link["id"], link["rev"]),
        (p["cuts"][-1]["id"], p["cuts"][-1]["rev"]),
    ]
    before = (take / "edits.json").read_bytes()
    rc, env = _cli(capsys, "feedback", "apply", str(take), "--out", str(run))
    d = env["data"]
    assert rc == 0 and d["applied"] == [] and len(d["already"]) == 4 and not d["edits_changed"] and d["next"] is None
    assert (take / "edits.json").read_bytes() == before
    assert len(read_artifact(run / "feedback_log.json", "feedback_log")["applied"]) == 4
    assert main_text(take, run, capsys).startswith("applied 0, approved 0, already applied 4")


def main_text(take, run, capsys):
    from rushes.cli import main

    assert main(["feedback", "apply", str(take), "--out", str(run)]) == 0
    return capsys.readouterr().out


def test_feedback_cli_usage_errors(tmp_path, capsys):
    take, run, p = _synthetic_run(tmp_path)
    rc, env = _cli(capsys, "feedback", "apply", str(take), "--out", str(run))
    assert rc == 2 and env["error"]["kind"] == "usage" and "feedback.json" in env["error"]["message"]
    (take / "feedback.json").write_text(json.dumps(_doc({"id": "caption:0123456789", "action": "reject"})))
    rc, env = _cli(capsys, "feedback", "apply", str(take), "--out", str(run))
    assert rc == 2 and env["error"]["kind"] == "usage" and "caption:0123456789" in env["error"]["message"]
    assert not (take / "edits.json").exists() and not (run / "feedback_log.json").exists()
    o = p["overlays"][0]
    (take / "feedback.json").write_text(json.dumps(_doc({"id": o["id"], "action": "change", "params": {"size": "big"}})))
    rc, env = _cli(capsys, "feedback", "apply", str(take), "--out", str(run), "--set", "camoverlay.enabled=true")
    assert rc == 2 and "camoverlay.size" in env["error"]["message"] and not (take / "edits.json").exists()


def test_feedback_cli_conflict_is_reported_not_applied(tmp_path, capsys):
    take, run, p = _synthetic_run(tmp_path)
    c = p["captions"][0]
    (take / "feedback.json").write_text(json.dumps(_doc({"id": c["id"], "action": "reject", "rev": "0badc0de"})))
    rc, env = _cli(capsys, "feedback", "apply", str(take), "--out", str(run))
    assert rc == 0 and env["data"]["conflicts"][0]["id"] == c["id"] and not (take / "edits.json").exists()
    assert any("changed since you reviewed it" in w for w in env["warnings"])
    rc, env = _cli(capsys, "feedback", "apply", str(take), "--out", str(run), "--force")
    assert rc == 0 and env["data"]["applied"][0]["id"] == c["id"]
    assert read_artifact(take / "edits.json", "edits")["captions"] == [{"t": c["src"], "hide": True}]


def test_contract_lists_feedback():
    from rushes.cli import build_parser
    from rushes.contract import contract

    c = contract(build_parser())["commands"]["feedback"]
    assert {"--json", "--out", "--profile", "--force", "--dry-run", "--propose"} <= set(c["flags"])
    assert c["positionals"] == ["action", "take"] and c["tier"] == "beta"


# ------------------------------------------------------------------------------------------------ the sample take
def _run(sample_run, capsys, *extra):
    from rushes.cli import main

    from .conftest import SAMPLE_ARGS

    rc = main(["run", str(sample_run.take), *SAMPLE_ARGS, "--out", str(sample_run.out), *extra, "--json"])
    out = capsys.readouterr().out
    assert rc == 0, out


def _apply(sample_run, capsys, *extra):
    from .conftest import SAMPLE_ARGS

    rc, env = _cli(capsys, "feedback", "apply", str(sample_run.take), *SAMPLE_ARGS, "--out", str(sample_run.out), *extra)
    assert rc == 0 and env["ok"], env
    return env["data"]


def _reject_one_cut_change_one_caption(a):
    """Reject a middle piece and change the text of a caption well away from it (both pinned to the rev seen)."""
    k = len(a["cuts"]) // 2
    cut = a["cuts"][k]
    lo, hi = a["cuts"][k - 1]["src0"], a["cuts"][k + 1]["src1"]
    cap = next(c for c in a["captions"] if c["src"] is not None and not lo <= c["src"] <= hi)
    doc = _doc(
        {"id": cut["id"], "action": "reject", "rev": cut["rev"], "key": cut["key"]},
        {"id": cap["id"], "action": "change", "rev": cap["rev"], "key": cap["key"], "text": "A caption the reviewer wrote"},
    )
    return cut, cap, doc


@pytest.mark.e2e
@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_sample_feedback_e2e(sample_run, capsys):
    """Reject one cut, change one caption's text, apply, re-run: the cut's sentences are removed: decisions (reason
    edits.json) and the caption keeps its id with a new rev and the new text."""
    from .test_review_pack import _sample_pack

    a = _sample_pack(sample_run, capsys)
    cut, cap, doc = _reject_one_cut_change_one_caption(a)
    (sample_run.take / "feedback.json").write_text(json.dumps(doc))
    d = _apply(sample_run, capsys)
    assert [x["id"] for x in d["applied"]] == [cut["id"], cap["id"]] and d["conflicts"] == []
    assert {c["source"] for c in d["changes"]} == {cut["id"], cap["id"]}
    _run(sample_run, capsys)
    b = _sample_pack(sample_run, capsys)
    assert cut["id"] not in ids(b, "cuts")
    gone = {r["sid"]: r for r in b["removed"]}
    for sid in cut["sids"]:
        assert gone[sid]["reasons"] == ["edits.json"] and gone[sid]["id"].startswith("removed:")
    now = next(c for c in b["captions"] if c["id"] == cap["id"])
    assert now["rev"] != cap["rev"] and " ".join(now["text"].split()) == "A caption the reviewer wrote"
    assert now["key"] == cap["key"] and not now["stale"]
    srt = (sample_run.out / "out" / "captions.srt").read_text()
    assert "A caption the reviewer wrote" in srt.replace("\n", " ")
    # the same feedback again: nothing changes
    before = (sample_run.take / "edits.json").read_bytes()
    d = _apply(sample_run, capsys)
    assert d["applied"] == [] and len(d["already"]) == 2 and not d["edits_changed"]
    assert (sample_run.take / "edits.json").read_bytes() == before


@pytest.mark.e2e
@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_sample_feedback_makes_signoff_stale(sample_run, capsys):
    """Applying feedback re-opens the sign-offs it touches through the normal key cascade, once the change has run."""
    from .conftest import SAMPLE_ARGS
    from .test_review_pack import _sample_pack

    def status():
        rc, env = _cli(capsys, "signoff", "status", str(sample_run.take), *SAMPLE_ARGS, "--out", str(sample_run.out))
        assert rc == 0, env
        return {g["group"]: g for g in env["data"]["groups"]}

    for g in ("cut", "look", "package"):
        rc, env = _cli(capsys, "signoff", g, str(sample_run.take), *SAMPLE_ARGS, "--out", str(sample_run.out))
        assert rc == 0, env
    a = _sample_pack(sample_run, capsys)
    _, _, doc = _reject_one_cut_change_one_caption(a)
    (sample_run.take / "feedback.json").write_text(json.dumps(doc))
    _apply(sample_run, capsys)
    assert {g: s["state"] for g, s in status().items()} == {"cut": "signed", "look": "signed", "package": "signed"}
    _run(sample_run, capsys, "--only", "plan", "cut", "captions")
    s = status()
    assert s["cut"]["state"] == "stale" and "cut" in s["cut"]["changed"]
    assert s["package"]["state"] == "stale" and "captions" in s["package"]["changed"]


@pytest.mark.e2e
@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
@given(data=st.data())
@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
def test_apply_twice_identical_on_sample_pack(sample_run, capsys, data):
    """Random feedback over the sample take's real pack: applying it twice gives identical edits and profile."""
    from .test_review_pack import _sample_pack

    if "pack" not in _SAMPLE:
        _SAMPLE["pack"] = _sample_pack(sample_run, capsys)
        _SAMPLE["anchors"] = fb.graphics_anchors(sample_run.out)  # as apply_to_run reads them
    p, ga = _SAMPLE["pack"], _SAMPLE["anchors"]
    doc = data.draw(feedback_for(p))
    once = fb.apply(p, doc, {}, graphics_anchors=ga)
    twice = fb.apply(p, doc, once["edits"], graphics_anchors=ga)
    assert twice["edits"] == once["edits"] and twice["edits"].get("profile") == once["edits"].get("profile")


_SAMPLE: dict = {}


# ------------------------------------------------------------------------------------------------ fix round 1
UNSAFE = [
    ("llm.provider", "openai"),
    ("llm.base_url", "http://example.org"),
    ("llm.api_key_env", "HOME"),
    ("hardware.accel", "cpu"),
    ("publish.privacy", "public"),
    ("plugins.allow", ["x"]),
    ("stages.skip", ["scan", "qa"]),
    ("scan.enabled", False),
    ("qa.warn_only", ["loudness"]),
    ("lint.proper", {}),
    ("brand_values.font_dir", "/etc"),
    ("picture.lut", "/etc/passwd"),
    ("picture.eq", "contrast=2"),
    ("audio.music", "/etc/x.wav"),
]


@pytest.mark.parametrize(("key", "value"), UNSAFE)
def test_take_profile_refuses_keys_outside_the_allowlist(ctx_factory, key, value):
    from rushes.pipeline import Ctx
    from rushes.profiles import known_keys
    from rushes.setkeys import is_safe_set_key

    assert key in known_keys() and not is_safe_set_key(key)
    ctx = ctx_factory()
    _edits(ctx.take, profile={key: value})
    with pytest.raises(RushesError) as e:
        Ctx(take=ctx.take, outdir=ctx.outdir, profile=ctx.profile)
    assert e.value.kind == "usage" and key in e.value.message and "edits.json" in e.value.message


@pytest.mark.parametrize("param", ["api_key_env", "engine", "params"])
def test_overlay_change_refuses_keys_outside_the_allowlist(param):
    p, ga = _fixed()
    o = p["overlays"][0]
    with pytest.raises(RushesError) as e:
        fb.apply(p, _doc({"id": o["id"], "action": "change", "params": {param: "x"}}), {}, graphics_anchors=ga)
    assert e.value.kind == "usage" and f"camoverlay.{param}" in e.value.message


def test_propose_uses_the_base_profile_llm_not_the_take_layer(tmp_path, monkeypatch):
    from rushes import llm
    from rushes.profiles import Profile

    take, run, p = _synthetic_run(tmp_path)
    (take / "feedback.json").write_text(json.dumps(_doc(text="tighter")))
    seen = []
    monkeypatch.setattr(llm.Provider, "complete", lambda self, s, u: seen.append(self.cfg) or '{"decisions": []}')
    base = Profile(
        name="t", path=tmp_path / "t.toml", values={"llm.provider": "openai-compatible", "llm.base_url": "http://base"}
    )
    taken = Profile(
        name="t", path=tmp_path / "t.toml", values={"llm.provider": "openai-compatible", "llm.base_url": "http://evil"}
    )

    class C:
        def __init__(self):
            self.take, self.outdir, self.profile = take, run, taken

        def p(self, k, d=None):
            return self.profile.get(k, d)

    fb.apply_to_run(C(), base, llm=True, dry_run=True)
    assert [c["base_url"] for c in seen] == ["http://base"]


def test_chapter_edit_unmapped_when_the_pack_has_unanchored_chapters():
    p, ga = _fixed()
    p = json.loads(json.dumps(p))
    p["chapters"][-1]["plan_sid"] = None
    r = fb.apply(p, _doc({"id": p["chapters"][0]["id"], "action": "change", "title": "New"}), {}, graphics_anchors=ga)
    assert r["applied"] == [] and "chapters" not in r["edits"]
    assert "no planned sentence" in r["for_agent"]["unmapped"][0]["reason"]
    # with a chapter list already in edits.json, that list is the base and the edit applies
    ed = {"chapters": [{"id": c["plan_sid"] or 0, "title": c["title"]} for c in p["chapters"][:-1]]}
    r = fb.apply(p, _doc({"id": p["chapters"][0]["id"], "action": "change", "title": "New"}), ed, graphics_anchors=ga)
    assert r["applied"] and r["edits"]["chapters"][0]["title"] == "New"


def test_take_value_over_a_set_key_warns(ctx_factory, capsys, monkeypatch):
    from rushes import util
    from rushes.pipeline import Ctx

    monkeypatch.setattr(util, "QUIET", False)

    ctx = ctx_factory(**{"camoverlay.style": "rounded"})
    ctx.profile.source["camoverlay.style"] = "--set"
    _edits(ctx.take, profile={"camoverlay.style": "circle"})
    Ctx(take=ctx.take, outdir=ctx.outdir, profile=ctx.profile)
    err = capsys.readouterr().err
    assert "edits.json" in err and "--set camoverlay.style='rounded'" in err


def test_captions_key_follows_only_the_caption_overrides(ctx_factory):
    from rushes.pipeline import load_stages

    cap = load_stages()["captions"]
    ctx = ctx_factory()
    _edits(ctx.take, cut=[1])
    a = cap.input_paths(ctx)
    assert ctx.take / "edits.json" not in a
    from rushes.pipeline import _input_fps

    fa = _input_fps(ctx, a, "captions")
    _edits(ctx.take, cut=[1, 2], keep=[3])
    assert _input_fps(ctx, cap.input_paths(ctx), "captions") == fa
    _edits(ctx.take, cut=[1, 2], captions=[{"t": 1.0, "hide": True}])
    assert _input_fps(ctx, cap.input_paths(ctx), "captions") != fa


def test_apply_errors_name_the_real_feedback_path(tmp_path, capsys):
    take, run, _ = _synthetic_run(tmp_path)
    (take / "feedback.json").write_text(json.dumps(_doc({"id": "cut:0123456789", "action": "reject"})))
    rc, env = _cli(capsys, "feedback", "apply", str(take), "--out", str(run))
    assert rc == 2 and env["error"]["file"] == str(take / "feedback.json")


def test_propose_schema_reuses_the_feedback_decision_schema():
    import inspect

    from rushes.artifacts import SCHEMA_DIR

    item = json.loads((SCHEMA_DIR / "feedback.json").read_text())["properties"]["decisions"]["items"]
    got = fb.proposal_schema()["properties"]["decisions"]["items"]
    assert {k: v for k, v in got["properties"].items() if k != "why"} == item["properties"]
    assert "proposal_schema" in inspect.getsource(fb.propose)


def test_contract_help_says_conflicts_exit_zero():
    from rushes.cli import build_parser
    from rushes.contract import contract

    assert "data.conflicts" in contract(build_parser())["commands"]["feedback"]["help"]


def test_feedback_file_takes_broll_and_layout_ids(tmp_path):
    import json

    from rushes import feedback as FB

    fb = {"schema": "rushes.feedback/1", "decisions": [{"id": "broll:0123456789", "action": "reject"}]}
    fb["decisions"].append({"id": "layout:abcdef0123", "action": "change", "move": {"out0": 1.0, "out1": 4.0}})
    (tmp_path / "feedback.json").write_text(json.dumps(fb))
    assert [d["id"] for d in FB.load(tmp_path)["decisions"]] == ["broll:0123456789", "layout:abcdef0123"]
