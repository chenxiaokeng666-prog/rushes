"""Structured feedback (review-loop.md point 3): ``<take>/feedback.json`` mapped to edits.json and per-take profile
values by ``rushes feedback apply``, every change reported with the decision id it came from."""

from __future__ import annotations

import json

import pytest

from rushes.artifacts import read_artifact

from .test_graphics import _ctx as _gfx_ctx
from .test_graphics import _said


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
