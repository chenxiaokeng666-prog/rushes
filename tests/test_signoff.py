"""Staged sign-off gates (review-loop point 5): cut, look, package, each recorded with the stage keys it approved."""

import hashlib
import json

import jsonschema
import pytest
from hypothesis import given, settings
from hypothesis import strategies as hs

from rushes import signoff
from rushes.artifacts import SCHEMA_DIR
from rushes.contract import RushesError
from rushes.pipeline import STAGE_NAMES

GROUPED = [s for g in signoff.ORDER for s in signoff.GROUPS[g]]
DRAFT = [s for g in signoff.ORDER for s in signoff.DRAFTS.get(g, ())]


def _stages(keys: dict[str, str]) -> dict:
    """A state.json ``stages`` map with every pipeline stage done under the given (or a default) key."""
    return {n: {"status": "done", "key": keys.get(n, f"k-{n}")} for n in STAGE_NAMES}


def _sign_all(fps: dict) -> dict:
    doc: dict = {}
    for g in signoff.ORDER:
        doc = signoff.sign(doc, g, fps, at="2026-01-01T00:00:00Z")
    return doc


def _state(doc: dict, fps: dict) -> dict[str, dict]:
    return {r["group"]: r for r in signoff.group_status(doc, fps)}


def test_groups_map_onto_the_real_stage_list():
    assert set(signoff.ORDER) == set(signoff.GROUPS) == {"cut", "look", "package"}
    assert set(GROUPED) | set(DRAFT) <= set(STAGE_NAMES)
    assert len(GROUPED + DRAFT) == len(set(GROUPED + DRAFT)), "a stage belongs to at most one group"
    assert {"plan", "cut"} <= set(signoff.GROUPS["cut"])
    assert {"picture", "matte", "skin", "bokeh", "camoverlay"} == set(signoff.GROUPS["look"])
    assert {"graphics", "captions"} <= set(signoff.GROUPS["package"])
    assert {"package", "thumbnails"} == set(signoff.DRAFTS["package"])
    # every gating stage runs before the master: a sign-off can always be made before the render it holds
    assert all(STAGE_NAMES.index(s) < STAGE_NAMES.index("render") for s in GROUPED)


@settings(max_examples=200, deadline=None)
@given(
    keys=hs.fixed_dictionaries({n: hs.text("0123456789abcdef", min_size=8, max_size=16) for n in STAGE_NAMES}),
    victim=hs.sampled_from(STAGE_NAMES),
    suffix=hs.text("xyz", min_size=1, max_size=4),
)
def test_invalidation_only_touches_groups_holding_the_stage(keys, victim, suffix):
    fps = signoff.fingerprints(_stages(keys))
    doc = _sign_all(fps)
    assert all(r["state"] == "signed" for r in signoff.group_status(doc, fps))
    after = signoff.fingerprints(_stages({**keys, victim: keys[victim] + suffix}))
    st = _state(doc, after)
    for g in signoff.ORDER:
        holds = victim in signoff.GROUPS[g]
        assert st[g]["state"] == ("stale" if holds else "signed"), (g, victim)
        assert st[g]["changed"] == ([victim] if holds else [])
        assert st[g]["drafts_changed"] == ([victim] if victim in signoff.DRAFTS.get(g, ()) else [])


def test_out_of_order_is_usage_error():
    fps = signoff.fingerprints(_stages({}))
    for group, doc in (("look", {}), ("package", {}), ("package", signoff.sign({}, "cut", fps, at="t"))):
        with pytest.raises(RushesError) as e:
            signoff.sign(doc, group, fps, at="t")
        assert e.value.kind == "usage" and "rushes signoff" in e.value.fix, group
    with pytest.raises(RushesError) as e:
        signoff.sign({}, "grade", fps, at="t")
    assert e.value.kind == "usage"


def test_stale_earlier_group_blocks_later_sign():
    fps = signoff.fingerprints(_stages({}))
    doc = signoff.sign(signoff.sign({}, "cut", fps, at="t"), "look", fps, at="t")
    moved = signoff.fingerprints(_stages({"cut": "other"}))
    with pytest.raises(RushesError) as e:
        signoff.sign(doc, "package", moved, at="t")
    assert e.value.kind == "usage" and "cut" in e.value.message


def test_unrun_member_cannot_be_signed():
    stages = _stages({})
    del stages["plan"]
    stages["cut"]["status"] = "failed"
    with pytest.raises(RushesError) as e:
        signoff.sign({}, "cut", signoff.fingerprints(stages), at="t")
    assert e.value.kind == "usage" and "plan" in e.value.message and "--to scan" in e.value.fix


def test_resign_after_change_is_signed():
    fps = signoff.fingerprints(_stages({}))
    doc = _sign_all(fps)
    moved = signoff.fingerprints(_stages({"captions": "new"}))
    assert _state(doc, moved)["package"]["state"] == "stale"
    doc = signoff.sign(doc, "package", moved, at="t2")
    assert all(r["state"] == "signed" for r in signoff.group_status(doc, moved))
    assert [h["group"] for h in doc["history"]] == ["cut", "look", "package", "package"]


def test_skipped_stage_signs_as_skipped():
    stages = _stages({})
    stages["bokeh"] = {"status": "skipped"}
    fps = signoff.fingerprints(stages)
    assert fps["bokeh"] == "skipped"
    doc = signoff.sign(signoff.sign({}, "cut", fps, at="t"), "look", fps, at="t")
    assert doc["signoffs"]["look"]["stages"]["bokeh"] == "skipped"


def test_drafts_recorded_when_present_and_never_required():
    stages = _stages({})
    del stages["package"], stages["thumbnails"]  # first pass: no master yet, so no title drafts or thumbnails
    fps = signoff.fingerprints(stages)
    doc = _sign_all(fps)
    assert doc["signoffs"]["package"]["drafts"] == {}
    later = signoff.fingerprints(_stages({}))  # the render ran, package and thumbnails exist now
    assert _state(doc, later)["package"]["state"] == "signed"
    doc = signoff.sign(doc, "package", later, at="t")
    assert set(doc["signoffs"]["package"]["drafts"]) == {"package", "thumbnails"}


def test_signoff_file_validates_and_round_trips(tmp_path):
    fps = signoff.fingerprints(_stages({}))
    doc = signoff.sign(_sign_all(fps), "look", fps, at="t", note="looks right", sample="pieces 1-3")
    signoff.save(tmp_path, doc)
    raw = json.loads((tmp_path / "signoff.json").read_text())
    assert raw["schema"] == "rushes.signoff/1"
    jsonschema.validate(raw, json.loads((SCHEMA_DIR / "signoff.json").read_text()))
    back = signoff.load(tmp_path)
    assert back["signoffs"]["look"]["note"] == "looks right" and back["signoffs"]["look"]["sample"] == "pieces 1-3"
    assert signoff.load(tmp_path / "nope")["signoffs"] == {}


def test_review_pack_hash_recorded_when_present(tmp_path):
    assert signoff.review_pack_hash(tmp_path) is None
    p = tmp_path / "work" / "draft" / "review.json"
    p.parent.mkdir(parents=True)
    p.write_bytes(b'{"schema": "rushes.review_pack/1"}')
    assert signoff.review_pack_hash(tmp_path) == "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()
