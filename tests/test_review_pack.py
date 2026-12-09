"""The review pack (``work/draft/review.json``): stable decision ids anchored in take time (review-loop.md point 2)."""

import copy
import json
import math
import re

import jsonschema
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from rushes.artifacts import SCHEMA_DIR
from rushes.review_pack import Anchors, caption_cues, decision_key, ms, pack
from rushes.stages.captions import output_words
from rushes.stages.cut import place, snap
from rushes.timeline import from_dicts

from .conftest import has_ffmpeg

KINDS = ("cuts", "removed", "chapters", "captions", "graphics", "overlays")
VOCAB = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima"]


# ------------------------------------------------------------------------------------------------ a synthetic edit
def make_take(draw):
    """Sentences of words in take time (gaps far from the 0.28 s chunk rule), every sentence ending in a full stop."""
    n_sent = draw(st.integers(3, 7))
    words, sents, t = [], [], 0.37
    for sid in range(n_sent):
        n_words = draw(st.integers(2, 6))
        w0 = len(words)
        for k in range(n_words):
            dur = draw(st.integers(12, 45)) / 100 + 0.003
            text = draw(st.sampled_from(VOCAB)) + ("." if k == n_words - 1 else "")
            words.append({"w": text, "t0": round(t, 3), "t1": round(t + dur, 3), "i": len(words)})
            t += dur + 0.05
        sents.append(
            {
                "id": sid,
                "w0": w0,
                "w1": len(words) - 1,
                "t0": words[w0]["t0"],
                "t1": words[-1]["t1"],
                "text": " ".join(w["w"] for w in words[w0:]),
            }
        )
        t += draw(st.integers(60, 150)) / 100
    return words, sents, t


def make_pieces(sents, kept, fps, duration):
    pieces = [{"src0": sents[s]["t0"] - 0.1, "src1": sents[s]["t1"] + 0.1, "sids": [s]} for s in kept]
    snap(pieces, fps, duration)
    return place(pieces, fps)


def make_graphics(pieces, fps, specs):
    """Graphic cues at whole-frame offsets inside pieces, as the graphics stage writes them (frame-exact)."""
    out = []
    for i, (k, off, frames, kind, label) in enumerate(specs):
        p = pieces[k % len(pieces)]
        f0 = p["f0"] + off
        out.append(
            {
                "id": f"gfx-{i:03d}-{kind}",
                "kind": kind,
                "template": f"{kind}/clean",
                "params": {"label": label},
                "f0": f0,
                "f1": f0 + frames,
                "out0": round(f0 / fps, 6),
                "out1": round((f0 + frames) / fps, 6),
                "frames": frames,
                "box": {"x": 0.05, "y": 0.75, "w": 0.3, "h": 0.15},
                "clip": f"work/graphics/gfx-{i:03d}-{kind}.mov",
            }
        )
    return out


def make_overlays(pieces, ks):
    return [
        {
            "id": f"cam-{n:04d}",
            "kind": "camera",
            "owner": "camoverlay",
            "out0": pieces[k]["out0"],
            "out1": pieces[k]["out1"],
            "box": {"x": 0.7, "y": 0.7, "w": 0.25, "h": 0.25},
            "z": 10,
        }
        for n, k in enumerate(sorted({k % len(pieces) for k in ks}))
    ]


def build_inputs(words, sents, kept, fps, duration, gspecs, oks):
    pieces = make_pieces(sents, kept, fps, duration)
    pieces_t = from_dicts(pieces, fps)
    chapters = [
        {"t": 0.0 if i == 0 else round(pieces[i]["out0"], 2), "title": f"Part {i}", "id": kept[i]} for i in range(len(kept))
    ]
    edl = {
        "fps": fps,
        "out_fps": fps,
        "pieces": pieces,
        "runtime": pieces[-1]["out1"],
        "source_duration": duration,
        "chapters": chapters,
        "cut_sentences": [s["id"] for s in sents if s["id"] not in kept],
        "kept_sentences": list(kept),
    }
    cues = caption_cues(output_words(words, pieces), 32, 1)
    assert pieces_t
    return {
        "edl": edl,
        "words": words,
        "sentences": sents,
        "cues": cues,
        "graphics": make_graphics(pieces, fps, gspecs),
        "overlays": make_overlays(pieces, oks),
    }


@st.composite
def edits(draw):
    words, sents, duration = make_take(draw)
    fps = draw(st.sampled_from([24.0, 25.0, 30.0, 30000 / 1001, 60000 / 1001]))
    kept = sorted(draw(st.sets(st.integers(0, len(sents) - 1), min_size=2, max_size=len(sents))))
    gspecs = draw(
        st.lists(
            st.tuples(
                st.integers(0, 10),
                st.integers(0, 3),
                st.integers(5, 40),
                st.sampled_from(["lower-third", "link-card", "chapter-card"]),
                st.sampled_from(VOCAB),
            ),
            max_size=4,
        )
    )
    oks = draw(st.lists(st.integers(0, 10), max_size=3))
    return words, sents, duration, fps, kept, gspecs, oks


def ids(p: dict, kind: str | None = None) -> list[str]:
    return [e["id"] for k in KINDS if kind in (None, k) for e in p[k]]


def by_id(p: dict, kind: str) -> dict[str, dict]:
    return {e["id"]: e for e in p[kind]}


# ------------------------------------------------------------------------------------------------ the id function
def test_id_format_and_hash():
    a = decision_key("cut", ("main", 1000, 2500))
    assert a == decision_key("cut", ("main", 1000, 2500))
    assert re.fullmatch(r"cut:[0-9a-f]{7}", a)
    assert a != decision_key("cut", ("main", 1000, 2501))
    assert re.fullmatch(r"graphic:link-card:[0-9a-f]{7}", decision_key("graphic:link-card", ("x",)))


def test_ms_rounding_edge_is_off_the_half_millisecond():
    # a 29.97 fps frame instant can land on an exact half millisecond; float noise either side must not move it
    t = 15 * 1001 / 30000  # 0.5005 s
    assert ms(t) == ms(t + 1e-12) == ms(t - 1e-12) == 500
    assert ms(1.0) == 1000 and ms(0.0) == 0


def test_word_snap_survives_ms_rounding():
    words = [{"w": "a", "t0": 1.0, "t1": 1.3}, {"w": "b", "t0": 1.3, "t1": 1.62}, {"w": "c", "t0": 2.0, "t1": 2.4}]
    pieces = from_dicts([{"src0": 0.9, "src1": 2.5, "out0": 0.0, "out1": 1.6, "f0": 0, "f1": 48}], 30.0)
    an = Anchors(pieces, 30.0, words)
    assert an.at_word(0.4) == an.at_word(0.4004) == an.at_word(0.3996) == ("main", 1300)
    assert an.at_word(1.1) == ("main", 2000)


def test_at_frame_is_independent_of_other_pieces():
    a = from_dicts(
        [
            {"src0": 0.0, "src1": 1.0, "out0": 0, "out1": 1.0, "f0": 0, "f1": 30},
            {"src0": 5.0, "src1": 6.0, "out0": 1.0, "out1": 2.0, "f0": 30, "f1": 60},
        ],
        30.0,
    )
    b = from_dicts(
        [
            {"src0": 0.0, "src1": 1.5, "out0": 0, "out1": 1.5, "f0": 0, "f1": 45},
            {"src0": 5.0, "src1": 6.0, "out0": 1.5, "out1": 2.5, "f0": 45, "f1": 75},
        ],
        30.0,
    )
    assert Anchors(a, 30.0).at_frame(40) == Anchors(b, 30.0).at_frame(55) == ("main", ms(5.0 + 10 / 30))
    assert Anchors(a, 30.0).at_frame(60, end=True) == ("main", 6000)  # an end frame belongs to the piece it closes


# ------------------------------------------------------------------------------------------------ properties
@settings(max_examples=60, deadline=None)
@given(edits())
def test_rerun_without_edits_same_ids(e):
    words, sents, duration, fps, kept, gspecs, oks = e
    a = pack(**build_inputs(words, sents, kept, fps, duration, gspecs, oks))
    b = pack(**build_inputs(words, sents, kept, fps, duration, gspecs, oks))
    assert a == b
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert len(a["cuts"]) == len(kept) and len(a["removed"]) == len(sents) - len(kept)


@settings(max_examples=80, deadline=None)
@given(edits(), st.data())
def test_changed_cut_changes_only_its_id(e, data):
    words, sents, duration, fps, kept, gspecs, oks = e
    base = build_inputs(words, sents, kept, fps, duration, gspecs, oks)
    pieces = base["edl"]["pieces"]
    j = data.draw(st.integers(0, len(pieces) - 1), label="piece")
    d = data.draw(st.sampled_from([-3, -2, -1, 1, 2, 3]), label="frames")
    new = copy.deepcopy(pieces)
    nxt = new[j + 1]["src0"] if j + 1 < len(new) else duration
    new[j]["src1"] = round(new[j]["src1"] + d / fps, 4)
    if not (new[j]["src0"] + 0.2 < new[j]["src1"] < nxt - 0.01):
        return
    new = place([{k: p[k] for k in ("src0", "src1", "sids")} for p in new], fps)
    assert [p["src0"] for p in new] == [p["src0"] for p in pieces]
    a = pack(**base)
    edl = {**base["edl"], "pieces": new, "runtime": new[-1]["out1"]}
    b = pack(
        edl=edl,
        words=words,
        sentences=sents,
        cues=caption_cues(output_words(words, new), 32, 1),
        graphics=make_graphics(new, fps, gspecs),
        overlays=make_overlays(new, oks),
    )
    ca, cb = ids(a, "cuts"), ids(b, "cuts")
    assert [x == y for x, y in zip(ca, cb)] == [k != j for k in range(len(pieces))]
    for kind in ("removed", "chapters", "graphics"):
        assert ids(a, kind) == ids(b, kind), kind
    touched = {o["id"] for o in base["overlays"] if o["out0"] == pieces[j]["out0"]}  # a camera run over the changed piece
    assert [x["id"] for x in a["overlays"] if x["ref"] not in touched] == [
        x["id"] for x in b["overlays"] if x["ref"] not in touched
    ]
    lo, hi = pieces[j]["src0"] - 1e-6, max(pieces[j]["src1"], new[j]["src1"]) + 1e-6
    outside = lambda p: [c["id"] for c in p["captions"] if not lo <= c["src"] <= hi]  # noqa: E731
    assert outside(a) == outside(b)


def _perturb(p_in: dict, kind: str, i: int) -> dict:
    q = copy.deepcopy(p_in)
    if kind == "captions":
        q["cues"][i]["text"] += " zulu"
    elif kind == "graphics":
        q["graphics"][i]["params"] = {"label": q["graphics"][i]["params"]["label"] + "!"}
    elif kind == "graphics-move":  # to the start of another piece: it now opens a different sentence
        g, fps = q["graphics"][i], q["edl"]["fps"]
        here = next(k for k, p in enumerate(q["edl"]["pieces"]) if p["f0"] <= g["f0"] < p["f1"])
        p = q["edl"]["pieces"][(here + 1) % len(q["edl"]["pieces"])]
        n = g["f1"] - g["f0"]
        g.update(f0=p["f0"], f1=p["f0"] + n, out0=round(p["f0"] / fps, 6), out1=round((p["f0"] + n) / fps, 6))
    elif kind == "chapters":
        q["edl"]["chapters"][i]["title"] += " (new)"
    elif kind == "overlays":
        q["overlays"][i]["box"] = {**q["overlays"][i]["box"], "x": 0.05}
    return q


@settings(max_examples=80, deadline=None)
@given(edits(), st.sampled_from(["captions", "graphics", "graphics-move", "chapters", "overlays"]), st.data())
def test_perturb_one_decision_only_its_id_changes(e, what, data):
    words, sents, duration, fps, kept, gspecs, oks = e
    base = build_inputs(words, sents, kept, fps, duration, gspecs, oks)
    src = {
        "captions": base["cues"],
        "graphics": base["graphics"],
        "graphics-move": base["graphics"],
        "chapters": base["edl"]["chapters"],
        "overlays": base["overlays"],
    }[what]
    if not src:
        return
    i = data.draw(st.integers(0, len(src) - 1))
    a, b = pack(**base), pack(**_perturb(base, what, i))
    assume(not any(re.search(r"-\d+$", x) for x in ids(a) + ids(b)))  # true duplicates are numbered in output order
    kind = what.removesuffix("-move")
    target = {"captions": a["captions"], "graphics": a["graphics"], "chapters": a["chapters"], "overlays": a["overlays"]}[kind]
    changed = set(ids(a)) - set(ids(b))
    assert len(ids(a)) == len(ids(b))
    # the perturbed decision's id changed; nothing else did (a renamed entry may sort elsewhere, so compare as sets)
    old = [t for t in target if t.get("ref", None) == src[i].get("id")] if kind in ("graphics", "overlays") else None
    if old is not None:
        assert changed == {old[0]["id"]}
    else:
        assert len(changed) == 1 and changed <= set(ids(a, kind))


@settings(max_examples=60, deadline=None)
@given(edits(), st.integers(1, 3))
def test_ids_unique(e, dup):
    words, sents, duration, fps, kept, gspecs, oks = e
    base = build_inputs(words, sents, kept, fps, duration, gspecs, oks)
    base["cues"] = base["cues"] + [dict(base["cues"][0]) for _ in range(dup)]  # identical cues: same anchor
    base["overlays"] = base["overlays"] + [dict(o, id=o["id"] + "x") for o in base["overlays"]]
    p = pack(**base)
    every = ids(p)
    assert len(every) == len(set(every))
    first = p["captions"][0]["id"] if p["captions"] else None
    if first:
        assert {f"{first}-{k}" for k in range(2, dup + 2)} <= set(every)


# ------------------------------------------------------------------------------------------------ schema and content
def _schema() -> dict:
    return json.loads((SCHEMA_DIR / "review_pack.json").read_text())


def test_schema_is_valid_and_matches_the_artifact_name():
    s = _schema()
    jsonschema.Draft202012Validator.check_schema(s)
    assert s["properties"]["schema"]["const"] == "rushes.review_pack/1"


@settings(max_examples=30, deadline=None)
@given(edits())
def test_pack_validates_against_schema(e):
    words, sents, duration, fps, kept, gspecs, oks = e
    p = pack(**build_inputs(words, sents, kept, fps, duration, gspecs, oks))
    doc = {"schema": "rushes.review_pack/1", **p}
    jsonschema.validate(doc, _schema())
    assert p["id_scheme"] == "rushes.decision-id/1"


def test_entries_carry_times_and_positions():
    words = [
        {"w": w, "t0": 1.0 + i * 0.3, "t1": 1.25 + i * 0.3, "i": i} for i, w in enumerate("one two three. four five six.".split())
    ]
    sents = [
        {"id": 0, "t0": 1.0, "t1": 1.85, "text": "one two three."},
        {"id": 1, "t0": 1.9, "t1": 2.75, "text": "four five six."},
    ]
    pieces = make_pieces(sents, [0, 1], 30.0, 4.0)
    edl = {
        "fps": 30.0,
        "out_fps": 30.0,
        "pieces": pieces,
        "runtime": pieces[-1]["out1"],
        "chapters": [{"t": 0.0, "title": "Intro", "id": 0}],
    }
    p = pack(edl=edl, words=words, sentences=sents, cues=caption_cues(output_words(words, pieces), 32, 1))
    c = p["cuts"][0]
    assert (
        c["n"] == 1 and c["src0"] == pieces[0]["src0"] and c["out0"] == 0.0 and c["frames"] == pieces[0]["f1"] - pieces[0]["f0"]
    )
    assert c["text"] == "one two three." or c["text"].startswith("one two three.")
    assert p["chapters"][0]["title"] == "Intro" and p["chapters"][0]["t"] == 0.0
    assert [x["n"] for x in p["captions"]] == list(range(1, len(p["captions"]) + 1))
    assert p["counts"]["cuts"] == len(p["cuts"]) and p["runtime"] == pieces[-1]["out1"]
    assert all(math.isfinite(x["src"]) for x in p["captions"])


def test_placement_attached_by_cue_position():
    words = [{"w": w, "t0": 1.0 + i * 0.3, "t1": 1.25 + i * 0.3, "i": i} for i, w in enumerate("one two three.".split())]
    pieces = make_pieces([{"t0": 1.0, "t1": 1.85}], [0], 30.0, 3.0)
    cues = caption_cues(output_words(words, pieces), 32, 1)
    placed = [{"t0": c["t0"], "t1": c["t1"], "baseline": 0.8, "style": "halo", "box": [0.2, 0.75, 0.6, 0.05]} for c in cues]
    p = pack(edl={"fps": 30.0, "pieces": pieces, "runtime": pieces[-1]["out1"]}, words=words, cues=cues, placement=placed)
    assert p["captions"][0]["placement"] == {"baseline": 0.8, "style": "halo", "box": [0.2, 0.75, 0.6, 0.05]}
    q = pack(
        edl={"fps": 30.0, "pieces": pieces, "runtime": pieces[-1]["out1"]},
        words=words,
        cues=cues,
        placement=placed[:0] + [placed[0], placed[0]],
    )
    assert "placement" not in q["captions"][0] and any("placement" in w for w in q["warnings"])


@pytest.mark.parametrize("style_lines", [1, 2])
def test_caption_cues_match_the_captions_stage(style_lines):
    from rushes.stages.captions import chunk_words, cue_end, split_lines

    words = [
        [i * 0.3, i * 0.3 + 0.25, w] for i, w in enumerate("the quick brown fox jumps over the lazy dog again and again.".split())
    ]
    cues = caption_cues(words, 16, style_lines)
    chunks = chunk_words(words, 16, style_lines)
    assert [c["t0"] for c in cues] == [c[0][0] for c in chunks]
    assert [c["t1"] for c in cues] == [cue_end(chunks, i) for i in range(len(chunks))]
    assert [c["text"] for c in cues] == [
        "\n".join(" ".join(x[2] for x in ln) for ln in split_lines(c, 16, style_lines)) for c in chunks
    ]


# ------------------------------------------------------------------------------------------------ files and CLI
def _write_run(run, words, sents, kept, fps, duration, gspecs, oks):
    from rushes.artifacts import write_artifact

    inp = build_inputs(words, sents, kept, fps, duration, gspecs, oks)
    w = run / "work"
    (w / "overlays").mkdir(parents=True)
    edl = {**inp["edl"], "engine": "words", "source": "take.mp4", "reject": [], "warnings": []}
    write_artifact(w / "edl.json", "edl", edl)
    write_artifact(w / "words.json", "words", words)
    write_artifact(w / "sentences.json", "sentences", sents)
    write_artifact(w / "words_out.json", "words_out", output_words(words, inp["edl"]["pieces"]))
    write_artifact(w / "captions.json", "captions", {"chunks": len(inp["cues"]), "lint": []})
    g = {"engine": "fake", "reason": None, "cues": inp["graphics"], "skipped": []}
    write_artifact(w / "graphics.json", "graphics", g)
    gov = [
        {
            "id": c["id"],
            "kind": "graphic",
            "owner": "graphics",
            "out0": c["out0"],
            "out1": c["out1"],
            "box": c["box"],
            "clip": c["clip"],
            "z": 20,
        }
        for c in inp["graphics"]
    ]
    write_artifact(w / "overlays" / "graphics.json", "overlays", {"owner": "graphics", "overlays": gov})
    write_artifact(w / "overlays" / "camoverlay.json", "overlays", {"owner": "camoverlay", "overlays": inp["overlays"]})
    return inp


def test_build_writes_draft_review_from_work_files(tmp_path):
    from rushes.artifacts import read_artifact
    from rushes.review_pack import build

    words, sents, _ = make_take(_fixed_draw())
    run = tmp_path / "run"
    inp = _write_run(
        run, words, sents, [0, 2], 30.0, 12.0, [(0, 1, 30, "link-card", "docs"), (1, 0, 30, "lower-third", "me")], [1]
    )
    got = build(run)
    rj, md = run / "work" / "draft" / "review.json", run / "work" / "draft" / "review.md"
    assert got["path"] == str(rj) and got["summary"] == str(md)
    doc = read_artifact(rj, "review_pack")  # validates against the schema
    assert doc["counts"] == {
        "cuts": 2,
        "removed": len(sents) - 2,
        "chapters": 2,
        "captions": len(inp["cues"]),
        "graphics": 2,
        "overlays": 1,
    }
    assert [o["owner"] for o in doc["overlays"]] == ["camoverlay"]  # graphics come from graphics.json, once
    assert {g["ref"] for g in doc["graphics"]} == {"gfx-000-link-card", "gfx-001-lower-third"}
    assert doc["missing"] == [] and "work/edl.json" in doc["inputs"] and doc["links"] == {"draft": None, "review": None}
    text = md.read_text()
    for e in doc["cuts"] + doc["captions"] + doc["graphics"]:
        assert f"`{e['id']}`" in text
    before = rj.read_bytes()
    assert build(run)["cuts"] == got["cuts"] and rj.read_bytes() == before  # byte-identical: no timestamps
    assert build(run, live=lambda owner: owner != "camoverlay")["counts"]["overlays"] == 0
    dest = tmp_path / "elsewhere"
    assert build(run, dest)["path"] == str(dest / "review.json") and (dest / "review.md").exists()


def test_build_with_only_an_edl_lists_what_is_missing(tmp_path):
    from rushes.artifacts import write_artifact
    from rushes.review_pack import build

    pieces = place([{"src0": 1.0, "src1": 3.0, "sids": []}], 30.0)
    w = tmp_path / "work"
    w.mkdir()
    edl = {
        "fps": 30.0,
        "out_fps": 30.0,
        "engine": "silence",
        "source": "t.mp4",
        "pieces": pieces,
        "runtime": 2.0,
        "source_duration": 4.0,
    }
    edl |= {"cut_sentences": [], "kept_sentences": [], "chapters": [], "reject": [], "warnings": []}
    write_artifact(w / "edl.json", "edl", edl)
    p = build(tmp_path)
    assert p["counts"]["cuts"] == 1 and p["counts"]["captions"] == 0
    assert any(m.startswith("work/words_out.json") for m in p["missing"])


def test_missing_edl_is_usage_error(tmp_path, capsys):
    from rushes.cli import main

    take = tmp_path / "take"
    take.mkdir()
    rc = main(["review-pack", str(take), "--out", str(tmp_path / "run"), "--json"])
    env = json.loads(capsys.readouterr().out)
    assert rc == 2 and env["ok"] is False and env["error"]["kind"] == "usage" and "--to cut" in env["error"]["fix"]
    assert env["command"] == "review-pack"


def test_review_pack_cli_json(tmp_path, capsys):
    from rushes.cli import main

    words, sents, _ = make_take(_fixed_draw())
    take = tmp_path / "take"
    take.mkdir()
    run = tmp_path / "run"
    _write_run(run, words, sents, [0, 1, 2], 30.0, 12.0, [], [])
    rc = main(["review-pack", str(take), "--out", str(run), "--json"])
    env = json.loads(capsys.readouterr().out)
    assert rc == 0 and env["rushes_json"] == 1 and env["ok"] and env["command"] == "review-pack"
    assert env["data"]["path"].endswith("work/draft/review.json") and env["data"]["counts"]["cuts"] == 3
    assert env["data"]["cuts"][0]["id"].startswith("cut:")
    assert main(["review-pack", str(take), "--out", str(run)]) == 0
    assert "review pack:" in capsys.readouterr().out


def test_contract_lists_review_pack():
    from rushes.contract import contract

    c = contract()["commands"]["review-pack"]
    assert {"--json", "--dest", "--out", "--profile"} <= set(c["flags"]) and c["positionals"] == ["take"] and c["tier"] == "beta"


class _fixed_draw:
    """A draw() that returns the smallest choice: a deterministic take for file tests."""

    def __call__(self, strategy, label=None):
        from hypothesis import find

        return find(strategy, lambda _: True)


# ------------------------------------------------------------------------------------------------ the sample take
def _sample_pack(sample_run, capsys):
    from rushes.cli import main

    from .conftest import SAMPLE_ARGS

    rc = main(["review-pack", str(sample_run.take), *SAMPLE_ARGS, "--out", str(sample_run.out), "--json"])
    env = json.loads(capsys.readouterr().out)
    assert rc == 0 and env["ok"], env
    return env["data"]


@pytest.mark.e2e
@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_sample_run_rerun_without_edits_keeps_every_id(sample_run, capsys):
    from rushes.cli import main

    from .conftest import SAMPLE_ARGS

    a = _sample_pack(sample_run, capsys)
    assert a["counts"]["cuts"] > 1 and a["counts"]["captions"] > 5 and a["missing"] == []
    assert a["warnings"] == []  # the profile's caption settings re-derive the run's own cue count
    assert a["links"]["draft"] is None
    first = (sample_run.out / "work" / "draft" / "review.json").read_bytes()
    rc = main(["run", str(sample_run.take), *SAMPLE_ARGS, "--out", str(sample_run.out), "--json"])
    assert rc == 0, capsys.readouterr().out
    capsys.readouterr()
    b = _sample_pack(sample_run, capsys)
    assert ids(a) == ids(b)
    assert (sample_run.out / "work" / "draft" / "review.json").read_bytes() == first


@pytest.mark.e2e
@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_sample_run_changed_cut_changes_only_its_ids(sample_run, capsys):
    from rushes.cli import main

    from .conftest import SAMPLE_ARGS

    a = _sample_pack(sample_run, capsys)
    mid = a["cuts"][len(a["cuts"]) // 2]
    sid = mid["sids"][-1]
    (sample_run.take / "edits.json").write_text(json.dumps({"schema": "rushes.edits/2", "cut": [sid]}))
    rc = main(["run", str(sample_run.take), *SAMPLE_ARGS, "--out", str(sample_run.out), "--only", "cut", "captions", "--json"])
    assert rc == 0, capsys.readouterr().out
    capsys.readouterr()
    b = _sample_pack(sample_run, capsys)
    span = lambda e: (e["rush"], e["src0"], e["src1"])  # noqa: E731
    old, new = {span(e): e["id"] for e in a["cuts"]}, {span(e): e["id"] for e in b["cuts"]}
    assert set(old) != set(new)
    for s in set(old) & set(new):  # a piece the edit left alone keeps its id, wherever it now sits on the output
        assert old[s] == new[s]
    assert not set(old.values()) & {new[s] for s in set(new) - set(old)}  # a changed piece has a new id
    assert len(set(old) & set(new)) >= len(old) - 2
    assert sid in {e["sid"] for e in b["removed"]} and sid not in {e["sid"] for e in a["removed"]}
    assert set(ids(a, "removed")) <= set(ids(b, "removed"))
    lo = min(e["src0"] for e in a["cuts"] if span(e) not in new)
    hi = max(e["src1"] for e in a["cuts"] if span(e) not in new)
    keep = lambda p: [c["id"] for c in p["captions"] if not lo - 0.5 <= c["src"] <= hi + 0.5]  # noqa: E731
    assert keep(a) == keep(b) and len(keep(a)) > 3
