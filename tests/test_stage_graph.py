"""The stage graph is derived from declared data dependencies, and the declarations are checked (ADR 0020)."""

import itertools
import json
from pathlib import Path

import pytest

from rushes.pipeline import STAGE_NAMES, Ctx, load_stages, stage_graph
from rushes.profiles import load
from rushes.sched import ancestors, matches, overlap, topo_order

# Run-folder files the runner (not a stage) owns, and engine scratch every engine stage shares.
RUNNER_FILES = ["state.json", ".lock", "work/events.ndjson", "work/schedule.json", "work/live/**", "work/scratch/**"]


def _profile(*overrides: str):
    return load("talking-head", hardware="cpu", overrides=list(overrides))


PROFILES = {
    "default": (),
    "picture": ("matte.enabled=true", "skin.enabled=true", "bokeh.enabled=true", "camoverlay.enabled=true"),
    "cutout": ("matte.enabled=true", "camoverlay.enabled=true", "camoverlay.style=cutout", "graphics.enabled=true"),
}


@pytest.fixture(scope="module")
def stages():
    return load_stages()


def _waits(g: dict, b: str, a: str) -> bool:
    return a in ancestors(g, b)


def test_stage_names_is_a_topological_order(stages):
    for name, over in PROFILES.items():
        g = stage_graph(_profile(*over), stages)
        pos = {n: i for i, n in enumerate(STAGE_NAMES)}
        bad = [(b, a) for b, ds in g.items() for a in ds if pos[a] > pos[b]]
        assert not bad, f"{name}: a stage depends on a later one: {bad}"
        assert topo_order(g, STAGE_NAMES) == STAGE_NAMES  # the serial order is the graph's own tie-broken order


def test_owner_examples_hold_on_the_derived_graph(stages):
    for name, over in PROFILES.items():
        g = stage_graph(_profile(*over), stages)
        # analyze and transcribe both start right after ingest
        assert g["analyze"] == {"ingest"} and g["transcribe"] == {"ingest"}, name
        # thumbnails after transcribe + analyze, never after the render
        assert _waits(g, "thumbnails", "transcribe") and _waits(g, "thumbnails", "analyze")
        assert not _waits(g, "thumbnails", "render") and not _waits(g, "thumbnails", "qa"), name
        # package after the transcript and the plan, not the master
        assert _waits(g, "package", "transcribe") and _waits(g, "package", "plan")
        assert not _waits(g, "package", "render") and not _waits(g, "package", "captions"), name
        # shorts reframe from the mezzanine qa keeps for them (0.3): they follow qa; splitting the selection out to
        # run before the master is a follow-up (ADR 0020, streaming scope)
        assert _waits(g, "shorts", "qa"), name
        # captions after cut + transcribe; never waits for bokeh. The camera card shows skin's retouched camera, so
        # captions (placed around the card) wait for skin only when both the card and skin are on
        assert _waits(g, "captions", "cut") and _waits(g, "captions", "transcribe")
        prof = _profile(*over)
        card_skin = bool(prof.get("camoverlay.enabled")) and bool(prof.get("skin.enabled"))
        assert _waits(g, "captions", "skin") == card_skin and not _waits(g, "captions", "bokeh"), name
        # audio and captions never wait for the matte unless the cut-out needs it
        assert not _waits(g, "audio", "matte"), name
        # (or when the card shows skin's camera and skin bounds its mask by the matte)
        assert _waits(g, "captions", "matte") == (name == "cutout" or (card_skin and bool(prof.get("matte.enabled")))), name
        # everything that reads the EDL waits for scan, which may rewrite it
        for s in ("audio", "captions", "matte", "render", "thumbnails", "shorts", "package"):
            assert _waits(g, s, "scan"), (name, s)


def test_render_waits_for_every_picture_layer(stages):
    g = stage_graph(_profile(*PROFILES["picture"]), stages)
    for s in ("picture", "audio", "skin", "bokeh", "camoverlay", "graphics", "captions"):
        assert _waits(g, "render", s), s
    assert _waits(g, "qa", "render")


def test_render_waits_for_source_cards_when_enabled(stages):
    prof = _profile("cards.enabled=true")
    assert "work/cards/**" in stages["render"].need_list(prof)
    assert _waits(stage_graph(prof, stages), "render", "cards")


def test_concurrent_stages_never_write_the_same_file(stages):
    """Two stages may share a file in their footprints only when the graph orders them."""
    g = stage_graph(_profile(*PROFILES["picture"]), stages)
    for a, b in itertools.combinations(STAGE_NAMES, 2):
        if _waits(g, a, b) or _waits(g, b, a):
            continue
        clash = [(x, y) for x in stages[a].footprint for y in stages[b].footprint if overlap(x, y)]
        assert not clash, f"{a} and {b} may run together but both write {clash}"


def _declared(st, profile) -> list[str]:
    return [*st.need_list(profile), *st.footprint, *RUNNER_FILES]


@pytest.mark.e2e
def test_every_cache_input_is_a_declared_need(sample_run, stages):
    """The cache key and the graph never disagree: every run-folder file a stage keys on is declared."""
    for name, over in PROFILES.items():
        prof = _profile("render.width=640", "render.height=360", *over)
        ctx = Ctx(take=sample_run.take, outdir=sample_run.out, profile=prof)
        for st in stages.values():
            ctx.stage = st.name
            paths = [Path(p) for p in st.input_paths(ctx)]
            rel = [p.relative_to(ctx.outdir).as_posix() for p in paths if p.is_relative_to(ctx.outdir)]
            undeclared = [r for r in rel if not any(matches(d, r) for d in _declared(st, prof))]
            assert not undeclared, f"{name}: {st.name} keys on undeclared {undeclared}"


@pytest.mark.e2e
def test_recorded_access_matches_declarations(sample_run, stages):
    """The session's sample-take run ran under the access recorder (tests/access_recorder.py): every run-folder file
    a stage read is declared or its own, every file it wrote is in its footprint."""
    rec = json.loads((sample_run.base / "access.json").read_text())
    prof = _profile("render.width=640", "render.height=360")
    assert set(rec) >= {"ingest", "transcribe", "cut", "render", "qa"}, sorted(rec)
    problems = []
    for name, acc in rec.items():
        st = stages[name]
        allowed_read = _declared(st, prof)
        allowed_write = [*st.footprint, *RUNNER_FILES]
        problems += [f"{name} read {r}" for r in acc["read"] if not any(matches(d, r) for d in allowed_read)]
        problems += [f"{name} wrote {w}" for w in acc["write"] if not any(matches(d, w) for d in allowed_write)]
    assert not problems, "\n".join(problems)


@pytest.mark.e2e
def test_qa_provenance_lists_only_what_the_master_came_from(sample_run):
    """Review: out/qa.json is the same in a serial and a DAG run, whichever stages happened to finish before qa: its
    engines, programs and notices cover qa and the stages qa depends on, never a derivative that ran beside it."""
    qa = json.loads((sample_run.out / "out" / "qa.json").read_text())
    stages = load_stages()
    prof = load("talking-head", hardware="cpu", overrides=["render.width=640", "render.height=360"])
    allowed = ancestors(stage_graph(prof, stages), "qa") | {"qa"}
    listed = {row["stage"] for row in qa["engines"]} | {row.get("stage") for row in qa.get("plugins") or []} - {None}
    assert listed and listed <= allowed, sorted(listed - allowed)


def test_qa_reads_only_the_records_of_the_stages_it_depends_on(ctx_factory):
    """Review: a derivative that finished before qa in a DAG run (thumbnails, package) never enters qa's provenance."""
    from rushes.stages.qa import master_records

    ctx = ctx_factory()
    done = {"status": "done", "engines": [{"engine": "x/y", "backend": "cpu"}], "notices": [{"message": "m"}]}
    state = {"stages": {n: dict(done) for n in ("thumbnails", "render", "package", "ingest", "shorts", "qa")}}
    assert list(master_records(ctx, state)) == ["ingest", "render", "qa"]
