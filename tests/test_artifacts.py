"""Artifact schemas: every artifact a run writes carries a known ``schema`` and validates (DESIGN 8.3, 19)."""

import json
from pathlib import Path

import jsonschema
import pytest

from rushes.artifacts import SCHEMA_DIR, artifact_names, read_artifact, write_artifact
from rushes.cli import main
from rushes.contract import RushesError

from .conftest import has_ffmpeg


def test_schema_files_cover_the_design_table():
    want = {
        "ingest", "words", "sentences", "flags", "plan", "edl", "scan", "audio", "captions", "qa", "meta",
        "thumbnails", "shorts", "state", "edits", "overlays", "analysis", "redact",
    }  # fmt: skip
    assert want <= set(artifact_names())
    for n in artifact_names():
        d = json.loads((SCHEMA_DIR / f"{n}.json").read_text())
        jsonschema.Draft202012Validator.check_schema(d)
        assert d["properties"]["schema"]["const"].startswith(f"rushes.{n}/")


def test_write_adds_schema_and_round_trips(tmp_path):
    p = tmp_path / "plan.json"
    write_artifact(p, "plan", {"chapters": [{"id": 0, "title": "Intro"}], "source": "rules", "topic": "t", "keywords": []})
    raw = json.loads(p.read_text())
    assert raw["schema"] == "rushes.plan/1"
    assert read_artifact(p, "plan")["chapters"][0]["title"] == "Intro"


def test_list_and_mapping_artifacts_round_trip_unwrapped(tmp_path):
    words = [{"w": "hi", "t0": 0.0, "t1": 0.2, "i": 0}]
    write_artifact(tmp_path / "words.json", "words", words)
    assert json.loads((tmp_path / "words.json").read_text())["schema"] == "rushes.words/1"
    assert read_artifact(tmp_path / "words.json", "words") == words
    write_artifact(tmp_path / "flags.json", "flags", {"2": ["retake"]})
    assert read_artifact(tmp_path / "flags.json", "flags") == {"2": ["retake"]}


def test_invalid_write_raises_when_validation_on(tmp_path, monkeypatch):
    monkeypatch.setenv("RUSHES_VALIDATE_ARTIFACTS", "1")
    with pytest.raises(RushesError) as e:
        write_artifact(tmp_path / "edl.json", "edl", {"pieces": "nope"})
    assert e.value.kind == "internal"
    assert not (tmp_path / "edl.json").exists()
    monkeypatch.setenv("RUSHES_VALIDATE_ARTIFACTS", "0")
    write_artifact(tmp_path / "edl.json", "edl", {"pieces": "nope"})  # off: written, not checked


def test_unknown_artifact_name_and_future_version(tmp_path):
    with pytest.raises(RushesError):
        write_artifact(tmp_path / "x.json", "nonsense", {})
    p = tmp_path / "plan.json"
    p.write_text(json.dumps({"schema": "rushes.plan/99"}))
    with pytest.raises(RushesError) as e:
        read_artifact(p, "plan")
    assert "newer" in e.value.message
    p.write_text(json.dumps({"schema": "rushes.qa/2"}))
    with pytest.raises(RushesError):
        read_artifact(p, "plan")  # wrong artifact


def test_old_cache_artifact_without_schema_is_returned_unvalidated(tmp_path):
    p = tmp_path / "plan.json"
    p.write_text(json.dumps({"chapters": "v0.1 shape, not checked"}))
    assert read_artifact(p, "plan")["chapters"] == "v0.1 shape, not checked"
    q = tmp_path / "words.json"
    q.write_text(json.dumps([{"w": "a", "t0": 0, "t1": 1, "i": 0}]))
    assert read_artifact(q, "words")[0]["w"] == "a"


def test_edits_v1_file_still_accepted(tmp_path):
    p = tmp_path / "edits.json"
    p.write_text(json.dumps({"cut": [2, 4], "keep": [3], "chapters": [{"id": 0, "title": "Intro"}]}))
    ed = read_artifact(p, "edits")
    assert ed["schema"] == "rushes.edits/2"
    assert ed["cut"] == [2, 4] and ed["keep"] == [3] and ed["chapters"][0]["title"] == "Intro"
    assert ed["redact"] == [] and ed["overlays"] == [] and ed["shorts"] == []
    assert p.read_text() == json.dumps({"cut": [2, 4], "keep": [3], "chapters": [{"id": 0, "title": "Intro"}]})  # never rewritten


def test_edits_v2_fields_validated(tmp_path):
    p = tmp_path / "edits.json"
    p.write_text(json.dumps({"schema": "rushes.edits/2", "cut": ["x"]}))
    with pytest.raises(RushesError) as e:
        read_artifact(p, "edits")
    assert e.value.kind == "usage" and "edits.json" in e.value.message
    p.write_text(
        json.dumps(
            {
                "schema": "rushes.edits/2",
                "redact": [{"rush": "primary", "t0": 1, "t1": 2, "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2}],
                "thumbnail": {"text": "Hi", "frame": 3.5},
            }
        )
    )
    assert read_artifact(p, "edits")["thumbnail"]["frame"] == 3.5


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_artifact(tmp_path / "nope.json", "plan")


@pytest.mark.e2e
@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_every_golden_take_artifact_validates(sample_take, tmp_path, monkeypatch):
    monkeypatch.setenv("RUSHES_VALIDATE_ARTIFACTS", "1")
    out = tmp_path / "out"
    rc = main(["run", str(sample_take), "--profile", "talking-head", "--hardware", "cpu", "--out", str(out),
               "--set", "render.width=640", "--set", "render.height=360"])  # fmt: skip
    assert rc == 0
    files = sorted(list((out / "work").glob("*.json")) + list((out / "out").glob("*.json")))
    assert len(files) >= 15
    names = set(artifact_names())
    for f in files:
        doc = json.loads(f.read_text())
        assert isinstance(doc, dict) and "schema" in doc, f"{f.name} has no schema"
        name, _, ver = doc["schema"].removeprefix("rushes.").partition("/")
        assert name in names, f"{f.name}: unknown schema {doc['schema']}"
        schema = json.loads((SCHEMA_DIR / f"{name}.json").read_text())
        jsonschema.validate(doc, schema)
        assert ver.isdigit()
    state = json.loads((out / "state.json").read_text())
    assert state["schema"] == "rushes.state/2"
    jsonschema.validate(state, json.loads((SCHEMA_DIR / "state.json").read_text()))
    assert isinstance(SCHEMA_DIR, Path)


def test_user_file_errors_are_usage_errors_with_location(tmp_path):
    p = tmp_path / "edits.json"
    p.write_text('{\n "cut": [1,\n}')
    with pytest.raises(RushesError) as e:
        read_artifact(p, "edits")
    assert e.value.kind == "usage" and "line" in e.value.message and e.value.file == "edits.json:3" and e.value.fix
    p.write_text(json.dumps({"schema": "rushes.plan/1"}))
    with pytest.raises(RushesError) as e:
        read_artifact(p, "edits")
    assert e.value.kind == "usage"
    p.write_text(json.dumps({"schema": "rushes.edits/9"}))
    with pytest.raises(RushesError) as e:
        read_artifact(p, "edits")
    assert e.value.kind == "usage" and e.value.fix == "upgrade rushes"


def test_non_object_data_rejected(tmp_path):
    with pytest.raises(RushesError) as e:
        write_artifact(tmp_path / "plan.json", "plan", [1])
    assert "JSON object" in e.value.message


@pytest.mark.e2e
@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_corrupt_cache_artifact_reruns_stage(sample_take, tmp_path):
    from rushes.pipeline import Ctx, load_state, run
    from rushes.profiles import load

    out = tmp_path / "out"
    ov = ["render.width=320", "render.height=180", "shorts.count=0", "thumbnails.count=1"]
    prof = load("talking-head", hardware="cpu", overrides=ov)
    ctx = Ctx(take=sample_take, outdir=out, profile=prof)
    assert run(ctx)
    before = load_state(ctx)["stages"]
    (out / "work" / "plan.json").write_text("{not json")
    assert run(Ctx(take=sample_take, outdir=out, profile=prof))
    st = load_state(ctx)
    assert st["stages"]["plan"]["at"] != before["plan"]["at"]
    assert any("plan" in n for n in st["notes"])
    assert read_artifact(out / "work" / "plan.json", "plan")["chapters"]
