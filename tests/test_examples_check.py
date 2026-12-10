"""Tolerance comparison for reproducible example runs."""

import json
import shutil
from pathlib import Path

import jsonschema
import pytest

from rushes import examples
from rushes.cli import build_parser, main
from rushes.examples_check import compare, example_hint

DATA = Path(__file__).parent / "data" / "examples-runs" / "expected"


def _copy(tmp_path: Path) -> tuple[Path, Path]:
    expected = tmp_path / "expected"
    run = tmp_path / "run"
    shutil.copytree(DATA, expected)
    (run / "work").mkdir(parents=True)
    (run / "out").mkdir()
    for name in ("edl.json", "decisions.json", "chapters.json"):
        shutil.copy(expected / name, run / "work" / name)
    shutil.copy(expected / "qa.json", run / "out" / "qa.json")
    words = [[i / 10, (i + 1) / 10, f"token-{i:03d}"] for i in range(100)]
    (expected / "words_out.json").write_text(json.dumps({"words": words}))
    (run / "work" / "words_out.json").write_text(json.dumps({"words": words}))
    return expected, run


def _by_stage(results):
    return {result.stage: result for result in results}


def test_identical_recorded_run_matches(tmp_path):
    expected, run = _copy(tmp_path)
    results = compare(expected, run)
    assert results and all(result.status == "match" for result in results)


def test_cut_boundary_one_frame_is_close_and_five_frames_differs(tmp_path):
    expected, run = _copy(tmp_path)
    path = run / "work" / "edl.json"
    doc = json.loads(path.read_text())
    doc["pieces"][1]["src0"] += 1 / 30
    path.write_text(json.dumps(doc))
    cut = _by_stage(compare(expected, run))["cut"]
    assert cut.status == "close" and cut.delta["max_frames"] == 1
    doc["pieces"][1]["src0"] += 4 / 30
    path.write_text(json.dumps(doc))
    cut = _by_stage(compare(expected, run))["cut"]
    assert cut.status == "differs" and "cut" in cut.cause.lower() and cut.delta["max_frames"] == 5


def test_kept_word_overlap_below_98_percent_differs(tmp_path):
    expected, run = _copy(tmp_path)
    path = run / "work" / "words_out.json"
    doc = json.loads(path.read_text())
    doc["words"] = doc["words"][:97]
    path.write_text(json.dumps(doc))
    words = _by_stage(compare(expected, run))["words"]
    assert words.status == "differs" and words.delta["overlap"] == 0.97


def test_loudness_over_half_a_lu_differs(tmp_path):
    expected, run = _copy(tmp_path)
    path = run / "out" / "qa.json"
    doc = json.loads(path.read_text())
    doc["info"]["loudness"]["I"] = -13.4
    path.write_text(json.dumps(doc))
    audio = _by_stage(compare(expected, run))["audio"]
    assert audio.status == "differs" and audio.delta["loudness_lu"] == 0.6


def test_model_tier_text_change_is_reported_but_never_fails(tmp_path):
    expected, run = _copy(tmp_path)
    path = run / "work" / "chapters.json"
    doc = json.loads(path.read_text())
    doc["title"] = "Different title"
    doc["chapters"][0]["title"] = "Different chapter"
    path.write_text(json.dumps(doc))
    text = _by_stage(compare(expected, run))["model_text"]
    assert text.status == "match" and text.delta["changed"] == 2 and "reported only" in text.cause


@pytest.mark.parametrize("decision_id", ["graphic:link-card:0123456789ab", "overlay:lower-third:abcdef012345"])
def test_compound_decision_id_change_never_reports_a_false_match(tmp_path, decision_id):
    expected, run = _copy(tmp_path)
    for root in (expected, run / "work"):
        path = root / "decisions.json"
        doc = json.loads(path.read_text())
        doc.setdefault("decisions", []).append({"id": decision_id})
        path.write_text(json.dumps(doc))
    path = run / "work" / "decisions.json"
    doc = json.loads(path.read_text())
    doc["decisions"][-1]["id"] = decision_id.rsplit(":", 1)[0] + ":fedcba987654"
    path.write_text(json.dumps(doc))
    result = _by_stage(compare(expected, run))["decisions"]
    assert result.status == "differs"
    assert result.delta == {"missing": [decision_id], "added": [doc["decisions"][-1]["id"]]}


def test_cli_json_validates_and_doctor_hint_names_known_example(tmp_path, monkeypatch, capsys):
    expected, run = _copy(tmp_path)
    root = tmp_path / "examples"
    example = root / "synthetic"
    example.mkdir(parents=True)
    shutil.copytree(expected, example / "expected")
    (example / "media.toml").write_text(
        'licence = "CC0-1.0"\n'
        'attribution = "Synthetic fixture."\n'
        '[[files]]\nname = "clip.bin"\nurl = "https://fixtures.invalid/clip.bin"\nsize = 1\n'
        f'sha256 = "{"0" * 64}"\n'
    )
    state = {"schema": "rushes.state/2", "profile": "talking-head", "example": "synthetic"}
    (run / "state.json").write_text(json.dumps(state))
    monkeypatch.setattr(examples, "EXAMPLES_DIR", root)
    assert main(["examples", "check", "synthetic", str(run), "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    schema = json.loads((Path(examples.__file__).parent / "data" / "schema" / "examples-check.schema.json").read_text())
    jsonschema.validate(env["data"], schema)
    assert env["data"]["overall"] == "match"
    hint = example_hint(run)
    assert hint and hint["slug"] == "synthetic" and hint["command"].endswith(str(run.resolve()))
    doctor = build_parser().parse_args(["doctor", str(run)])
    assert doctor.run == str(run)


def test_check_rejects_an_unregistered_slug_before_reading_an_expected_path(tmp_path, monkeypatch, capsys):
    root = tmp_path / "examples"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.setattr(examples, "EXAMPLES_DIR", root)
    assert main(["examples", "check", "../outside", str(outside), "--json"]) == 2
    env = json.loads(capsys.readouterr().out)
    assert env["error"]["kind"] == "usage" and "invalid example slug" in env["error"]["message"]
