"""The versioned JSON envelope, error kinds, exit codes and `rushes contract`."""

import json

import pytest

from rushes.cli import build_parser, main
from rushes.contract import ERROR_KINDS, EXIT, RushesError, contract, envelope

from .conftest import has_ffmpeg


def test_envelope_shape():
    env = envelope("run", True, {"stages": {}})
    assert env["rushes_json"] == 1 and env["command"] == "run" and env["ok"] is True
    assert env["error"] is None and env["warnings"] == []


def test_unknown_error_kind_rejected():
    with pytest.raises(ValueError):
        RushesError("oops", "x")


def test_exit_codes_and_kinds():
    assert len(ERROR_KINDS) == 10
    assert EXIT["ok"] == 0 and EXIT["usage"] == 2 and EXIT["outdated"] == 3 and EXIT["interrupted"] == 130
    assert EXIT["missing_tool"] == 127 and EXIT["locked"] == 5 and EXIT["publish_refused"] == 4
    assert all(k in EXIT for k in ERROR_KINDS)


def test_error_envelope_fields():
    e = RushesError("gate_failed", "bad", fix="do x", stage="qa", file="out/qa.json")
    env = envelope("run", False, {}, e)
    assert env["error"] == {"kind": "gate_failed", "message": "bad", "stage": "qa", "file": "out/qa.json", "fix": "do x"}


def test_cli_profile_invalid_exit_2(tmp_path, capsys):
    rc = main(["profile", "validate", "talking-head", "--set", "cut.nonsense_key=1", "--json"])
    assert rc == 2
    env = json.loads(capsys.readouterr().out)
    assert env["ok"] is False and env["error"]["kind"] == "profile_invalid"


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_run_json_failed_stage_has_fix(sample_take, tmp_path, capfd):
    rc = main(
        ["run", str(sample_take), "--hardware", "cpu", "--out", str(tmp_path / "o"), "--to", "scan",
         "--set", 'scan.words=["Welcome"]', "--json"]
    )  # fmt: skip
    assert rc == 1
    env = json.loads(capfd.readouterr().out)
    assert env["ok"] is False and env["error"]["stage"] == "scan" and env["error"]["fix"]


def test_contract_lists_every_subcommand():
    c = contract()
    assert c["rushes_json"] == 1 and c["version"]
    sub = next(a for a in build_parser()._actions if a.choices and hasattr(a, "_name_parser_map"))
    for name, p in sub.choices.items():
        assert name in c["commands"], name
        flags = {s for a in p._actions for s in a.option_strings}
        assert flags <= set(c["commands"][name]["flags"]), name
    assert "contract" in c["commands"]


def test_contract_command_json(capsys):
    assert main(["contract", "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert env["command"] == "contract" and "run" in env["data"]["commands"]


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_logs_go_to_stderr_only(sample_take, tmp_path, capfd, monkeypatch):
    monkeypatch.setattr("rushes.util.QUIET", False)
    rc = main(["run", str(sample_take), "--hardware", "cpu", "--out", str(tmp_path / "o"), "--to", "ingest", "--json"])
    cap = capfd.readouterr()
    assert rc == 0
    assert json.loads(cap.out)["command"] == "run"
    assert "ingest" in cap.err
