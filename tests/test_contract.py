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


def test_usage_errors_are_enveloped_under_json(capsys):
    for argv in (["run", "--bogus", "--json"], ["--json"], ["profile", "nope", "--json"]):
        rc = main(argv)
        env = json.loads(capsys.readouterr().out)
        assert rc == 2 and env["ok"] is False and env["error"]["kind"] == "usage" and env["error"]["fix"], argv


def test_usage_errors_human_mode_unchanged(capsys):
    with pytest.raises(SystemExit) as e:
        main(["run", "--bogus"])
    assert e.value.code == 2 and "error: " in capsys.readouterr().err


def test_unexpected_exception_is_internal(monkeypatch, capsys):
    def boom(args):
        raise RuntimeError("kaput")

    monkeypatch.setattr("rushes.cli.cmd_stages", boom)
    rc = main(["stages", "--json"])
    cap = capsys.readouterr()
    env = json.loads(cap.out)
    assert rc == 1 and env["error"]["kind"] == "internal" and "kaput" in env["error"]["message"] and "Traceback" in cap.err


def test_publish_refused_is_exit_4_json(sample_take, tmp_path, monkeypatch, capsys):
    from rushes.publish.youtube import PublishError

    out = tmp_path / "o" / "out"
    out.mkdir(parents=True)
    (out / "qa.json").write_text('{"pass": true}')
    (out / "meta.json").write_text('{"snippet": {}}')
    done = {"render": {"status": "done", "at": "2026-01-01T00:00:00Z"}, "qa": {"status": "done", "at": "2026-01-01T00:00:01Z"}}
    (out.parent / "state.json").write_text(json.dumps({"schema": "rushes.state/2", "stages": done}))  # qa after render

    def refuse(*a, **k):
        raise PublishError("no")

    monkeypatch.setattr("rushes.publish.youtube.build_body", refuse)
    rc = main(["publish", str(sample_take), "--out", str(tmp_path / "o"), "--json"])
    env = json.loads(capsys.readouterr().out)
    assert rc == 4 and env["error"]["kind"] == "publish_refused"


def test_doctor_without_ffmpeg_is_127(monkeypatch, capsys):
    from rushes import hardware

    real = hardware.detect

    def no_ffmpeg(*a, **k):
        caps = real(*a, **k)
        caps["tools"] = dict(caps["tools"], ffmpeg=False)
        return caps

    monkeypatch.setattr("rushes.hardware.detect", no_ffmpeg)
    rc = main(["doctor", "--json"])
    env = json.loads(capsys.readouterr().out)
    assert rc == 127 and env["error"]["kind"] == "missing_tool"


def test_deps_outdated_is_exit_3_with_warnings(monkeypatch, capsys):
    rows = [{"id": "x", "status": "outdated", "pinned": "1", "latest": "2"}]
    monkeypatch.setattr("rushes.deps.check", lambda *a, **k: rows)
    rc = main(["deps", "check", "--fail-outdated", "--json"])
    env = json.loads(capsys.readouterr().out)
    assert rc == 3 and env["ok"] is True and env["warnings"] == ["outdated: x"]
