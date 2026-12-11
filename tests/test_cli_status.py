"""`rushes status` on a missing take folder fails like `rushes run` does (issue #15)."""

import json

from rushes.cli import main


def test_status_missing_folder_exits_2(tmp_path, capsys):
    missing = tmp_path / "nope"
    rc = main(["status", str(missing)])
    assert rc == 2
    err = capsys.readouterr().err
    assert f"take folder not found: {missing}" in err  # human mode prints the message only, like `run`


def test_status_missing_folder_json_envelope(tmp_path, capsys):
    missing = tmp_path / "nope"
    rc = main(["status", str(missing), "--json"])
    assert rc == 2
    env = json.loads(capsys.readouterr().out)
    assert env["ok"] is False
    assert env["error"]["kind"] == "usage"
    assert f"take folder not found: {missing}" in env["error"]["message"]
    assert env["error"]["fix"] == "pass the folder that holds the take's video file"


def test_status_existing_empty_folder_still_ok(tmp_path, capsys):
    take = tmp_path / "take"
    take.mkdir()
    rc = main(["status", str(take)])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.strip()  # the empty table, one row per stage
    assert "-" in out

    rc = main(["status", str(take), "--json"])
    assert rc == 0
    env = json.loads(capsys.readouterr().out)
    assert env["ok"] is True and env["error"] is None
