"""Feedback written by the studio (GUI3, #20): `rushes feedback save` / `show`, the per-take `profile` (the captions
band's captions.position) and the checks done before anything is written."""

import json

import pytest

from rushes import feedback as fb
from rushes.artifacts import read_artifact
from rushes.cache import _AT as _OPENAT
from rushes.contract import RushesError
from rushes.profiles import load

from .test_feedback import _cli, _doc, _fixed, _synthetic_run


def test_profile_values_map_to_edits_and_only_safe_keys():
    p, ga = _fixed()
    r = fb.apply(p, _doc(profile={"captions.position": 0.8}), {}, graphics_anchors=ga)
    assert r["edits"]["profile"] == {"captions.position": 0.8}
    assert r["profile_changes"] == {"captions.position": 0.8} and r["changes"][0]["source"] == "profile"
    again = fb.apply(p, _doc(profile={"captions.position": 0.8}), r["edits"], graphics_anchors=ga)
    assert again["edits"] == r["edits"] and again["changes"] == []  # a set operation: twice changes nothing
    for key in ("llm.provider", "render.encoder", "publish.youtube_token", "nope.key"):
        with pytest.raises(RushesError) as e:
            fb.apply(p, _doc(profile={key: 1}), {}, graphics_anchors=ga)
        assert e.value.kind == "usage" and key in e.value.message


def test_save_checks_then_writes_the_take_file(tmp_path):
    take, run, p = _synthetic_run(tmp_path)
    prof = load("talking-head")
    cap, o = p["captions"][0], p["overlays"][0]
    doc = _doc(
        {"id": cap["id"], "action": "change", "rev": cap["rev"], "text": "New words"},
        {"id": o["id"], "action": "change", "params": {"size": 0.3}},
        notes=[{"t": 1.0, "text": "x"}],
        profile={"captions.position": 0.82},
    )
    d = fb.save(take, run, doc, prof)
    assert d["path"] == str(take / "feedback.json")
    assert read_artifact(take / "feedback.json", "feedback") == {**doc, "schema": "rushes.feedback/1"}
    assert fb.read_doc(take)["profile"] == {"captions.position": 0.82}
    assert fb.read_doc(tmp_path / "none") == {"schema": "rushes.feedback/1", "decisions": [], "notes": []}


@pytest.mark.parametrize(
    "bad",
    [
        {"decisions": [{"id": "caption:0123456789", "action": "reject"}]},  # not in the pack the reviewer saw
        {"decisions": [{"id": "OVERLAY", "action": "change", "params": {"engine": "x"}}]},  # not a reviewed key
        {"decisions": [{"id": "CAPTION", "action": "change", "place": "top-left"}]},  # a field captions do not take
        {"decisions": [{"id": "CAPTION", "action": "reject"}, {"id": "CAPTION", "action": "approve"}]},  # twice
        {"profile": {"llm.provider": "openai"}},  # never over the API
        {"profile": {"captions.position": 5}},  # outside the profile schema
        {"profile": {"captions.position": "low"}},
        {"extra": 1},
        {"decisions": [{"id": "MOVE", "action": "change", "params": {"scale": 9}}]},
    ],
)
def test_save_refuses_and_writes_nothing(tmp_path, bad):
    take, run, p = _synthetic_run(tmp_path)
    raw = json.dumps(bad).replace("OVERLAY", p["overlays"][0]["id"]).replace("CAPTION", p["captions"][0]["id"])
    raw = raw.replace("MOVE", "move:0123456789")
    with pytest.raises(RushesError) as e:
        fb.save(take, run, _doc(**json.loads(raw)), load("talking-head"))
    assert e.value.kind == "usage" and e.value.fix
    assert not (take / "feedback.json").exists()


def test_save_without_a_pack_checks_the_shape_only(tmp_path):
    take = tmp_path / "take"
    take.mkdir()
    doc = _doc({"id": "caption:0123456789", "action": "reject"})
    fb.save(take, tmp_path / "norun", doc, load("talking-head"))  # apply checks the ids against a fresh pack later
    assert fb.load(take)["decisions"] == doc["decisions"]


def test_cli_save_and_show(tmp_path, capsys):
    take, run, p = _synthetic_run(tmp_path)
    f = tmp_path / "in.json"
    f.write_text(json.dumps(_doc({"id": p["cuts"][0]["id"], "action": "reject"}, profile={"captions.position": 0.8})))
    rc, env = _cli(capsys, "feedback", "save", str(take), "--out", str(run), "--file", str(f))
    assert rc == 0 and env["command"] == "feedback save" and env["data"]["path"] == str(take / "feedback.json")
    rc, env = _cli(capsys, "feedback", "show", str(take), "--out", str(run))
    assert rc == 0 and env["data"]["profile"] == {"captions.position": 0.8}
    rc, env = _cli(capsys, "feedback", "save", str(take), "--out", str(run))
    assert rc == 2 and "--file" in env["error"]["fix"]
    rc, env = _cli(capsys, "feedback", "apply", str(take), "--out", str(run))
    assert rc == 0 and env["data"]["profile_changes"] == {"captions.position": 0.8}
    assert read_artifact(take / "edits.json", "edits")["profile"] == {"captions.position": 0.8}


def test_feedback_schema_takes_profile_and_move_framing():
    from rushes.artifacts import _check

    _check("feedback", _doc({"id": "move:0123456789", "action": "change", "params": {"scale": 1.2}}, profile={"a.b": 1}), "x")
    _check("edits", {"schema": "rushes.edits/2", "moves": [{"kind": "punch-in", "t": 1.0, "scale": 1.2}]}, "x")
    for bad in (
        {"kind": "punch-in", "t": 1.0},  # neither a veto nor a framing
        {"kind": "punch-in", "t": 1.0, "hide": True, "scale": 1.2},  # both
        {"kind": "punch-in", "t": 1.0, "centre": [0.5, 1.5]},
    ):
        with pytest.raises(RushesError):
            _check("edits", {"schema": "rushes.edits/2", "moves": [bad]}, "x")


def test_cli_save_refuses_an_oversized_file_or_stdin_before_reading_it(tmp_path, capsys, monkeypatch):
    import io

    take, run, _ = _synthetic_run(tmp_path)
    big = tmp_path / "big.json"
    with open(big, "wb") as f:
        f.truncate(fb.MAX_BYTES + 10)
    reads = []
    real = type(big).read_bytes
    monkeypatch.setattr(type(big), "read_bytes", lambda self: reads.append(self) or real(self))
    rc, env = _cli(capsys, "feedback", "save", str(take), "--out", str(run), "--file", str(big))
    assert rc == 2 and "too large" in env["error"]["message"] and not reads

    class Stdin:
        buffer = io.BytesIO(b"{" + b" " * (fb.MAX_BYTES + 10) + b"}")

    monkeypatch.setattr("sys.stdin", Stdin())
    rc, env = _cli(capsys, "feedback", "save", str(take), "--out", str(run), "--file", "-")
    assert rc == 2 and "too large" in env["error"]["message"]
    assert Stdin.buffer.tell() <= fb.MAX_BYTES + 1


def test_edits_json_is_shared_by_every_profile_of_the_take(tmp_path):
    """Apply holds the take's edits lock exclusively; a run of any profile holds it shared. Two applies (two
    profiles, two run folders) cannot interleave, and apply never rewrites edits.json under a running stage."""
    from rushes.cache import EditsLock

    take = tmp_path / "take"
    take.mkdir()
    with EditsLock(take, shared=True), EditsLock(take, shared=True):  # runs of two profiles: fine together
        with pytest.raises(RushesError) as e:
            EditsLock(take, shared=False).__enter__()
        assert e.value.kind == "locked" and "edits.json" in e.value.message
    with EditsLock(take, shared=False):
        with pytest.raises(RushesError):
            EditsLock(take, shared=True).__enter__()
        with pytest.raises(RushesError):
            EditsLock(take, shared=False).__enter__()
    with EditsLock(take, shared=False):
        pass  # released


def test_apply_refuses_while_another_profile_runs_the_take(tmp_path, capsys):
    from rushes.cache import EditsLock

    take, run, p = _synthetic_run(tmp_path)
    (take / "feedback.json").write_text(json.dumps(_doc({"id": p["cuts"][0]["id"], "action": "reject"})))
    with EditsLock(take, shared=True):  # a run of another profile (another run folder)
        rc, env = _cli(capsys, "feedback", "apply", str(take), "--out", str(run))
    assert rc != 0 and env["error"]["kind"] == "locked" and not (take / "edits.json").exists()
    rc, env = _cli(capsys, "feedback", "apply", str(take), "--out", str(run))
    assert rc == 0 and (take / "edits.json").exists()


def test_edits_lock_shared_side_needs_no_shared_os_lock(tmp_path, monkeypatch):
    """Each run holds its own exclusively locked reader file (so it also works where the OS has no shared locks,
    Windows); a reader file left by a dead run does not block apply and is removed."""
    from rushes.cache import EditsLock

    take = tmp_path / "take"
    take.mkdir()
    r = EditsLock(take, shared=True)
    r.__enter__()
    readers = list((take / ".edits.lock.d").iterdir())
    assert len(readers) == 1
    with pytest.raises(RushesError):
        EditsLock(take, shared=False).__enter__()
    r.__exit__(None, None, None)
    assert list((take / ".edits.lock.d").iterdir()) == []
    (take / ".edits.lock.d" / "999999-dead.lock").write_text("")  # a crashed run's file: not locked
    with EditsLock(take, shared=False):
        pass
    # removed where it can be done relative to the checked folder; kept (harmless) without openat (Windows)
    assert [p.name for p in (take / ".edits.lock.d").iterdir()] == ([] if _OPENAT else ["999999-dead.lock"])


def test_edits_lock_without_openat_keeps_stale_readers_and_refuses_links(tmp_path, monkeypatch):
    """The Windows path (no openat), run here by turning it off: a stale reader file never blocks apply and is never
    deleted; a linked reader folder is refused and nothing behind it is touched."""
    import os

    import rushes.cache as C

    monkeypatch.setattr(C, "_AT", False)
    take = tmp_path / "take"
    take.mkdir()
    with C.EditsLock(take, shared=True):
        with pytest.raises(RushesError):
            C.EditsLock(take, shared=False).__enter__()
    (take / ".edits.lock.d" / "1-dead.lock").write_text("")
    with C.EditsLock(take, shared=False):
        pass
    assert [p.name for p in (take / ".edits.lock.d").iterdir()] == ["1-dead.lock"]
    for p in (take / ".edits.lock.d").iterdir():
        p.unlink()
    (take / ".edits.lock.d").rmdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "precious.lock").write_text("keep")
    os.symlink(elsewhere, take / ".edits.lock.d")
    for shared in (False, True):
        with pytest.raises(RushesError) as e:
            C.EditsLock(take, shared=shared).__enter__()
        assert e.value.kind == "locked"
    assert [p.name for p in elsewhere.iterdir()] == ["precious.lock"]


def test_edits_lock_never_follows_a_linked_reader_folder_or_gate(tmp_path):
    """<take>/.edits.lock.d (or .edits.lock) as a link: nothing behind it is opened, locked or deleted, and the lock
    refuses ("locked" would let a swapped folder bypass it; a link is never trusted)."""
    import os

    from rushes.cache import EditsLock

    take = tmp_path / "take"
    take.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "precious.lock").write_text("keep")
    os.symlink(elsewhere, take / ".edits.lock.d")
    for shared in (False, True):
        with pytest.raises(RushesError) as e:
            EditsLock(take, shared=shared).__enter__()
        assert e.value.kind == "locked" and ".edits.lock.d" in e.value.message
    assert (
        sorted(p.name for p in elsewhere.iterdir()) == ["precious.lock"] and (elsewhere / "precious.lock").read_text() == "keep"
    )
    (take / ".edits.lock.d").unlink()
    gate_target = tmp_path / "gate"
    (take / ".edits.lock").unlink()
    os.symlink(gate_target, take / ".edits.lock")
    with pytest.raises(RushesError):
        EditsLock(take, shared=False).__enter__()
    assert not gate_target.exists()


@pytest.mark.skipif(not _OPENAT, reason="needs openat (POSIX); without it stale readers are kept")
def test_edits_lock_reader_files_are_handled_inside_the_checked_folder(tmp_path, monkeypatch):
    """The reader folder is opened once (no link) and every reader file is listed, opened and removed relative to
    that descriptor: swapping the folder for a link afterwards changes nothing."""
    import os

    from rushes.cache import EditsLock

    take = tmp_path / "take"
    take.mkdir()
    d = take / ".edits.lock.d"
    d.mkdir()
    (d / "1-dead.lock").write_text("")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "1-dead.lock").write_text("keep")
    real_listdir = os.listdir

    def swap(path):
        out = real_listdir(path)
        if not isinstance(path, int):
            return out
        os.rename(d, take / ".moved")  # the folder is swapped for a link after it was opened
        os.symlink(elsewhere, d)
        return out

    monkeypatch.setattr("rushes.cache.os.listdir", swap)
    with EditsLock(take, shared=False):
        pass
    assert (elsewhere / "1-dead.lock").read_text() == "keep"
    assert list((take / ".moved").iterdir()) == []  # the stale file went from the folder that was checked
