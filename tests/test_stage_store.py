"""Finding 28 (ADR 0020): stage results are shared across the profiles of one take when the stage key matches."""

import json
import os

import pytest

from rushes import stage_store
from rushes.pipeline import Ctx, load_state, run
from rushes.profiles import load


def _events(out):
    return [json.loads(x) for x in (out / "work" / "events.ndjson").read_text().splitlines()]


@pytest.mark.e2e
def test_another_profile_reuses_analyze_and_transcribe(sample_run):
    # the session run kept ingest, analyze and transcribe in the take store next to its run folder
    store = sample_run.take / "_rushes" / ".stages"
    assert {p.name for p in store.iterdir()} >= {"ingest", "analyze", "transcribe"}
    # another profile of the same take (a caption setting differs): a new run folder beside the first
    prof = load("talking-head", hardware="cpu", overrides=["render.width=640", "render.height=360", "captions.max_chars=20"])
    out2 = sample_run.out.parent / "out-other"
    ctx = Ctx(take=sample_run.take, outdir=out2, profile=prof)
    assert run(ctx, stop="cut")
    done = {e["stage"]: e for e in _events(out2) if e["type"] == "done"}
    for s in ("ingest", "analyze", "transcribe"):
        assert done[s]["cache"] == "hit" and done[s]["note"] == "take store", s
    st = load_state(ctx)
    first = load_state(Ctx(take=sample_run.take, outdir=sample_run.out, profile=prof))
    for s in ("ingest", "analyze", "transcribe"):
        assert st["stages"][s]["key"] == first["stages"][s]["key"]
    # the files are recorded as the stage's under that key, so consumers key exactly as in the first folder
    assert st["files"]["work/words.json"]["stage"] == "transcribe"
    assert st["stages"]["cut"]["key"] == first["stages"]["cut"]["key"]
    assert (out2 / "work" / "words.json").read_bytes() == (sample_run.out / "work" / "words.json").read_bytes()


@pytest.mark.e2e
def test_a_changed_key_runs_and_the_store_keeps_three(sample_run, tmp_path):
    prof = load("talking-head", hardware="cpu", overrides=["render.width=640", "render.height=360"])
    ctx = Ctx(take=sample_run.take, outdir=sample_run.out.parent / "o", profile=prof)
    for i in range(4):
        d = stage_store.entry(ctx, "fake", f"k{i}")
        d.mkdir(parents=True)
        (d / stage_store.MANIFEST).write_text("{}")
        import os
        import time

        os.utime(d / stage_store.MANIFEST, (time.time() + i, time.time() + i))
    stage_store._prune(stage_store.root(ctx) / "fake")
    assert sorted(p.name for p in (stage_store.root(ctx) / "fake").iterdir()) == ["k1", "k2", "k3"]
    assert stage_store.restore(ctx, "fake", "k3") is None  # not a well-formed manifest: a miss, never a failure


def _made(ctx, name="analyze", n=2):
    """A stage that wrote n files in the run folder: their run-relative paths."""
    rels = []
    for i in range(n):
        p = ctx.outdir / "work" / f"{name}_{i}.bin"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(bytes([i]) * 4096)
        rels.append(str(p.relative_to(ctx.outdir)))
    return rels


def test_the_store_lives_in_the_take_under_a_reserved_name(ctx_factory, tmp_path):
    """Review: <take>/_rushes/.stages, whatever --out says, and never a name the GUI lists as a profile."""
    from rushes.pipeline import Ctx
    from rushes.serve.guard import safe_name

    ctx = ctx_factory()
    elsewhere = Ctx(take=ctx.take, outdir=tmp_path / "custom" / "out", profile=ctx.profile)
    for c in (ctx, elsewhere):
        assert stage_store.root(c) == ctx.take / "_rushes" / ".stages"
    assert not safe_name(stage_store.root(ctx).name)


def test_concurrent_saves_of_one_key_all_succeed(ctx_factory):
    import threading

    ctx = ctx_factory()
    rels = _made(ctx)
    oks, barrier = [], threading.Barrier(8)

    def save():
        barrier.wait()
        oks.append(stage_store.save(ctx, "analyze", "k1", rels, {"engine": "x"}))

    ts = [threading.Thread(target=save) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert oks == [True] * 8
    assert [p.name for p in (stage_store.root(ctx) / "analyze").iterdir() if not p.name.endswith(".lock")] == ["k1"]
    assert stage_store.restore(ctx, "analyze", "k1") == {"engine": "x"}


def test_a_stored_file_changed_since_is_a_miss(ctx_factory):
    ctx = ctx_factory()
    rels = _made(ctx)
    assert stage_store.save(ctx, "analyze", "k1", rels, {})
    f = stage_store.entry(ctx, "analyze", "k1") / "files" / rels[0]
    f.write_bytes(b"\xff" * 4096)  # same size, other bytes
    assert stage_store.restore(ctx, "analyze", "k1") is None


def _plant(ctx, key, files, record=None, stage="analyze"):
    """A hand-written store entry: manifest naming ``files`` ({path: bytes}), stored under files/."""
    import hashlib

    d = stage_store.entry(ctx, stage, key)
    rows = []
    for rel, data in files.items():
        p = d / "files" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        rows.append({"path": rel, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    man = {"schema": stage_store.SCHEMA, "stage": stage, "key": key, "files": rows, "record": record or {}}
    (d / stage_store.MANIFEST).write_text(json.dumps(man))
    return d


@pytest.mark.parametrize("bad", ["/tmp/escape.txt", "../escape.txt", "work/../../escape.txt", "work/./x", ""])
def test_a_manifest_path_outside_the_run_folder_is_refused(ctx_factory, tmp_path, bad):
    """Review: a planted manifest never makes restore write outside the run folder."""
    ctx = ctx_factory()
    _plant(ctx, "k1", {"work/ok.bin": b"ok"})
    d = stage_store.entry(ctx, "analyze", "k1")
    man = json.loads((d / stage_store.MANIFEST).read_text())
    man["files"].append({"path": bad, "size": 1, "sha256": "0" * 64})
    (d / stage_store.MANIFEST).write_text(json.dumps(man))
    assert stage_store.restore(ctx, "analyze", "k1") is None
    assert not (tmp_path / "escape.txt").exists() and not (ctx.outdir / "work" / "ok.bin").exists()


def test_a_symlink_in_the_store_is_refused(ctx_factory, tmp_path):
    ctx = ctx_factory()
    d = _plant(ctx, "k1", {"work/a.bin": b"secret"})
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"secret")
    (d / "files" / "work" / "a.bin").unlink()
    (d / "files" / "work" / "a.bin").symlink_to(outside)
    assert stage_store.restore(ctx, "analyze", "k1") is None


def test_a_manifest_of_another_stage_is_refused(ctx_factory):
    ctx = ctx_factory()
    _plant(ctx, "k1", {"work/a.bin": b"x"}, stage="transcribe")
    import shutil

    shutil.move(stage_store.entry(ctx, "transcribe", "k1"), stage_store.entry(ctx, "analyze", "k1"))
    assert stage_store.restore(ctx, "analyze", "k1") is None


def test_restore_verifies_what_it_copies_and_commits_nothing_on_a_mismatch(ctx_factory, monkeypatch):
    """Review: the file is hashed as it is copied (one read), so a change after a separate check cannot slip in; a
    mismatch leaves the run folder untouched."""
    ctx = ctx_factory()
    _plant(ctx, "k1", {"work/a.bin": b"a" * 10, "work/b.bin": b"b" * 10})
    real = stage_store.shutil.copyfileobj

    copies = []

    def tamper(src, dst, *a, **k):  # the second file (b.bin) changes between any check and the copy
        copies.append(src)
        if len(copies) == 2:
            dst.write(b"X" * 10)
            return None
        return real(src, dst, *a, **k)

    monkeypatch.setattr(stage_store.shutil, "copyfileobj", tamper)
    assert stage_store.restore(ctx, "analyze", "k1") is None
    assert not (ctx.outdir / "work" / "a.bin").exists() and not (ctx.outdir / "work" / "b.bin").exists()


def test_restore_holds_the_stage_lock_against_a_prune(ctx_factory, monkeypatch):
    ctx = ctx_factory()
    _plant(ctx, "k1", {"work/a.bin": b"a"})
    held = []
    real = stage_store._locked

    def spy(stage_dir):
        held.append(stage_dir)
        return real(stage_dir)

    monkeypatch.setattr(stage_store, "_locked", spy)
    assert stage_store.restore(ctx, "analyze", "k1") == {}
    assert held == [stage_store.root(ctx) / "analyze"]


def test_the_store_imports_no_posix_only_module():
    """Review: fcntl is POSIX only; the store locks through rushes.cache's portable lock."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(stage_store))
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import | ast.ImportFrom) for a in n.names}
    assert "fcntl" not in names and "msvcrt" not in names


@pytest.mark.skipif(os.name != "posix", reason="the descriptor-based commit is POSIX; Windows checks each parent")
def test_a_parent_swapped_for_a_link_after_the_copy_never_receives_a_file(ctx_factory, tmp_path, monkeypatch):
    """Re-review (TOCTOU): a run-folder directory replaced by a link between the checks and the commit does not
    redirect the restore outside the run folder."""
    ctx = ctx_factory()
    _plant(ctx, "k1", {"work/a.bin": b"a"})
    (ctx.outdir / "work").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    real = stage_store._copy_in

    def swap(*a, **k):
        res = real(*a, **k)
        (ctx.outdir / "work").rmdir()
        (ctx.outdir / "work").symlink_to(outside)
        return res

    monkeypatch.setattr(stage_store, "_copy_in", swap)
    assert stage_store.restore(ctx, "analyze", "k1") is None
    assert list(outside.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="O_NOFOLLOW")
def test_a_store_directory_swapped_for_a_link_is_never_read_through(ctx_factory, tmp_path):
    ctx = ctx_factory()
    d = _plant(ctx, "k1", {"work/a.bin": b"secret"})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.bin").write_bytes(b"secret")  # same bytes, same hash: only the path check can refuse it
    import shutil

    shutil.rmtree(d / "files" / "work")
    (d / "files" / "work").symlink_to(outside)
    assert stage_store.restore(ctx, "analyze", "k1") is None
    assert not (ctx.outdir / "work" / "a.bin").exists()


def test_a_failed_commit_rolls_back_every_file_it_moved(ctx_factory, monkeypatch):
    """Re-review: if the second move fails, the first restored file is taken out again and the file it replaced is
    put back, so nothing half-restored is left for the re-run to trust."""
    ctx = ctx_factory()
    _plant(ctx, "k1", {"work/a.bin": b"new-a", "work/b.bin": b"new-b"})
    (ctx.outdir / "work").mkdir(parents=True)
    (ctx.outdir / "work" / "a.bin").write_bytes(b"old-a")
    real = stage_store._move
    calls = []

    def flaky(*a, **k):
        calls.append(a)
        if len(calls) == 3:  # a.bin backed up and moved in; b.bin's move fails
            raise OSError("disk full")
        return real(*a, **k)

    monkeypatch.setattr(stage_store, "_move", flaky)
    assert stage_store.restore(ctx, "analyze", "k1") is None
    assert (ctx.outdir / "work" / "a.bin").read_bytes() == b"old-a"
    assert not (ctx.outdir / "work" / "b.bin").exists()
    assert [p.name for p in ctx.outdir.iterdir() if p.name.startswith(".store-")] == []


def test_a_restored_path_never_collides_with_the_rollback_backups(ctx_factory):
    """Re-review: a manifest file named like a backup (".backup/0") keeps its own verified bytes."""
    ctx = ctx_factory()
    _plant(ctx, "k1", {"work/a.bin": b"new-a", ".backup/0": b"verified"})
    (ctx.outdir / "work").mkdir(parents=True)
    (ctx.outdir / "work" / "a.bin").write_bytes(b"old-a")
    assert stage_store.restore(ctx, "analyze", "k1") == {}
    assert (ctx.outdir / ".backup" / "0").read_bytes() == b"verified"
    assert (ctx.outdir / "work" / "a.bin").read_bytes() == b"new-a"


@pytest.mark.skipif(os.name != "posix", reason="O_NOFOLLOW")
@pytest.mark.parametrize("swap", ["files", "key", "stage"])
def test_a_store_folder_swapped_for_a_link_after_the_check_is_never_followed(ctx_factory, tmp_path, monkeypatch, swap):
    """Re-review: the store's own folders (files/, the key, the stage) are walked without following links too, from
    the take folder down, so a swap after any check cannot point the restore at another tree."""
    import shutil

    ctx = ctx_factory()
    d = _plant(ctx, "k1", {"work/a.bin": b"x"})
    target = {"files": d / "files", "key": d, "stage": d.parent}[swap]
    elsewhere = tmp_path / "elsewhere"
    shutil.copytree(target, elsewhere, symlinks=True)
    real = stage_store._safe_rel

    def swapped(rel):  # after the manifest is read, before any store folder is opened
        if not target.is_symlink():
            shutil.rmtree(target)
            target.symlink_to(elsewhere)
        return real(rel)

    monkeypatch.setattr(stage_store, "_safe_rel", swapped)
    assert stage_store.restore(ctx, "analyze", "k1") is None
    assert not (ctx.outdir / "work" / "a.bin").exists()
