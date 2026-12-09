import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rushes import cache
from rushes.cache import RunLock, atomic_write, code_fingerprint, rush_hash, stage_key
from rushes.contract import RushesError

keys = st.text(alphabet="abcdefgh.", min_size=1, max_size=6)
values = st.one_of(st.integers(), st.booleans(), st.text(max_size=8), st.lists(st.integers(), max_size=3))


def key(subset, **kw):
    args = dict(
        name="cut", version=1, module="rushes.pipeline", engine_fp="e1", tool_fp="t1", profile_subset=subset, input_fps=["a", "b"]
    )
    args.update(kw)
    return stage_key(**args)


@settings(max_examples=40, deadline=None)
@given(st.dictionaries(keys, values, min_size=1))
def test_stage_key_stable_under_dict_order(subset):
    rev = dict(reversed(list(subset.items())))
    assert key(subset) == key(rev)


@settings(max_examples=40, deadline=None)
@given(st.dictionaries(keys, values, min_size=1), st.data())
def test_stage_key_changes_when_declared_key_changes(subset, data):
    k = data.draw(st.sampled_from(sorted(subset)))
    new = data.draw(values.filter(lambda v: v != subset[k] or type(v) is not type(subset[k])))
    changed = {**subset, k: new}
    if json.dumps(changed, sort_keys=True) == json.dumps(subset, sort_keys=True):
        return
    assert key(subset) != key(changed)


def test_other_declared_inputs_change_key():
    base = key({"a": 1})
    assert key({"a": 1}, name="plan") != base
    assert key({"a": 1}, version=2) != base
    assert key({"a": 1}, engine_fp="e2") != base
    assert key({"a": 1}, tool_fp="t2") != base
    assert key({"a": 1}, tool_fp=None) != base
    assert key({"a": 1}, input_fps=["a", "c"]) != base


def test_undeclared_key_does_not_change_key(sample_take):
    import dataclasses

    from rushes.pipeline import Ctx, cache_key, load_stages
    from rushes.profiles import load

    st_ = load_stages()["captions"]
    p1 = load("base", None, None, None)
    undeclared = next(
        k
        for k, v in p1.values.items()
        if isinstance(v, (int, float)) and not any(k == r or k.startswith(r + ".") for r in st_.reads)
    )
    p2 = dataclasses.replace(p1, values={**p1.values, undeclared: p1.values[undeclared] + 7})
    c1 = Ctx(take=sample_take, outdir=sample_take / "_r", profile=p1)
    c2 = Ctx(take=sample_take, outdir=sample_take / "_r", profile=p2)
    assert cache_key(c1, st_) == cache_key(c2, st_)
    declared = next(k for k, v in p1.values.items() if isinstance(v, (int, float)) and k.startswith("render.width"))
    p3 = dataclasses.replace(p1, values={**p1.values, declared: p1.values[declared] + 1})
    assert cache_key(Ctx(take=sample_take, outdir=sample_take / "_r", profile=p3), st_) != cache_key(c1, st_)


def test_imported_helper_change_changes_key(tmp_path, monkeypatch):
    pkg = tmp_path / "fakepkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "helper.py").write_text("X = 1\n")
    (pkg / "stage.py").write_text("from fakepkg import helper\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    before = code_fingerprint("fakepkg.stage")
    assert code_fingerprint("fakepkg.stage") == before
    (pkg / "helper.py").write_text("X = 2\n")
    assert code_fingerprint("fakepkg.stage") != before


def test_same_size_midfile_change_detected(tmp_path):
    f = tmp_path / "r.mp4"
    n = 5 << 20
    f.write_bytes(b"a" * n)
    memo = tmp_path / "hashes.json"
    h1 = rush_hash(f, memo)
    b = bytearray(f.read_bytes())
    b[n // 2] = ord("b")
    f.write_bytes(bytes(b))
    assert f.stat().st_size == n
    assert rush_hash(f, memo) != h1


def test_rush_hash_memo_hit_skips_read(tmp_path, monkeypatch):
    f = tmp_path / "r.mp4"
    f.write_bytes(b"x" * 1000)
    memo = tmp_path / "sub" / "hashes.json"
    h1 = rush_hash(f, memo)
    assert memo.exists()

    def boom(*a, **k):
        raise AssertionError("file was read")

    monkeypatch.setattr(cache, "_blake_file", boom)
    assert rush_hash(f, memo) == h1


def test_crash_mid_write_leaves_no_output(tmp_path):
    out = tmp_path / "x.json"
    out.write_text("old")
    with pytest.raises(RuntimeError):
        with atomic_write(out) as tmp:
            tmp.write_text("half")
            raise RuntimeError("crash")
    assert out.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"]
    new = tmp_path / "y.json"
    with pytest.raises(RuntimeError):
        with atomic_write(new) as tmp:
            tmp.write_text("half")
            raise RuntimeError("crash")
    assert not new.exists()
    with atomic_write(new) as tmp:
        tmp.write_text("ok")
    assert new.read_text() == "ok"


def test_second_run_on_same_folder_is_locked(sample_take, tmp_path):
    from rushes.pipeline import Ctx, run
    from rushes.profiles import load

    outdir = sample_take / "_rushes" / "base"
    ctx = Ctx(take=sample_take, outdir=outdir, profile=load("base", None, None, None))
    with RunLock(outdir):
        with pytest.raises(RushesError) as e:
            run(ctx, only=["ingest"])
        assert e.value.kind == "locked"
        with pytest.raises(RushesError):
            RunLock(outdir).__enter__()
    with RunLock(outdir):  # released
        pass


def test_old_state_schema_reruns_with_note(sample_take):
    from rushes.pipeline import Ctx, load_state
    from rushes.profiles import load
    from rushes.util import jsave

    outdir = sample_take / "_rushes" / "base"
    jsave(outdir / "state.json", {"take": "x", "stages": {"cut": {"status": "done", "key": "k"}}, "history": []})
    ctx = Ctx(take=sample_take, outdir=outdir, profile=load("base", None, None, None))
    s = load_state(ctx)
    assert s["stages"] == {} and s["schema"] == 2 and s["notes"]
