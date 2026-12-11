"""atomic_write retries a replace that Windows refuses while a reader has the target open."""

from __future__ import annotations

import os

import pytest

from rushes import cache


def _flaky_replace(fails: int):
    real = os.replace
    calls = {"n": 0}

    def replace(src, dst):
        calls["n"] += 1
        if calls["n"] <= fails:
            raise PermissionError(5, "Access is denied")
        real(src, dst)

    return replace, calls


def test_windows_retries_until_the_reader_lets_go(tmp_path, monkeypatch):
    replace, calls = _flaky_replace(3)
    monkeypatch.setattr(cache.sys, "platform", "win32")
    monkeypatch.setattr(cache.os, "replace", replace)
    monkeypatch.setattr(cache.time, "sleep", lambda s: None)
    target = tmp_path / "state.json"
    target.write_text("old")
    with cache.atomic_write(target) as tmp:
        tmp.write_text("new")
    assert target.read_text() == "new" and calls["n"] == 4
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_windows_gives_up_and_cleans_up(tmp_path, monkeypatch):
    replace, calls = _flaky_replace(100)
    monkeypatch.setattr(cache.sys, "platform", "win32")
    monkeypatch.setattr(cache.os, "replace", replace)
    monkeypatch.setattr(cache.time, "sleep", lambda s: None)
    target = tmp_path / "state.json"
    target.write_text("old")
    with pytest.raises(PermissionError), cache.atomic_write(target) as tmp:
        tmp.write_text("new")
    assert target.read_text() == "old" and calls["n"] == 12
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_other_platforms_do_not_retry(tmp_path, monkeypatch):
    replace, calls = _flaky_replace(1)
    monkeypatch.setattr(cache.sys, "platform", "linux")
    monkeypatch.setattr(cache.os, "replace", replace)
    target = tmp_path / "state.json"
    with pytest.raises(PermissionError), cache.atomic_write(target) as tmp:
        tmp.write_text("new")
    assert calls["n"] == 1
