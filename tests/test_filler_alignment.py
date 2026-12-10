"""Filler cuts on a fresh install (findings #34/#37): the CTC aligner is a core model, and a run that cannot align says
so loudly (a ``notice`` event with the exact fix) or fetches it (``models.auto_fetch_core``). Never a silent skip."""

from __future__ import annotations

import io
import json

import pytest

from rushes import align, models
from rushes.models import CORE_CMD

TRIMS = {"transcribe.language": "en", "transcribe.align": "auto", "cut.fillers": "remove"}
PIP = 'pip install "rushes[align]"'


def _run_ctx(ctx_factory, stage="transcribe", **values):
    from rushes.events import Events

    ctx = ctx_factory(**values)
    sink = io.StringIO()
    ctx.events = Events(sinks=[sink], throttle_s=0.0, work_file=False)
    ctx.events.start_run(ctx.outdir, [stage], take="take", profile="t")
    ctx.events.stage_start(stage)
    ctx.stage = stage
    return ctx, sink


def _notices(sink):
    return [e for e in (json.loads(x) for x in sink.getvalue().splitlines() if x.strip()) if e["type"] == "notice"]


@pytest.fixture
def ort(monkeypatch):
    """onnxruntime present (True) or missing (False), whatever this test machine has installed."""

    def set_(have: bool) -> None:
        monkeypatch.setattr(align, "have_onnxruntime", lambda: have)

    return set_


@pytest.fixture
def fetched(monkeypatch):
    """The aligner model counts as fetched once ``state["on"]`` is True (no file, no network)."""
    state = {"on": False}
    real = models.status
    monkeypatch.setattr(models, "status", lambda m: "fetched" if m["id"] == align.MODEL_ID and state["on"] else real(m))
    return state


# ---------------------------------------------------------------------------------------------- the core set
def test_aligner_is_in_the_core_set():
    reg = models.load()
    assert align.MODEL_ID in models.core_ids(reg)
    assert models.fix_for([align.MODEL_ID], reg) == CORE_CMD


# ---------------------------------------------------------------------------------------------- readiness
def test_readiness_names_the_exact_fix(ort, fetched):
    ort(True)
    assert align.readiness("en") == ("model not fetched", CORE_CMD)
    fetched["on"] = True
    assert align.readiness("en") is None
    ort(False)
    problem, fix = align.readiness("en")
    assert "onnxruntime" in problem and fix == PIP
    fetched["on"] = False
    assert align.readiness("en")[1] == f"{PIP} && {CORE_CMD}"  # both missing: one line fixes both
    problem, fix = align.readiness("fi")
    assert problem.startswith("no alignment model for language 'fi'") and "transcript.json" in fix


# ---------------------------------------------------------------------------------------------- transcribe
def test_missing_model_warns_with_a_notice(ctx_factory, ort, fetched):
    from rushes.stages.transcribe import align_mode

    ort(True)
    ctx, sink = _run_ctx(ctx_factory, **TRIMS)
    mode, why = align_mode(ctx, "whisper.cpp")
    assert mode == "none" and "not fetched" in why
    (n,) = _notices(sink)
    assert n["kind"] == "warning" and n["stage"] == "transcribe" and n["fix"] == CORE_CMD
    assert n["models"] == [align.MODEL_ID] and "filler" in n["message"]


def test_missing_model_is_fetched_with_auto_fetch_core(ctx_factory, ort, fetched, monkeypatch):
    from rushes.stages.transcribe import align_mode

    ort(True)
    got: list[str] = []

    def fake_fetch(mid, **k):
        got.append(mid)
        fetched["on"] = True

    monkeypatch.setattr(models, "fetch", fake_fetch)
    ctx, sink = _run_ctx(ctx_factory, **TRIMS, **{"models.auto_fetch_core": True})
    assert align_mode(ctx, "whisper.cpp") == ("ctc", "ok")
    assert got == [align.MODEL_ID] and not _notices(sink)


def test_missing_onnxruntime_warns_with_a_notice(ctx_factory, ort, fetched):
    from rushes.stages.transcribe import align_mode

    ort(False)
    fetched["on"] = True
    ctx, sink = _run_ctx(ctx_factory, **TRIMS)
    assert align_mode(ctx, "whisper.cpp")[0] == "none"
    assert align_mode(ctx, "whisper.cpp")[0] == "none"  # asked twice in one run: one notice
    (n,) = _notices(sink)
    assert n["kind"] == "warning" and n["fix"] == PIP and "onnxruntime" in n["message"]


def test_no_notice_when_no_trims_are_wanted(ctx_factory, ort, fetched):
    from rushes.stages.transcribe import align_mode

    ort(False)
    ctx, sink = _run_ctx(ctx_factory, **{**TRIMS, "cut.fillers": "keep"})
    assert align_mode(ctx, "whisper.cpp") == ("none", "not needed")
    assert not _notices(sink)


def test_transcribe_key_follows_aligner_readiness(ctx_factory, ort, fetched):
    """A run that could not align re-runs transcribe once the fix is in (the fix would do nothing otherwise); a run
    that wants no trims, or that aligned, keeps its key."""
    from rushes.stages.transcribe import _key_values

    ort(True)
    ctx = ctx_factory(**TRIMS)
    blocked = _key_values(ctx, dict(TRIMS))
    fetched["on"] = True
    assert _key_values(ctx, dict(TRIMS)) == TRIMS  # ready: the key it always had
    assert blocked != TRIMS
    fetched["on"] = False
    keep = {**TRIMS, "cut.fillers": "keep"}
    assert _key_values(ctx_factory(**keep), dict(keep)) == keep


def test_transcribe_records_what_blocked_the_aligner(ctx_factory, ort, fetched):
    """transcribe.json ``align`` carries the blocker and its fix, so cut can name it without importing the aligner."""
    from rushes.stages.transcribe import _align_record

    ort(True)
    ctx = ctx_factory(**TRIMS)
    rec = _align_record(ctx, "model not fetched")["align"]
    assert rec == {"model": align.MODEL_ID, "problem": "model not fetched", "fix": CORE_CMD}
    assert _align_record(ctx, "ok") == {} and _align_record(ctx, "not needed") == {}
    off = ctx_factory(**{**TRIMS, "transcribe.align": "none"})
    assert _align_record(off, "off")["align"]["fix"] == 'set transcribe.align = "auto"'
