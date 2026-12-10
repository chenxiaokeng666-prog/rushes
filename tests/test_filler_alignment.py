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
    assert align.readiness() == ("model not fetched", CORE_CMD)
    fetched["on"] = True
    assert align.readiness() is None
    ort(False)
    problem, fix = align.readiness()
    assert "onnxruntime" in problem and fix == PIP
    fetched["on"] = False
    assert align.readiness()[1] == f"{PIP} && {CORE_CMD}"  # both missing: one line fixes both


def test_language_note_offers_a_real_option():
    assert align.language_note("en") is None
    problem, fix = align.language_note("fi")
    assert "'fi'" in problem and 'cut.fillers = "keep"' in fix and "transcribe.align" not in fix


def test_readiness_parses_the_registry_once(monkeypatch, ort):
    """Review: readiness parsed registry.yaml twice per call (about 200 ms); the parse is cached per file version."""
    ort(True)
    models._LOAD_CACHE.clear()
    calls = []
    real = models.yaml.safe_load
    monkeypatch.setattr(models.yaml, "safe_load", lambda t: calls.append(1) or real(t))
    for _ in range(5):
        align.readiness()
    assert len(calls) == 1
    reg = models.load()
    reg[0]["id"] = "changed"  # a caller's change never leaks into the cache
    assert models.load()[0]["id"] != "changed"


# ---------------------------------------------------------------------------------------------- transcribe
def test_missing_model_warns_with_a_notice(ctx_factory, ort, fetched, monkeypatch):
    from rushes.stages.transcribe import align_mode

    ort(True)
    monkeypatch.setattr(models, "fetch", lambda *a, **k: pytest.fail("fetched with models.auto_fetch_core off"))
    ctx, sink = _run_ctx(ctx_factory, **TRIMS)
    mode, why = align_mode(ctx, "whisper.cpp")
    assert mode == "none" and "not fetched" in why
    (n,) = _notices(sink)
    assert n["kind"] == "warning" and n["stage"] == "transcribe" and n["fix"] == CORE_CMD
    assert n["models"] == [align.MODEL_ID] and "filler" in n["message"]


def test_filler_notice_survives_an_earlier_core_model_notice(tmp_path, ort, fetched):
    """Review HIGH: analyze's face-model notice carries the same fix (rushes models fetch --core); the filler notice
    must still appear in the same run, once, and cut must not repeat it."""
    from rushes.events import Events
    from rushes.stages.cut import build_edl
    from rushes.stages.transcribe import align_mode
    from tests.test_trims import make_ctx

    ort(True)
    ctx = make_ctx(tmp_path, timing="asr", **TRIMS)
    sink = io.StringIO()
    ctx.events = Events(sinks=[sink], throttle_s=0.0, work_file=False)
    ctx.events.start_run(ctx.outdir, ["analyze", "transcribe", "cut"], take="take", profile="t")
    for stage in ("analyze", "transcribe", "cut"):
        ctx.events.stage_start(stage)
        ctx.stage = stage
        if stage == "analyze":
            assert models.degraded(ctx, ["yunet"], "analyze: no face engine, face tracks stay empty") is False
        elif stage == "transcribe":
            assert align_mode(ctx, "whisper.cpp")[0] == "none"
        else:
            build_edl(ctx)
    ns = _notices(sink)
    assert [n["stage"] for n in ns] == ["analyze", "transcribe"]
    assert ns[1]["fix"] == CORE_CMD and "filler" in ns[1]["message"]


def test_missing_model_is_fetched_with_auto_fetch_core(ctx_factory, ort, fetched, monkeypatch):
    from rushes.stages.transcribe import _key_values, align_mode

    ort(True)
    got: list[str] = []

    def fake_fetch(mid, **k):
        got.append(mid)
        fetched["on"] = True

    monkeypatch.setattr(models, "fetch", fake_fetch)
    ctx, sink = _run_ctx(ctx_factory, **TRIMS, **{"models.auto_fetch_core": True})
    assert _key_values(ctx, dict(TRIMS)) != TRIMS  # the pre-run key: blocked
    assert align_mode(ctx, "whisper.cpp") == ("ctc", "ok")
    assert got == [align.MODEL_ID] and not _notices(sink)
    assert _key_values(ctx, dict(TRIMS)) == TRIMS  # the post-run key: it aligned


def test_post_run_key_is_what_ran_not_a_mid_run_fetch(ctx_factory, ort, fetched):
    """Review: a model fetched by hand while transcribe runs must not make the stored key say ready."""
    from rushes.stages.transcribe import _key_values, align_mode

    ort(True)
    ctx, _sink = _run_ctx(ctx_factory, **TRIMS)
    assert align_mode(ctx, "whisper.cpp")[0] == "none"
    fetched["on"] = True  # the user fetched it meanwhile
    assert _key_values(ctx, dict(TRIMS)) != TRIMS
    assert _key_values(ctx_factory(**TRIMS), dict(TRIMS)) == TRIMS  # the next run: ready, so transcribe re-runs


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


def test_other_language_is_one_info_notice_and_no_key_change(ctx_factory, ort, fetched):
    """Review: a German take can never align; it must not churn the key or warn to set what is already set."""
    from rushes.stages.transcribe import _key_values, align_mode

    ort(False)
    de = {**TRIMS, "transcribe.language": "de"}
    ctx, sink = _run_ctx(ctx_factory, **de)
    assert _key_values(ctx, dict(de)) == de
    assert align_mode(ctx, "whisper.cpp")[0] == "none"
    assert align_mode(ctx, "whisper.cpp")[0] == "none"
    (n,) = _notices(sink)
    assert n["kind"] == "notice" and "'de'" in n["message"] and 'cut.fillers = "keep"' in n["fix"]
    assert "transcribe.align" not in n["fix"]
    assert _key_values(ctx, dict(de)) == de


def test_transcribe_key_follows_aligner_readiness(ctx_factory, ort, fetched):
    """A run that could not align re-runs transcribe once the fix is in; the key part is one coarse token, so a
    partial fix (onnxruntime but no model) does not change it again. No trims wanted, or aligned: the key as before."""
    from rushes.stages.transcribe import _key_values

    ort(False)
    no_ort = _key_values(ctx_factory(**TRIMS), dict(TRIMS))
    ort(True)
    no_model = _key_values(ctx_factory(**TRIMS), dict(TRIMS))
    assert no_ort == no_model == {**TRIMS, "transcribe.align_blocked": True}
    fetched["on"] = True
    assert _key_values(ctx_factory(**TRIMS), dict(TRIMS)) == TRIMS  # ready: the key it always had
    fetched["on"] = False
    keep = {**TRIMS, "cut.fillers": "keep"}
    assert _key_values(ctx_factory(**keep), dict(keep)) == keep


def test_align_record(ctx_factory, ort, fetched):
    """transcribe.json ``align`` carries the blocker, its fix and whether a re-run then aligns (``rerun``), so cut
    can name it without importing the aligner."""
    from rushes.stages.transcribe import _align_record

    ort(True)
    ctx = ctx_factory(**TRIMS)
    rec = _align_record(ctx, "model not fetched")["align"]
    want = {"missing": [align.MODEL_ID], "problem": "model not fetched", "fix": CORE_CMD, "rerun": True, "level": "warning"}
    assert rec == want
    assert _align_record(ctx, "ok") == {} and _align_record(ctx, "not needed") == {}
    off = _align_record(ctx_factory(**{**TRIMS, "transcribe.align": "none"}), "off")["align"]
    assert off["fix"] == f'set transcribe.align = "auto" and {CORE_CMD}' and off["rerun"] is True  # aligner missing too
    fetched["on"] = True
    off = _align_record(ctx_factory(**{**TRIMS, "transcribe.align": "none"}), "off")["align"]
    assert off["fix"] == 'set transcribe.align = "auto"'
    assert "missing" not in off  # the setting blocks, not a missing model
    de = _align_record(ctx_factory(**{**TRIMS, "transcribe.language": "de"}), "no aligner")["align"]
    assert de["rerun"] is False and de["level"] == "notice" and 'cut.fillers = "keep"' in de["fix"]
    assert "missing" not in de
    fetched["on"] = False
    de_off = _align_record(ctx_factory(**{**TRIMS, "transcribe.language": "de", "transcribe.align": "none"}), "off")
    de_off = de_off["align"]  # review round 3: the language comes first; "auto" would not align a German take either
    assert de_off["level"] == "notice" and de_off["rerun"] is False and "transcribe.align" not in de_off["fix"]
    ort(False)
    fetched["on"] = True
    rec = _align_record(ctx_factory(**TRIMS), "onnxruntime is not installed (the align extra)")["align"]
    assert rec["fix"] == PIP and "missing" not in rec  # only onnxruntime is missing: no model id


def test_transcribe_writes_the_align_record(ctx_factory, ort, fetched):
    from rushes.artifacts import read_artifact
    from rushes.stages import transcribe as tr

    ort(True)
    ctx = ctx_factory(**TRIMS, **{"transcribe.engine": "auto"})
    (ctx.take / "transcript.srt").write_text("1\n00:00:00,500 --> 00:00:02,000\nSo uh we go.\n")
    ctx.w("voice.wav").write_bytes(b"")
    tr.transcribe(ctx)
    rec = read_artifact(ctx.w("transcribe.json"), "transcribe")["align"]
    assert rec["problem"] == "model not fetched" and rec["fix"] == CORE_CMD and rec["rerun"] is True


def test_both_missing_with_auto_fetch_fetches_the_model_then_names_onnxruntime(ctx_factory, ort, fetched, monkeypatch):
    """Review round 3: onnxruntime and the model both missing, models.auto_fetch_core on: the model is still fetched
    (it was never tried because onnxruntime was reported first); the notice then names only onnxruntime."""
    from rushes.stages.transcribe import align_mode

    ort(False)
    got: list[str] = []

    def fake_fetch(mid, **k):
        got.append(mid)
        fetched["on"] = True

    monkeypatch.setattr(models, "fetch", fake_fetch)
    ctx, sink = _run_ctx(ctx_factory, **TRIMS, **{"models.auto_fetch_core": True})
    assert align_mode(ctx, "whisper.cpp")[0] == "none"
    assert got == [align.MODEL_ID]
    (n,) = _notices(sink)
    assert n["fix"] == PIP and "models" not in n  # the model is there now: no model id


def test_both_missing_with_failed_auto_fetch_emits_one_notice(ctx_factory, ort, fetched, monkeypatch):
    """A failed model fetch already explains the degraded run; missing onnxruntime must not emit a second notice."""
    from rushes.pipeline import RushesError
    from rushes.stages.transcribe import align_mode

    ort(False)

    def fail_fetch(mid, **kwargs):
        raise RushesError("stage_failed", f"{mid}: download failed: offline", fix="check the network")

    monkeypatch.setattr(models, "fetch", fail_fetch)
    ctx, sink = _run_ctx(ctx_factory, **TRIMS, **{"models.auto_fetch_core": True})
    assert align_mode(ctx, "whisper.cpp")[0] == "none"
    (n,) = _notices(sink)
    assert n["models"] == [align.MODEL_ID] and "download failed" in n["message"]


def test_notice_lists_the_model_only_when_it_is_missing(ctx_factory, ort, fetched):
    """Review round 3: ``models`` lists missing model ids (event schema); onnxruntime or a language is not one."""
    from rushes.stages.transcribe import align_mode

    ort(False)
    fetched["on"] = True
    ctx, sink = _run_ctx(ctx_factory, **TRIMS)
    align_mode(ctx, "whisper.cpp")
    (n,) = _notices(sink)
    assert "models" not in n
    ctx, sink = _run_ctx(ctx_factory, **{**TRIMS, "transcribe.language": "de"})
    align_mode(ctx, "whisper.cpp")
    (n,) = _notices(sink)
    assert "models" not in n
    ort(True)
    fetched["on"] = False
    ctx, sink = _run_ctx(ctx_factory, **TRIMS)
    align_mode(ctx, "whisper.cpp")
    (n,) = _notices(sink)
    assert n["models"] == [align.MODEL_ID]


def test_run_scoped_markers_do_not_leak_into_the_next_run(ctx_factory, monkeypatch):
    """Review round 3: one Ctx reused for two in-process runs; the second starts with no notices, no failed
    auto-fetch and no align-ran marker from the first (a stale blocked key after the fix)."""
    from rushes import pipeline

    ctx = ctx_factory(**TRIMS)
    seen: list[set[str]] = []

    def fake_run_stage(c, st, force=False, **_):  # lane= (ADR 0020)
        seen.append(set(c.model_notices))
        c.model_notices.update({"align-ran:blocked", "fetch-failed:x", "notice:word-trims-unaligned"})
        return True

    monkeypatch.setattr(pipeline, "run_stage", fake_run_stage)
    for _ in range(2):
        assert pipeline._run(ctx, None, None, False, ["transcribe"]) is True
    assert seen == [set(), set()]


def test_run_scoped_markers_reach_later_stages_under_the_dag(ctx_factory, monkeypatch):
    """ADR 0020: each stage runs on its own view of the run (Ctx.for_stage); the run-scoped markers are one set shared
    by every view, so what transcribe found reaches cut in the same run, and the next run starts with none."""
    import threading

    from rushes import pipeline

    ctx = ctx_factory(**TRIMS)
    seen: dict[str, set[str]] = {}
    lock = threading.Lock()

    def fake_run_stage(c, st, force=False, **_):
        with lock:
            seen.setdefault(st.name, set()).update(c.model_notices)
        if st.name == "transcribe":
            c.model_notices.add("notice:word-trims-unaligned")
        assert c is not ctx  # a per-stage view
        return True

    monkeypatch.setattr(pipeline, "run_stage", fake_run_stage)
    monkeypatch.setattr(pipeline, "placement", lambda c, st: __import__("rushes.sched").sched.Placement("cpu", 0.1))
    assert pipeline._run(ctx, None, None, False, ["transcribe", "cut"]) is True
    assert seen["transcribe"] == set() and "notice:word-trims-unaligned" in seen["cut"]
    assert "notice:word-trims-unaligned" in ctx.model_notices
    seen.clear()
    assert pipeline._run(ctx, None, None, False, ["transcribe"]) is True
    assert seen["transcribe"] == set()
