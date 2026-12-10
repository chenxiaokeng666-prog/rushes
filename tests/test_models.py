"""Hashed model downloads (`rushes models list|fetch|path`): network only in `fetch`, verified, atomic."""

import hashlib
import http.server
import json
import threading
import urllib.parse
from pathlib import Path

import pytest

from rushes import models
from rushes.cli import main
from rushes.contract import EXIT, RushesError
from rushes.engines.ports import is_permissive

BLOB = b"rushes test weights " * 1000


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "www"
    root.mkdir()
    (root / "w.bin").write_bytes(BLOB)

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(root), **k)

        def do_GET(self):
            if self.path.startswith("/redir/"):
                self.send_response(302)
                self.send_header("Location", urllib.parse.unquote(self.path[len("/redir/") :]))
                self.end_headers()
                return
            super().do_GET()

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=lambda: srv.serve_forever(poll_interval=0.02), daemon=True).start()  # fast shutdown
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _reg(url, *, sha=None, size=None, tier="core", **extra):
    f = {"name": "w.bin", "url": f"{url}/w.bin", "sha256": sha or hashlib.sha256(BLOB).hexdigest(), "size": size or len(BLOB)}
    return [{"id": "toy", "name": "Toy", "licence": "MIT", "tier": tier, "files": [f], **extra}]


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("RUSHES_MODELS", str(tmp_path / "models"))
    return tmp_path / "models"


def test_fetch_verifies_hash(server, store):
    bad = _reg(server, sha="0" * 64)
    with pytest.raises(RushesError) as e:
        models.fetch("toy", registry=bad)
    assert e.value.kind == "stage_failed" and "sha256" in e.value.message
    assert not list(store.rglob("*.bin")) and not [p for p in store.rglob("*") if p.is_file()], "nothing stored"
    with pytest.raises(RushesError):
        models.model_path("toy", registry=bad)
    # a wrong size is refused the same way
    with pytest.raises(RushesError):
        models.fetch("toy", registry=_reg(server, size=len(BLOB) + 1))
    assert not [p for p in store.rglob("*") if p.is_file()]


def test_fetch_stores_verified_file_and_is_idempotent(server, store):
    reg = _reg(server)
    p = models.fetch("toy", registry=reg)
    assert p == models.model_path("toy", registry=reg) and p.read_bytes() == BLOB
    assert p.parent == store / "toy"
    p.write_bytes(b"x")  # damaged on disk: path no longer trusts it, fetch repairs it
    with pytest.raises(RushesError):
        models.model_path("toy", registry=reg)
    assert models.fetch("toy", registry=reg).read_bytes() == BLOB


def test_model_path_missing_has_fix():
    with pytest.raises(RushesError) as e:
        models.model_path("toy", registry=_reg("http://127.0.0.1:9"))
    assert e.value.kind == "missing_tool" and e.value.fix == "rushes models fetch toy"


def test_plugin_model_needs_accept(server, store):
    reg = _reg(server, tier="plugin", licence="CC-BY-NC-4.0")
    with pytest.raises(RushesError) as e:
        models.fetch("toy", registry=reg)
    assert e.value.kind == "licence_blocked" and "--accept-licence" in e.value.fix
    assert not store.exists() or not [p for p in store.rglob("*") if p.is_file()]
    assert models.fetch("toy", accept_licence=True, registry=reg).is_file()


@pytest.mark.parametrize("target", ["file:///etc/hostname", "ftp://example.invalid/w.bin", "http://example.invalid/w.bin"])
def test_redirect_to_disallowed_scheme_is_refused(server, store, target):
    reg = _reg(server)
    reg[0]["files"][0]["url"] = f"{server}/redir/{urllib.parse.quote(target, safe='')}"
    with pytest.raises(RushesError) as e:
        models.fetch("toy", registry=reg)
    # urllib itself refuses file:// redirects (stage_failed); ours refuses ftp:// and plain http (usage)
    assert e.value.kind in {"usage", "stage_failed"}
    assert not [p for p in store.rglob("*") if p.is_file()]


def test_redirect_to_loopback_http_is_followed(server):
    reg = _reg(server)
    reg[0]["files"][0]["url"] = f"{server}/redir/{urllib.parse.quote(server + '/w.bin', safe='')}"
    assert models.fetch("toy", registry=reg).read_bytes() == BLOB


def test_oversize_stream_stops_early_and_stores_nothing(server, store):
    with pytest.raises(RushesError) as e:
        models.fetch("toy", registry=_reg(server, size=10))
    assert "more than" in e.value.message
    assert not [p for p in store.rglob("*") if p.is_file()]


def test_model_path_requires_the_verified_stamp(server):
    reg = _reg(server)
    p = models.fetch("toy", registry=reg)
    assert (p.parent / "w.bin.sha256").read_text().strip() == reg[0]["files"][0]["sha256"]
    (p.parent / "w.bin.sha256").unlink()  # a same-size file nobody verified
    with pytest.raises(RushesError) as e:
        models.model_path("toy", registry=reg)
    assert e.value.kind == "missing_tool"
    models.fetch("toy", registry=reg)  # re-verifies and restamps
    assert models.model_path("toy", registry=reg) == p


def test_unavailable_entry_and_vanished_upstream(server):
    with pytest.raises(RushesError) as e:
        models.fetch("toy", registry=_reg(server, unavailable=True))
    assert e.value.kind == "engine_unavailable"
    gone = _reg(server)
    gone[0]["files"][0]["url"] = f"{server}/nope.bin"
    with pytest.raises(RushesError) as e:
        models.fetch("toy", registry=gone)
    assert e.value.kind == "engine_unavailable"


def test_unknown_model_is_usage_error():
    with pytest.raises(RushesError) as e:
        models.fetch("nope", registry=[])
    assert e.value.kind == "usage"


def test_real_registry_entries_are_pinned():
    reg = models.load()
    ids = {m["id"] for m in reg}
    assert {"yunet", "birefnet-portrait", "mediapipe-selfie-multiclass", "video-depth-anything-small"} <= ids
    for m in reg:
        assert m["tier"] in {"core", "plugin"} and m["licence"]
        for f in m["files"]:
            assert len(f["sha256"]) == 64 and f["size"] > 0 and f["url"].startswith("https://")
        if m["tier"] == "core":
            assert is_permissive(m["licence"]), m["id"]
    assert "u2net" not in ids and not any("bria" in i for i in ids)


def test_cli_list_path_fetch(server, store, monkeypatch, capsys):
    monkeypatch.setattr(models, "load", lambda path=None: _reg(server))
    assert main(["models", "list", "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert env["data"][0]["id"] == "toy" and env["data"][0]["status"] == "missing"
    assert main(["models", "path", "toy", "--json"]) == EXIT["missing_tool"]
    assert json.loads(capsys.readouterr().out)["error"]["fix"] == "rushes models fetch toy"
    assert main(["models", "fetch", "toy", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)["data"]["path"]
    assert Path(got).read_bytes() == BLOB
    assert main(["models", "path", "toy"]) == 0
    assert capsys.readouterr().out.strip() == got


@pytest.mark.e2e
def test_run_never_downloads(sample_run):
    """No in-process connection or DNS lookup during the session's sample-take run, with an empty model store
    (attempts are recorded, so a swallowed error cannot hide one; see conftest ``_build_sample_run``).

    Subprocesses (ffmpeg and friends) are not covered by this patch.
    """
    assert sample_run.rc == 0
    assert sample_run.network == []


# ---------------------------------------------------------------------------------------------- the core set (CI2)
def _core_reg(url, **extra):
    reg = _reg(url, core_set=True, **extra)
    big = {"name": "big.bin", "url": f"{url}/missing-big.bin", "sha256": "1" * 64, "size": 10}
    reg.append({"id": "big", "name": "Big", "licence": "MIT", "tier": "core", "files": [big]})  # not in the core set
    return reg


def test_core_ids_are_the_flagged_permissive_entries(server):
    reg = _core_reg(server)
    reg.append({**reg[0], "id": "nc", "tier": "plugin", "licence": "CC-BY-NC-4.0"})  # flagged but not permissive
    assert models.core_ids(reg) == ["toy"]
    assert models.missing_core(reg) == ["toy"]


def test_real_core_set_is_permissive_and_under_420_mb():
    reg = models.load()
    core = models.core_ids(reg)
    assert {"yunet", "mediapipe-face-detector"} <= set(core)
    by_id = {m["id"]: m for m in reg}
    assert all(by_id[i]["tier"] == "core" and is_permissive(by_id[i]["licence"]) for i in core)
    assert sum(f["size"] for i in core for f in by_id[i]["files"]) < 420e6  # 21 MB + the 378 MB filler aligner


def test_fetch_reports_progress(server):
    seen = []
    models.fetch("toy", registry=_reg(server), progress=lambda mid, name, done, total: seen.append((mid, name, done, total)))
    assert seen and seen[-1] == ("toy", "w.bin", len(BLOB), len(BLOB))
    assert all(a[2] <= b[2] for a, b in zip(seen, seen[1:]))


def test_cli_fetch_core_fetches_only_the_core_set_with_progress(server, store, monkeypatch, capsys):
    monkeypatch.setattr(models, "load", lambda path=None: _core_reg(server))
    assert main(["models", "fetch", "--core", "--json"]) == 0
    cap = capsys.readouterr()
    env = json.loads(cap.out)
    assert [r["id"] for r in env["data"]["fetched"]] == ["toy"] and env["data"]["missing"] == []
    assert "toy" in cap.err and "100%" in cap.err
    assert models.model_path("toy", registry=_core_reg(server)).read_bytes() == BLOB
    assert not (store / "big").exists()
    assert main(["models", "fetch", "--core"]) == 0  # again: nothing to do
    assert "core models: all fetched" in capsys.readouterr().out


def test_cli_fetch_core_verifies_checksums(server, store, monkeypatch, capsys):
    monkeypatch.setattr(models, "load", lambda path=None: _bad_core(server))
    assert main(["models", "fetch", "--core", "--json"]) == EXIT["stage_failed"]
    assert "sha256" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert not [p for p in store.rglob("*") if p.is_file()]


def _bad_core(url):
    reg = _core_reg(url)
    reg[0]["files"][0]["sha256"] = "0" * 64
    return reg


def test_cli_fetch_needs_an_id_or_core(capsys):
    assert main(["models", "fetch", "--json"]) == EXIT["usage"]
    assert "--core" in json.loads(capsys.readouterr().out)["error"]["fix"]


def test_doctor_names_the_core_fetch_command(server, monkeypatch, capsys):
    from rushes import hardware

    caps = {"os": "Linux", "machine": "x86_64", "cpu_count": 4, "gpus": {}, "vulkan": False, "vaapi_device": None}
    caps |= {"ffmpeg": {"present": True, "working_encoders": {}}, "onnxruntime_providers": [], "tools": {"ffmpeg": "/x"}}
    caps |= {"python": {}, "node": ""}
    monkeypatch.setattr(hardware, "detect", lambda probe_encoders=True: caps)
    monkeypatch.setattr(models, "load", lambda path=None: _core_reg(server))
    main(["doctor", "--json"])
    env = json.loads(capsys.readouterr().out)
    assert env["data"]["core_models"] == {"missing": ["toy"], "fix": "rushes models fetch --core"}
    assert any("rushes models fetch --core" in w for w in env["warnings"])
    monkeypatch.setattr(hardware, "detect", lambda probe_encoders=True: dict(caps, ffmpeg={"present": False}))
    main(["doctor"])
    assert "core models missing (toy): rushes models fetch --core" in capsys.readouterr().out
    models.fetch("toy", registry=_core_reg(server))
    monkeypatch.setattr(hardware, "detect", lambda probe_encoders=True: caps)
    main(["doctor", "--json"])
    assert json.loads(capsys.readouterr().out)["data"]["core_models"]["missing"] == []


def test_doctor_reports_filler_alignment_readiness(server, monkeypatch, capsys):
    from rushes import align, hardware

    caps = {"os": "Linux", "machine": "x86_64", "cpu_count": 4, "gpus": {}, "vulkan": False, "vaapi_device": None}
    caps |= {"ffmpeg": {"present": True, "working_encoders": {}}, "onnxruntime_providers": [], "tools": {"ffmpeg": "/x"}}
    caps |= {"python": {}, "node": ""}
    monkeypatch.setattr(hardware, "detect", lambda probe_encoders=True: caps)
    monkeypatch.setattr(align, "have_onnxruntime", lambda: False)
    main(["doctor", "--json"])
    env = json.loads(capsys.readouterr().out)
    fa = env["data"]["filler_alignment"]
    assert fa["ready"] is False and fa["model"] == align.MODEL_ID and "onnxruntime" in fa["problem"]
    assert fa["fix"] == 'pip install "rushes[align]" && rushes models fetch --core'
    assert any("filler cuts" in w and fa["fix"] in w for w in env["warnings"])  # talking-head removes fillers
    monkeypatch.setattr(hardware, "detect", lambda probe_encoders=True: dict(caps, ffmpeg={"present": False}))
    main(["doctor"])
    assert "filler cuts (word alignment): not ready" in capsys.readouterr().out
    monkeypatch.setattr(hardware, "detect", lambda probe_encoders=True: caps)
    monkeypatch.setattr(align, "readiness", lambda registry=None: None)
    main(["doctor", "--json"])
    env = json.loads(capsys.readouterr().out)
    assert env["data"]["filler_alignment"] == {"ready": True, "model": align.MODEL_ID, "problem": None, "fix": None}
    assert not any("filler cuts" in w for w in env["warnings"])
    monkeypatch.setattr(hardware, "detect", lambda probe_encoders=True: dict(caps, ffmpeg={"present": False}))
    main(["doctor"])
    assert "filler cuts (word alignment): ready" in capsys.readouterr().out


def test_doctor_on_another_language_says_so_without_a_warning(tmp_path, monkeypatch):
    from rushes import align
    from rushes.cli import _filler_alignment
    from rushes.profiles import Profile

    monkeypatch.setattr(align, "have_onnxruntime", lambda: False)
    prof = Profile(name="t", path=tmp_path / "t.toml", values={"transcribe.language": "de", "cut.fillers": "remove"})
    data, warn = _filler_alignment(prof)
    assert data["ready"] is False and "'de'" in data["problem"] and 'cut.fillers = "keep"' in data["fix"]
    assert warn == []


# ---------------------------------------------------------------------------------------------- a run that degrades
def _run_ctx(ctx_factory, **values):
    import io

    from rushes.events import Events

    ctx = ctx_factory(**values)
    sink = io.StringIO()
    ctx.events = Events(sinks=[sink], throttle_s=0.0, work_file=False)
    ctx.events.start_run(ctx.outdir, ["analyze"], take="take", profile="t")
    ctx.events.stage_start("analyze")
    ctx.stage = "analyze"
    return ctx, sink


def _evs(sink):
    return [json.loads(x) for x in sink.getvalue().splitlines() if x.strip()]


def test_degraded_warns_once_per_run_with_a_notice_event(server, ctx_factory, monkeypatch):
    monkeypatch.setattr(models, "load", lambda path=None: _core_reg(server))
    logs: list[str] = []
    monkeypatch.setattr(models, "log", logs.append)
    ctx, sink = _run_ctx(ctx_factory)
    assert models.degraded(ctx, ["toy"], "analyze: no face engine, face tracks stay empty") is False
    assert models.degraded(ctx, ["toy"], "analyze: no face engine, face tracks stay empty") is False
    warn = [x for x in logs if x.startswith("WARNING")]
    assert len(warn) == 1 and "rushes models fetch --core" in warn[0] and "toy" in warn[0]
    (n,) = [e for e in _evs(sink) if e["type"] == "notice"]
    assert n["kind"] == "warning" and n["fix"] == "rushes models fetch --core" and n["stage"] == "analyze"
    assert "toy" in n["message"] and n["models"] == ["toy"]
    assert not [p for p in models.models_dir().rglob("*") if p.is_file()]  # offline: nothing fetched


def test_degraded_names_the_model_when_it_is_outside_the_core_set(server, ctx_factory, monkeypatch):
    reg = _core_reg(server)
    reg[1]["files"][0] = dict(reg[0]["files"][0])  # "big" served (the same toy file)
    monkeypatch.setattr(models, "load", lambda path=None: reg)
    ctx, sink = _run_ctx(ctx_factory)
    assert models.degraded(ctx, ["big"], "thumbnails: no subject cut-out") is False
    (n,) = [e for e in _evs(sink) if e["type"] == "notice"]
    assert n["fix"] == "rushes models fetch big"


def test_auto_fetch_core_fetches_on_first_need_with_progress(server, ctx_factory, monkeypatch):
    monkeypatch.setattr(models, "load", lambda path=None: _core_reg(server))
    ctx, sink = _run_ctx(ctx_factory, **{"models.auto_fetch_core": True})
    assert models.degraded(ctx, ["toy"], "analyze: no face engine") is True
    assert models.model_path("toy", registry=_core_reg(server)).read_bytes() == BLOB
    evs = _evs(sink)
    assert not [e for e in evs if e["type"] == "notice"]
    msgs = [e.get("message") or "" for e in evs if e["type"] == "progress"]
    assert any("fetching toy" in m for m in msgs)


def test_auto_fetch_failure_degrades_with_the_notice(server, ctx_factory, monkeypatch):
    monkeypatch.setattr(models, "load", lambda path=None: _bad_core(server))
    ctx, sink = _run_ctx(ctx_factory, **{"models.auto_fetch_core": True})
    assert models.degraded(ctx, ["toy"], "analyze: no face engine") is False
    (n,) = [e for e in _evs(sink) if e["type"] == "notice"]
    assert "sha256" in n["message"] and n["fix"] == "rushes models fetch --core"


def test_auto_fetch_core_key_is_in_the_schema_and_off_by_default():
    from rushes.profiles import load

    assert load("talking-head").get("models.auto_fetch_core") is False


def test_cli_fetch_core_with_an_id_is_a_usage_error(capsys):
    assert main(["models", "fetch", "yunet", "--core", "--json"]) == EXIT["usage"]
    assert "--core" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_a_failed_auto_fetch_is_not_retried_in_the_same_run(server, ctx_factory, monkeypatch):
    """Review round 1: no network, many thumbnail candidates: one fetch attempt per model per run, not one each."""
    monkeypatch.setattr(models, "load", lambda path=None: _core_reg(server))
    tries: list[str] = []

    def offline(mid, **k):
        tries.append(mid)
        raise RushesError("stage_failed", f"{mid}: download failed: offline", fix="check the network")

    monkeypatch.setattr(models, "fetch", offline)
    ctx, sink = _run_ctx(ctx_factory, **{"models.auto_fetch_core": True})
    for _ in range(4):
        assert models.degraded(ctx, ["toy"], "thumbnails: no subject cut-out") is False
    assert tries == ["toy"]
    assert len([e for e in _evs(sink) if e["type"] == "notice"]) == 1
