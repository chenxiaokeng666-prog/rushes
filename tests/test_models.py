"""Hashed model downloads (`rushes models list|fetch|path`): network only in `fetch`, verified, atomic."""

import hashlib
import http.server
import json
import socket
import threading
import urllib.parse
from pathlib import Path

import pytest

from rushes import models
from rushes.cli import main
from rushes.contract import EXIT, RushesError
from rushes.engines.ports import is_permissive

from .conftest import has_ffmpeg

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
    threading.Thread(target=srv.serve_forever, daemon=True).start()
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
@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_run_never_downloads(sample_take, tmp_path, monkeypatch):
    """No in-process connection or DNS lookup during a run (attempts are recorded, so a swallowed error cannot hide one).

    Subprocesses (ffmpeg and friends) are not covered by this patch.
    """
    attempts: list[str] = []

    def record(name):
        def refuse(*a, **k):
            attempts.append(f"{name}{a[1:2] if name == 'connect' else a[:1]}")
            raise OSError("network blocked by test")

        return refuse

    monkeypatch.setattr(socket.socket, "connect", record("connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", record("connect_ex"))
    monkeypatch.setattr(socket, "create_connection", record("create_connection"))
    monkeypatch.setattr(socket, "getaddrinfo", record("getaddrinfo"))
    rc = main(
        [
            "run", str(sample_take), "--profile", "talking-head", "--hardware", "cpu", "--out", str(tmp_path / "out"),
            "--set", "render.width=640", "--set", "render.height=360", "--json",
        ]
    )  # fmt: skip
    assert rc == 0
    assert attempts == []
