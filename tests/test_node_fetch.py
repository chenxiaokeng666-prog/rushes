"""A private, pinned Node for HyperFrames when the system Node is missing or too old (clean-install finding 32).

Every download here comes from a local fake server; real Node is never fetched."""

from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import re
import tarfile
import threading
from pathlib import Path

import pytest

from rushes import hardware, tools
from rushes.cli import main
from rushes.contract import EXIT, RushesError

from .test_hardware import CPU_ONLY

PLATFORMS = ("linux-x64", "linux-arm64", "darwin-x64", "darwin-arm64", "win-x64")
VERSION = tools.node_pin()["version"]
posix_only = pytest.mark.skipif(os.name == "nt", reason="shell-script stand-ins for node")


def _script(version: str) -> bytes:
    return f"#!/bin/sh\necho {version}\n".encode()


def _tarball(version: str, *, evil: bool = False) -> bytes:
    """A stand-in for node-<v>-<platform>.tar.xz: bin/node (a script printing the version) and an npm symlink."""
    buf = io.BytesIO()
    top = f"node-{version}-test"
    with tarfile.open(fileobj=buf, mode="w:xz") as tf:

        def add(name: str, data: bytes, mode: int = 0o644) -> None:
            ti = tarfile.TarInfo(f"{top}/{name}" if not name.startswith("/") and not name.startswith("..") else name)
            ti.size, ti.mode = len(data), mode
            tf.addfile(ti, io.BytesIO(data))

        add("bin/node", _script(version), 0o755)
        add("lib/node_modules/npm/bin/npm-cli.js", b"// npm\n", 0o755)
        link = tarfile.TarInfo(f"{top}/bin/npm")
        link.type, link.linkname = tarfile.SYMTYPE, "../lib/node_modules/npm/bin/npm-cli.js"
        tf.addfile(link)
        if evil:
            add("../escaped.txt", b"outside")
    return buf.getvalue()


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "www"
    root.mkdir()
    hits: list[str] = []

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(root), **k)

        def do_GET(self):
            hits.append(self.path)
            super().do_GET()

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    srv.root, srv.base, srv.hits = root, f"http://127.0.0.1:{srv.server_address[1]}", hits
    yield srv
    srv.shutdown()
    srv.server_close()


def _pin(server, data: bytes, plat: str, *, sha: str | None = None, name: str = "node.tar.xz") -> dict:
    (server.root / name).write_bytes(data)
    digest = sha or hashlib.sha256(data).hexdigest()
    return {"version": VERSION, "files": {plat: {"url": f"{server.base}/{name}", "sha256": digest}}}


@pytest.fixture
def data_home(tmp_path, monkeypatch):
    d = tmp_path / "data"
    monkeypatch.setenv("RUSHES_DATA", str(d))
    monkeypatch.setenv("RUSHES_HYPERFRAMES_DIR", str(tmp_path / "hf"))  # no install, no recorded node
    monkeypatch.delenv("RUSHES_NODE", raising=False)
    return d


@pytest.fixture
def old_system_node(tmp_path, monkeypatch):
    """`node` on PATH is Node 20 (what Debian 13 ships)."""
    b = tmp_path / "sysbin"
    b.mkdir()
    (b / "node").write_bytes(_script("v20.19.2"))
    (b / "node").chmod(0o755)
    monkeypatch.setenv("PATH", f"{b}{os.pathsep}{os.environ['PATH']}")
    return b / "node"


# ---------------------------------------------------------------------------------------------- the pin
def test_registry_pins_node_for_every_platform_with_sha256():
    pin = tools.node_pin()
    v = tuple(int(x) for x in re.findall(r"\d+", pin["version"]))
    assert v >= tools.NODE_MIN and v[0] == 22  # an LTS line HyperFrames supports
    assert sorted(pin["files"]) == sorted(PLATFORMS)
    for plat, f in pin["files"].items():
        ext = "zip" if plat.startswith("win") else "tar.xz"
        assert f["url"] == f"https://nodejs.org/dist/{pin['version']}/node-{pin['version']}-{plat}.{ext}"
        assert re.fullmatch(r"[0-9a-f]{64}", f["sha256"])


def test_node_component_is_core_mit_and_never_auto_bumped():
    from rushes import deps

    (c,) = [c for c in deps.load() if c["id"] == "node"]
    assert c["licence"] == "MIT" and c["licence_fit_for_core"] == "core" and c["auto_bump"] is False
    assert c["pinned_version"] == tools.node_pin()["version"]
    assert deps.check_one(c)["status"] == "skip"  # bumped by a person (hashes for five platforms), never the nightly job


@pytest.mark.parametrize(
    ("system", "machine", "plat"),
    [
        ("Linux", "x86_64", "linux-x64"),
        ("Linux", "AMD64", "linux-x64"),
        ("Linux", "aarch64", "linux-arm64"),
        ("Linux", "arm64", "linux-arm64"),
        ("Darwin", "x86_64", "darwin-x64"),
        ("Darwin", "arm64", "darwin-arm64"),
        ("Windows", "AMD64", "win-x64"),
    ],
)
def test_node_platform_matrix(system, machine, plat):
    assert tools.node_platform(system, machine) == plat
    assert plat in tools.node_pin()["files"]


@pytest.mark.parametrize(("system", "machine"), [("Linux", "riscv64"), ("Windows", "ARM64"), ("FreeBSD", "amd64")])
def test_node_platform_without_a_pinned_build_says_what_to_do(system, machine):
    with pytest.raises(RushesError) as e:
        tools.node_platform(system, machine)
    assert e.value.kind == "missing_tool" and "RUSHES_NODE" in e.value.fix


@pytest.mark.parametrize("plat", PLATFORMS)
def test_private_node_binary_path_per_platform(data_home, plat):
    exe = tools.private_node_bin(VERSION, plat)
    root = data_home / "node" / VERSION
    assert exe == (root / "node.exe" if plat.startswith("win") else root / "bin" / "node")


def test_private_node_dir_follows_xdg_data_home(tmp_path, monkeypatch):
    monkeypatch.delenv("RUSHES_DATA", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    if os.name != "nt":
        assert tools.private_node_dir("v1.2.3") == tmp_path / "xdg" / "rushes" / "node" / "v1.2.3"


# ---------------------------------------------------------------------------------------------- the fetch
@posix_only
def test_fetch_node_verifies_the_hash_and_extracts_atomically(server, data_home):
    pin = _pin(server, _tarball(VERSION), "linux-x64")
    exe = tools.fetch_node(pin=pin, plat="linux-x64")
    assert exe == data_home / "node" / VERSION / "bin" / "node"
    assert os.access(exe, os.X_OK) and (exe.parent / "npm").resolve().is_file()
    assert sorted(p.name for p in (data_home / "node").iterdir()) == [VERSION]  # no temp file or folder left
    n = len(server.hits)
    assert tools.fetch_node(pin=pin, plat="linux-x64") == exe and len(server.hits) == n  # kept: not fetched again


def test_fetch_node_hash_mismatch_stores_nothing(server, data_home):
    pin = _pin(server, _tarball(VERSION), "linux-x64", sha="0" * 64)
    with pytest.raises(RushesError) as e:
        tools.fetch_node(pin=pin, plat="linux-x64")
    assert "sha256" in e.value.message and e.value.kind == "stage_failed"
    assert not (data_home / "node").exists() or not any((data_home / "node").iterdir())


def test_fetch_node_refuses_an_archive_that_escapes(server, data_home):
    pin = _pin(server, _tarball(VERSION, evil=True), "linux-x64")
    with pytest.raises(RushesError):
        tools.fetch_node(pin=pin, plat="linux-x64")
    assert not (data_home / "escaped.txt").exists() and not (data_home / "node" / "escaped.txt").exists()
    assert not any((data_home / "node").iterdir())


def test_fetch_node_refuses_plain_http_off_this_machine(data_home):
    pin = {"version": VERSION, "files": {"linux-x64": {"url": "http://example.org/node.tar.xz", "sha256": "0" * 64}}}
    with pytest.raises(RushesError) as e:
        tools.fetch_node(pin=pin, plat="linux-x64")
    assert "https" in e.value.message


def test_fetch_node_zip_for_windows(server, data_home):
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"node-{VERSION}-win-x64/node.exe", b"MZ")
        z.writestr(f"node-{VERSION}-win-x64/npm.cmd", b"@echo off")
    pin = _pin(server, buf.getvalue(), "win-x64", name="node.zip")
    exe = tools.fetch_node(pin=pin, plat="win-x64")
    assert exe == data_home / "node" / VERSION / "node.exe" and exe.read_bytes() == b"MZ"


@posix_only
def test_fetch_node_replaces_an_incomplete_leftover_folder(server, data_home):
    left = data_home / "node" / VERSION
    (left / "lib").mkdir(parents=True)
    (left / "lib" / "half.js").write_text("partial")  # an earlier unpack interrupted by hand: no bin/node
    exe = tools.fetch_node(pin=_pin(server, _tarball(VERSION), "linux-x64"), plat="linux-x64")
    assert exe.is_file() and not (left / "lib" / "half.js").exists()
    assert sorted(p.name for p in (data_home / "node").iterdir()) == [VERSION]


@posix_only
@pytest.mark.parametrize("kind", ["file", "symlink"])
def test_fetch_node_replaces_a_leftover_file_or_symlink_without_a_trace(server, data_home, tmp_path, kind):
    left = data_home / "node" / VERSION
    left.parent.mkdir(parents=True)
    keep = tmp_path / "elsewhere"
    keep.mkdir()
    (keep / "mine.txt").write_text("not rushes'")
    if kind == "file":
        left.write_text("junk")
    else:
        left.symlink_to(keep)  # a folder without bin/node: the link goes, what it points to stays
    exe = tools.fetch_node(pin=_pin(server, _tarball(VERSION), "linux-x64"), plat="linux-x64")
    assert exe.is_file() and not left.is_symlink()
    assert sorted(p.name for p in (data_home / "node").iterdir()) == [VERSION]  # no .old left behind
    assert (keep / "mine.txt").read_text() == "not rushes'"


@pytest.mark.parametrize(("name", "plat"), [("node.tar.xz", "linux-x64"), ("node.zip", "win-x64")])
def test_fetch_node_corrupt_archive_is_a_plain_error(server, data_home, name, plat):
    pin = _pin(server, b"this is not an archive" * 100, plat, name=name)
    with pytest.raises(RushesError) as e:
        tools.fetch_node(pin=pin, plat=plat)
    assert e.value.kind == "stage_failed" and "archive" in e.value.message
    assert not any((data_home / "node").iterdir())


def test_old_python_tar_check_resolves_hard_links_from_the_archive_root(tmp_path, monkeypatch):
    """Without tarfile's extraction filters, a hard link's name is relative to the archive root (not to its folder)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        d = tarfile.TarInfo("top/a/b")
        d.type, d.linkname = tarfile.LNKTYPE, "../escaped.txt"  # inside if read from top/a/, outside from the root
        tf.addfile(d)
    arc = tmp_path / "x.tar"
    arc.write_bytes(buf.getvalue())
    monkeypatch.delattr(tarfile, "data_filter", raising=False)
    (tmp_path / "out").mkdir()
    with pytest.raises(RushesError):
        tools._extract(arc, tmp_path / "out", zip_=False)  # noqa: SLF001


# ---------------------------------------------------------------------------------------------- using it
@posix_only
def test_private_node_is_used_after_the_fetch_and_rushes_node_still_wins(
    server, data_home, old_system_node, tmp_path, monkeypatch
):
    node, why = tools.find_node()
    assert node is None and "20.19.2" in why
    plat = tools.node_platform()
    tools.fetch_node(pin=_pin(server, _tarball(VERSION), plat), plat=plat)
    node, _ = tools.find_node()
    assert node == str(tools.private_node_bin(VERSION, plat))
    mine = tmp_path / "mynode"
    mine.write_bytes(_script("v23.1.0"))
    mine.chmod(0o755)
    monkeypatch.setenv("RUSHES_NODE", str(mine))
    assert tools.find_node()[0] == str(mine)


@posix_only
def test_graphics_status_names_the_old_node(data_home, old_system_node):
    g = tools.graphics_status()
    assert g == {"on": False, "reason": "Node 20 is too old (need 22.19+)", "fix": "rushes tools install hyperframes"}


def test_graphics_status_without_any_node(data_home, monkeypatch):
    monkeypatch.setattr(tools, "node_candidates", lambda d=None: [])
    assert tools.graphics_status()["reason"] == "Node not found (need 22.19+)"


@posix_only
def test_doctor_reports_graphics_off_with_the_fix(data_home, old_system_node, monkeypatch, capsys):
    caps = dict(CPU_ONLY, tools={"ffmpeg": "/x/ffmpeg"}, python={}, ffmpeg={"present": False}, node="v20.19.2", device_hints=[])
    monkeypatch.setattr(hardware, "detect", lambda probe_encoders=True: caps)
    main(["doctor", "--json"])
    env = json.loads(capsys.readouterr().out)
    assert env["data"]["graphics"]["on"] is False and "Node 20 is too old" in env["data"]["graphics"]["reason"]
    main(["doctor"])
    out = capsys.readouterr().out
    assert "graphics: off, Node 20 is too old (need 22.19+); run `rushes tools install hyperframes`" in out


# ---------------------------------------------------------------------------------------------- the command
@pytest.fixture
def no_node(monkeypatch, data_home):
    calls: list[str] = []
    state = {"node": None}
    monkeypatch.setattr(tools, "find_node", lambda d=None: (state["node"], "Node 20.19.2 is too old (need 22.19+)"))

    def fake_fetch(**kw):  # noqa: ANN003, ANN202
        calls.append("fetch")
        state["node"] = "/private/node"
        return Path("/private/node")

    def fake_install(force=False):  # noqa: ANN001, ANN202
        calls.append("install")
        return {"ok": True, "reason": "", "dir": "/hf", "node": state["node"], "chrome": "/c", "pin": tools.HYPERFRAMES_PIN}

    monkeypatch.setattr(tools, "fetch_node", fake_fetch)
    monkeypatch.setattr(tools, "install_hyperframes", fake_install)
    return calls


class _Stdin(io.StringIO):
    def __init__(self, text: str, tty: bool):
        super().__init__(text)
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def test_install_without_a_tty_or_yes_prints_the_exact_command(no_node, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", _Stdin("", tty=False))
    assert main(["tools", "install", "hyperframes"]) == EXIT["missing_tool"]
    assert "rushes tools install hyperframes --yes" in capsys.readouterr().err
    assert main(["tools", "install", "hyperframes", "--json"]) == EXIT["missing_tool"]
    env = json.loads(capsys.readouterr().out)
    assert env["error"]["fix"] == "rushes tools install hyperframes --yes"
    assert VERSION in env["error"]["message"]
    assert no_node == []  # nothing fetched, nothing installed


def test_install_yes_fetches_node_then_installs(no_node, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", _Stdin("", tty=False))
    assert main(["tools", "install", "hyperframes", "--yes", "--json"]) == 0
    assert no_node == ["fetch", "install"]
    assert json.loads(capsys.readouterr().out)["data"]["node"] == "/private/node"


@pytest.mark.parametrize(("answer", "calls"), [("y\n", ["fetch", "install"]), ("n\n", [])])
def test_install_on_a_tty_asks_first(no_node, monkeypatch, capsys, answer, calls):
    monkeypatch.setattr("sys.stdin", _Stdin(answer, tty=True))
    rc = main(["tools", "install", "hyperframes"])
    assert no_node == calls and rc == (0 if calls else EXIT["missing_tool"])
    assert VERSION in capsys.readouterr().err  # the question names the pinned version


def test_install_with_a_good_node_never_fetches(no_node, monkeypatch, capsys):
    monkeypatch.setattr(tools, "find_node", lambda d=None: ("/usr/bin/node", ""))
    assert main(["tools", "install", "hyperframes", "--json"]) == 0
    assert no_node == ["install"]
