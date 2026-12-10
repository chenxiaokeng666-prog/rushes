"""rushes serve: bind, token, Host / Origin and path confinement rules (no third-party imports needed)."""

import os
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from rushes.contract import RushesError
from rushes.serve.guard import Refused, allowed_hosts, check_bind, check_host, check_origin, confine, safe_name, token_ok


@pytest.mark.parametrize("addr", ["127.0.0.1", "127.0.0.2", "::1", "192.168.1.20", "10.0.0.5", "172.16.3.4", "fd12::1"])
def test_bind_accepts_loopback_and_private(addr):
    assert check_bind(addr) == addr


@pytest.mark.parametrize(
    "addr",
    [
        "0.0.0.0",
        "::",
        "8.8.8.8",
        "100.64.0.1",
        "172.32.0.1",
        "2001:db8::1",
        "2606:4700::1",
        "fe80::1",
        "localhost",
        "example.com",
        "",
        "1.2.3",
    ],
)
def test_bind_refuses_public_any_and_names(addr):
    with pytest.raises(RushesError) as e:
        check_bind(addr)
    assert e.value.kind == "usage" and e.value.fix


def test_host_rules():
    hosts = allowed_hosts("127.0.0.1", 8765)
    assert check_host("127.0.0.1:8765", hosts) and check_host("localhost:8765", hosts) and check_host("LOCALHOST:8765", hosts)
    for bad in ("127.0.0.1:8766", "evil.example:8765", "127.0.0.1", "", "localhost", "127.0.0.1:8765.evil", "192.168.1.2:8765"):
        assert not check_host(bad, hosts), bad
    lan = allowed_hosts("192.168.1.20", 9000)
    assert (
        check_host("192.168.1.20:9000", lan) and not check_host("localhost:9000", lan) and not check_host("127.0.0.1:9000", lan)
    )
    v6 = allowed_hosts("fd12::1", 9000)
    assert check_host("[fd12::1]:9000", v6) and not check_host("fd12::1:9000", v6)


def test_origin_rules():
    hosts = allowed_hosts("127.0.0.1", 8765)
    assert (
        check_origin(None, hosts)
        and check_origin("http://127.0.0.1:8765", hosts)
        and check_origin("http://localhost:8765", hosts)
    )
    for bad in ("null", "http://evil.example", "https://127.0.0.1:8765", "http://127.0.0.1:1", "tauri://localhost", ""):
        assert not check_origin(bad, hosts), bad
    assert not check_origin("tauri://localhost", hosts)  # no extra origins (fix round 1)
    lan = allowed_hosts("10.0.0.5", 80)
    assert check_origin("http://10.0.0.5:80", lan) and not check_origin("http://localhost:80", lan)


def test_token_ok():
    assert token_ok("abc", "abc") and not token_ok("abd", "abc") and not token_ok(None, "abc") and not token_ok("", "abc")


@pytest.mark.parametrize("name", ["take", "my-take_2", "a.b", "Take 1"])
def test_safe_names(name):
    assert safe_name(name, spaces=True)


@pytest.mark.parametrize("name", ["", ".", "..", ".hidden", "_rushes", "a/b", "a\\b", "a\x00b", "/abs", "-x", "a..b/..", "é"])
def test_unsafe_names(name):
    assert not safe_name(name, spaces=True)


def test_confine_inside(tmp_path):
    (tmp_path / "take" / "out").mkdir(parents=True)
    assert confine(tmp_path, "take", "out") == (tmp_path / "take" / "out").resolve()


def test_confine_refuses_symlink_out(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.mp4").write_text("x")
    root = tmp_path / "root"
    root.mkdir()
    os.symlink(outside, root / "take")
    with pytest.raises(Refused):
        confine(root, "take")
    (root / "ok").mkdir()
    os.symlink(outside / "secret.mp4", root / "ok" / "link.mp4")
    with pytest.raises(Refused):
        confine(root, "ok", "link.mp4")


def test_confine_symlink_inside_is_fine(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "f.jpg").write_text("x")
    os.symlink(tmp_path / "a" / "f.jpg", tmp_path / "a" / "g.jpg")
    assert confine(tmp_path, "a", "g.jpg") == (tmp_path / "a" / "f.jpg").resolve()


_PART = st.one_of(
    st.sampled_from(
        ["..", ".", "", "/", "//", "\\", "..\\..", "/etc", "/etc/passwd", "a/../..", "%2e%2e", "~", "\x00", "take", "out"]
    ),
    st.text(min_size=0, max_size=12),
)


@settings(max_examples=400, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(parts=st.lists(_PART, min_size=1, max_size=5))
def test_confine_property_never_leaves_base(tmp_path, parts):
    """Whatever the parts, confine returns a path inside the resolved base, or raises Refused."""
    base = tmp_path / "root"
    (base / "take" / "out").mkdir(parents=True, exist_ok=True)
    if not (base / "take" / "esc").exists():
        os.symlink(tmp_path, base / "take" / "esc")  # a symlink that leaves the root
    try:
        p = confine(base, *parts)
    except Refused:
        return
    assert p.is_relative_to(base.resolve())
    assert Path(os.path.realpath(p)) == p


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "8.8.8.8", "localhost"])
def test_cli_serve_refuses_bind_before_binding(host, capsys, tmp_path):
    from rushes.cli import main

    rc = main(["serve", "--root", str(tmp_path), "--host", host, "--json"])
    env = __import__("json").loads(capsys.readouterr().out)
    assert rc == 2 and env["command"] == "serve" and env["error"]["kind"] == "usage" and env["error"]["fix"]
    assert "refused" in env["error"]["message"]


def test_cli_call_equals_cli_stdout(capsys):
    import json

    from rushes.cli import call, main

    for argv in (["contract"], ["stages"], ["status", "/no/such/take", "--profile", "nope"]):
        env, rc = call(argv)
        capsys.readouterr()
        rc2 = main([*argv, "--json"])
        assert env == json.loads(capsys.readouterr().out) and rc == rc2, argv
