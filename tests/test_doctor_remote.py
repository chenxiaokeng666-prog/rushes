"""`rushes doctor` with a configured remote worker: one short probe, the worker's backend in the per-stage plan, plain
reasons when it is not used, never the token or URL credentials (clean-install finding 31)."""

from __future__ import annotations

import json
import threading

import pytest

from rushes import hardware
from rushes.cli import main
from rushes.engines import remote as rm
from rushes.worker import Worker, make_server

from .test_hardware import CPU_ONLY, matte_port  # noqa: F401 - the fixture

TOKEN = "doctor-token-0123456789"
GPU = "NVIDIA GeForce RTX 5080"


class Running:
    def __init__(self, worker: Worker):
        self.worker = worker
        self.server = make_server(worker, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.health_calls = 0
        real = worker.health

        def counted() -> dict:
            self.health_calls += 1
            return real()

        worker.health = counted  # type: ignore[method-assign]

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def worker_factory(tmp_path):
    running: list[Running] = []

    def make(**kw) -> Running:
        kw.setdefault("token", TOKEN)
        kw.setdefault("root", tmp_path / f"worker{len(running)}")
        kw.setdefault("engines", ["matte/birefnet"])
        kw.setdefault("device_memory", lambda b: 15.9)
        w = Worker(**kw)
        w._machine = GPU  # noqa: SLF001 - what nvidia-smi would name
        r = Running(w)
        running.append(r)
        return r

    yield make
    for r in running:
        r.stop()


@pytest.fixture
def cpu_box(monkeypatch):
    caps = dict(CPU_ONLY, tools={"ffmpeg": "/x/ffmpeg"}, python={}, ffmpeg={"present": False}, node="", device_hints=[])
    monkeypatch.setattr(hardware, "detect", lambda probe_encoders=True: caps)
    for k in ("RUSHES_REMOTE_URL", "RUSHES_REMOTE_TOKEN", "RUSHES_REMOTE_TOKEN_FILE", "RUSHES_REMOTE_WAKE"):
        monkeypatch.delenv(k, raising=False)


def _doctor_json(capsys, *extra: str) -> dict:
    main(["doctor", "--json", *extra])
    out = capsys.readouterr().out
    assert TOKEN not in out
    return json.loads(out)


def _doctor_text(capsys, *extra: str) -> str:
    main(["doctor", *extra])
    out = capsys.readouterr().out
    assert TOKEN not in out
    return out


def test_doctor_plans_matte_on_a_healthy_worker(matte_port, cpu_box, worker_factory, monkeypatch, capsys):  # noqa: F811
    w = worker_factory()
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url + "/")
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    env = _doctor_json(capsys)
    assert w.health_calls == 1  # probed once, whatever the number of families
    r = env["data"]["remote"]
    assert (r["state"], r["machine"], r["worker"]) == ("ok", GPU, w.url)
    assert r["device_memory_gb"] == {"cuda": 15.9}
    assert r["engines"]["matte/birefnet"]["backends"] == ["cuda", "cpu"]
    m = env["data"]["stage_plan"]["matte"]
    assert (m["engine"], m["backend"]) == ("matte/birefnet", "remote:cuda")
    assert m["remote"] == {"worker": w.url, "machine": GPU, "device_memory_gb": 15.9}
    assert m["estimate"]["class"] == "dgpu" and m["estimate"]["rtf"] == pytest.approx(1.5)
    assert not any("on CPU" in x for x in m["warnings"])  # no CPU scare when the worker runs it
    assert not any("matte/birefnet on CPU" in x for x in env["warnings"])

    text = _doctor_text(capsys)
    assert f"remote worker: {w.url}: ok ({GPU}" in text
    assert f"matte: matte/birefnet on remote:cuda (worker {w.url}, {GPU})" in text
    assert "about 1.5x real time" in text
    assert "about 200x real time" not in text


def test_doctor_names_a_matte_manifest_mismatch(matte_port, cpu_box, monkeypatch, capsys):  # noqa: F811
    from rushes.engines import PORTS

    def old_health(self, max_age=float("inf"), *, wait_s=0):  # noqa: ANN001, ANN202
        return {
            "rushes_worker": rm.PROTOCOL,
            "rushes_worker_minor": rm.PROTOCOL_MINOR,
            "version": "test",
            "busy": False,
            "machine": GPU,
            "engines": {"matte/birefnet": {"version": "worker-old", "backends": ["cuda", "cpu"]}},
            "device_memory_gb": {"cuda": 15.9},
        }

    monkeypatch.setattr(rm.Client, "health", old_health)
    monkeypatch.setenv("RUSHES_REMOTE_URL", "http://worker.invalid")
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    client_version = PORTS["matte"].engines()["matte/birefnet"].manifest.version
    expected = f"worker matte/birefnet version worker-old, client {client_version}: update the worker"
    env = _doctor_json(capsys)
    assert env["data"]["remote"]["mismatches"] == [expected]
    assert env["data"]["stage_plan"]["matte"]["backend"] == "cpu"
    assert expected in env["warnings"] and expected in _doctor_text(capsys)


def test_doctor_worker_refusing_the_token_shows_the_local_plan(matte_port, cpu_box, worker_factory, monkeypatch, capsys):  # noqa: F811
    w = worker_factory()
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", "not-the-token-0123456789")
    env = _doctor_json(capsys)
    r = env["data"]["remote"]
    assert r["state"] == "refused" and "token" in r["reason"]
    m = env["data"]["stage_plan"]["matte"]
    assert m["backend"] == "cpu" and "remote" not in m
    assert any("remote worker not used" in x and "token" in x for x in env["warnings"])
    text = _doctor_text(capsys)
    assert "remote worker: " in text and "refused the token" in text
    assert "matte: matte/birefnet on cpu" in text


def test_doctor_old_worker_names_protocol_3_update(matte_port, cpu_box, monkeypatch, capsys):  # noqa: F811
    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        @staticmethod
        def read():
            return json.dumps({"rushes_worker": 2}).encode()

    monkeypatch.setattr(rm.Client, "_req", lambda *args, **kwargs: Reply())
    monkeypatch.setenv("RUSHES_REMOTE_URL", "http://worker.invalid")
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    expected = (
        "remote worker speaks protocol 2; this Rushes needs protocol 3: "
        "update the worker (pip install -U rushes on the worker machine)"
    )
    env = _doctor_json(capsys)
    remote = env["data"]["remote"]
    assert remote["state"] == "protocol" and remote["reason"] == expected
    assert any(expected in warning for warning in env["warnings"])
    assert expected in _doctor_text(capsys)


def test_doctor_busy_worker_says_why_and_plans_locally(matte_port, cpu_box, worker_factory, monkeypatch, capsys):  # noqa: F811
    w = worker_factory(busy_check=lambda: "the owner is playing a game")
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    env = _doctor_json(capsys)
    r = env["data"]["remote"]
    assert r["state"] == "busy" and "playing a game" in r["reason"]
    assert env["data"]["stage_plan"]["matte"]["backend"] == "cpu"
    text = _doctor_text(capsys)
    assert "busy (the owner is playing a game)" in text


def test_doctor_unreachable_worker_never_prints_credentials_and_never_wakes(matte_port, cpu_box, tmp_path, monkeypatch, capsys):  # noqa: F811
    woke = tmp_path / "woke"
    monkeypatch.setenv("RUSHES_REMOTE_URL", "http://alice:s3cret-pass@127.0.0.1:9/rushes?key=k3y#frag")
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    monkeypatch.setenv("RUSHES_REMOTE_WAKE", f"touch {woke}")
    monkeypatch.setenv("RUSHES_REMOTE_WAKE_TIMEOUT", "0.3")
    monkeypatch.setenv("RUSHES_REMOTE_PROBE_TIMEOUT", "200")
    main(["doctor", "--json"])
    out = capsys.readouterr().out
    env = json.loads(out)
    r = env["data"]["remote"]
    assert r["state"] == "unreachable" and r["worker"] == "http://127.0.0.1:9/rushes"
    assert env["data"]["stage_plan"]["matte"]["backend"] == "cpu"
    text = _doctor_text(capsys)
    for secret in ("alice", "s3cret-pass", "k3y", TOKEN):
        assert secret not in out and secret not in text
    assert "unreachable" in text
    assert not woke.exists()  # no wake hook unless asked for
    main(["doctor", "--json", "--wake-remote"])
    capsys.readouterr()
    assert woke.exists()


def test_doctor_probe_uses_a_short_timeout_and_no_wake_hook(monkeypatch):
    env = {"RUSHES_REMOTE_URL": "http://127.0.0.1:9", "RUSHES_REMOTE_PROBE_TIMEOUT": "200", "RUSHES_REMOTE_WAKE": "true"}
    seen = {}

    def fake_health(self, max_age=float("inf"), *, wait_s=0):  # noqa: ANN001, ANN202
        seen["timeout"], seen["wake"] = self.cfg.probe_timeout, self.wake
        raise rm.EngineError("unavailable", "down")

    monkeypatch.setattr(rm.Client, "health", fake_health)
    st = rm.doctor_probe(env)
    assert st.state == "unreachable" and seen == {"timeout": rm.DOCTOR_PROBE_S, "wake": None}
    st = rm.doctor_probe(env, wake=True)
    assert seen["timeout"] == 200.0 and seen["wake"] is not None


def test_doctor_probe_states_without_a_worker():
    assert rm.doctor_probe({}).state == "none"
    assert rm.doctor_probe({"RUSHES_REMOTE_URL": "http://127.0.0.1:9"}, remote="off").state == "off"
    bad = rm.doctor_probe({"RUSHES_REMOTE_URL": "ftp://bob:pw@host/x"})
    assert bad.state == "invalid" and "pw" not in bad.reason and "bob" not in bad.reason


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        ("http://u:p@gpu.lan:8779/rushes/?t=1#x", "http://gpu.lan:8779/rushes"),
        ("https://[::1]:8443", "https://[::1]:8443"),
        ("http://gpu.lan", "http://gpu.lan"),
    ],
)
def test_display_url_drops_credentials_query_and_fragment(url, shown):
    assert rm.display_url(url) == shown


def test_display_url_redacts_a_credential_shaped_path_segment():
    key = "sk-Z9_Z9_Z9_Z9_Z9_Z9_Z9_"
    assert rm.display_url(f"https://worker.test/api/{key}/run") == "https://worker.test/api/[redacted]/run"


# ---------------------------------------------------------------------------------------------- review fixes
@pytest.mark.parametrize(
    ("url", "shown"),
    [
        ("user:secret@host:8000", rm.NOT_HTTP),  # no scheme: parses as scheme "user"
        ("192.168.1.5:8000/?token=abc", rm.NOT_HTTP),
        ("u:pw@10.255.255.1:8792", rm.NOT_HTTP),
        ("ftp://bob:pw@gpu.lan/x?k=v", rm.NOT_HTTP),
        ("sk-ABCDEF0123456789", rm.NOT_HTTP),  # a token pasted into the URL variable
        ("Bearer sk-ABC", rm.NOT_HTTP),
        ("::::", rm.NOT_HTTP),
        ("http://gpu.lan:8779/\x1b[2Jx\u202e", "http://gpu.lan:8779/ [2Jx"),  # control and bidi characters stripped
    ],
)
def test_display_url_of_a_non_http_url_shows_a_placeholder(url, shown):
    assert rm.display_url(url) == shown


@pytest.mark.parametrize(
    ("url", "secrets"),
    [
        ("user:secret@host:8000", ("secret",)),
        ("192.168.1.5:8000/?token=abc", ("abc",)),
        ("u:pw@10.255.255.1:8792", ("pw",)),
        ("ftp://bob:pw@h/x?token=abc", ("pw", "abc")),
        ("sk-ABCDEF0123456789abcd", ("sk-ABCDEF0123456789abcd",)),
        ("Bearer remote-token-0123456789", ("remote-token-0123456789",)),
    ],
)
def test_doctor_invalid_url_never_leaks_credentials(matte_port, cpu_box, monkeypatch, capsys, url, secrets):  # noqa: F811
    monkeypatch.setenv("RUSHES_REMOTE_URL", url)
    main(["doctor", "--json"])
    out = capsys.readouterr().out
    assert json.loads(out)["data"]["remote"]["state"] == "invalid"
    text = _doctor_text(capsys)
    for secret in secrets:
        needle = secret.lower()
        assert needle not in out.lower() and needle not in text.lower(), secret


def test_doctor_keeps_harmless_hyphenated_worker_path(matte_port, cpu_box, monkeypatch, capsys):  # noqa: F811
    path = "/srv/dev-disk-by-uuid-1234/x/task-runner/desk-notes"
    monkeypatch.setenv("RUSHES_REMOTE_URL", "http://127.0.0.1:9" + path)
    main(["doctor", "--json"])
    out = capsys.readouterr().out
    assert json.loads(out)["data"]["remote"]["worker"].endswith(path)


def test_doctor_keeps_the_remote_warning_when_the_plan_fails(matte_port, cpu_box, monkeypatch, capsys):  # noqa: F811
    from rushes.profiles import ProfileError

    def broken(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise ProfileError("bad key")

    monkeypatch.setattr(hardware, "stage_plan", broken)
    monkeypatch.setenv("RUSHES_REMOTE_URL", "http://127.0.0.1:9")
    env = _doctor_json(capsys)
    assert any("remote worker not used" in w for w in env["warnings"])
    assert any("per-stage plan unavailable" in w for w in env["warnings"])


def test_doctor_strips_control_characters_from_worker_text(matte_port, cpu_box, worker_factory, monkeypatch, capsys):  # noqa: F811
    w = worker_factory(busy_check=lambda: "gaming\x1b[2J\x07\nnow")
    w.worker._machine = "RTX\x1b[31m 5080\r"  # noqa: SLF001
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    env = _doctor_json(capsys)
    r = env["data"]["remote"]
    assert r["state"] == "busy"
    for s in (r["reason"], r["machine"]):
        assert not any(ord(c) < 32 or 127 <= ord(c) < 160 for c in s), s
    assert "gaming" in r["reason"] and "5080" in r["machine"]
    text = _doctor_text(capsys)
    assert "\x1b" not in text and "\x07" not in text and "\r" not in text


def test_printable_strips_bidi_and_line_separators():
    assert rm.printable("a\u202eb\u2066c\u2069d\u2028e\u2029f\u202ag") == "a b c d e f g"
