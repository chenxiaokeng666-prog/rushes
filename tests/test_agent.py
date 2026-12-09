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
        "profile_path": st.lists(_name, max_size=2),
        "from": st.sampled_from(STAGE_NAMES),
        "to": st.sampled_from(STAGE_NAMES),
        "stage": st.sampled_from(STAGE_NAMES),
        "only": st.lists(st.sampled_from(STAGE_NAMES), min_size=1, max_size=3),
        "force": st.booleans(),
        "frames": st.integers(min_value=1, max_value=20),
    }
    return st.fixed_dictionaries({k: strat[k] for k in props if k in req}, optional={k: strat[k] for k in props if k not in req})


@st.composite
def _calls(draw):
    from rushes.agent.tools import TOOLS

    tool = draw(st.sampled_from(sorted(TOOLS)))
    return tool, draw(_args_for(tool))


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_calls())
def test_every_tool_maps_to_a_parsing_json_command_line(call):
    from rushes.agent.tools import argv_for

    tool, args = call
    argv = argv_for(tool, args)
    assert argv[-1] == "--json"
    ns = build_parser().parse_args(argv)  # parses: the tool is a real CLI command line
    cmd = contract()["commands"][argv[0]]
    assert {a.split("=")[0] for a in argv if a.startswith("--")} <= set(cmd["flags"])
    if "take" in args:
        assert ns.take == args["take"]
    if tool == "rushes_run_stage":
        assert ns.only == [args["stage"]]
    for s in args.get("set", []):
        assert s in ns.set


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
        ("rushes_review_pack", {"take": "t", "frames": 0}),
    ]:
        with pytest.raises(RushesError) as e:
            argv_for(tool, args)
        assert e.value.kind == "usage", (tool, args)


def test_call_tool_returns_the_cli_envelope():
    from rushes.agent.tools import call_tool

    env = call_tool("rushes_contract", {})
    assert env["ok"] and env["command"] == "contract"
    assert env["data"]["commands"].keys() == contract()["commands"].keys()
    bad = call_tool("rushes_profile_validate", {"name": "talking-head", "set": ["cut.nonsense_key=1"]})
    assert bad["ok"] is False and bad["error"]["kind"] == "profile_invalid"


def test_mcp_list_prints_the_tool_table(capsys):
    from rushes.agent.tools import TOOLS

    assert main(["mcp", "--list", "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert env["ok"] and env["command"] == "mcp"
    names = [t["name"] for t in env["data"]["tools"]]
    assert names == sorted(TOOLS) and {"rushes_run", "rushes_run_stage", "rushes_contract", "rushes_qa_result"} <= set(names)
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
    c = contract()["commands"]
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
    assert argv[argv.index("--tools") + 1] == ""  # no built-in tools: the agent acts only through Rushes
    assert argv[argv.index("--allowedTools") + 1] == "mcp__rushes"
    assert argv[argv.index("--max-turns") + 1] == "3" and argv[argv.index("--model") + 1] == "sonnet"
    cfg = json.loads(argv[argv.index("--mcp-config") + 1])
    srv = cfg["mcpServers"]["rushes"]
    assert srv["command"] == sys.executable and srv["args"] == ["-m", "rushes", "mcp"]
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
            t = json.dumps(st_, sort_keys=True)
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


@needs_mcp
def test_no_credential_read(tmp_path):
    """A fake HOME holds planted agent credentials and the environment carries credential variables. The fake agent
    session (its MCP server and every `rushes` child) and the Claude Code adapter run under an audit hook that records
    every opened path and every environment read: nothing in Rushes touches a credential."""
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
    script = tmp_path / "script.json"
    script.write_text(
        json.dumps(
            [
                ["rushes_contract", {}],
                ["rushes_stages", {}],
                ["rushes_profile_show", {"name": "talking-head"}],
                ["rushes_profile_validate", {"name": "talking-head"}],
                ["rushes_status", {"take": str(take)}],
                ["rushes_qa_result", {"take": str(take)}],
            ]
        )
    )
    _fake_claude(tmp_path / "bin", f'cat > /dev/null\ncat "{FIXTURE}"\n')
    env = {
        **os.environ,
        **CRED_ENV,
        "HOME": str(home),
        "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": os.pathsep.join([str(audit_dir), str(SRC)]),
        "RUSHES_TEST_AUDIT_LOG": str(log),
    }
    for adapter, extra in (("fake", ["--script", str(script)]), ("claude-code", [])):
        r = subprocess.run(
            [sys.executable, "-m", "rushes", "agent", "--adapter", adapter, "--prompt", "check", *extra, "--json"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        out = json.loads(r.stdout)
        assert out["ok"], (adapter, out["error"], r.stderr[-2000:])
        if adapter == "fake":
            assert [c["tool"] for c in out["data"]["tool_calls"]] == [s[0] for s in json.loads(script.read_text())]
    rows = [line.split("\t", 2) for line in log.read_text().splitlines()]
    assert {k for _, k, _ in rows} == {"env", "open"}  # the hook ran
    # audited: two `rushes agent` processes, the MCP server and one `rushes` child per scripted tool call
    assert len({pid for pid, _, _ in rows}) >= 3 + len(json.loads(script.read_text()))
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
