# Agent sessions: your own agent CLI driving Rushes (spike)

> **Status: spike (v0.3 D1b).** The `rushes mcp` and `rushes agent` commands are beta and may change or go away after
> the desktop app go / no-go (D3). Nothing here is needed for a normal `rushes run`.

Rushes is CLI- and JSON-first: an agent that can run shell commands can already drive it (see
[../agents.md](../agents.md)). This spike adds two things for agents that work better with tools than with a shell,
and for a future desktop app that hosts the agent session (design note: `docs/design/desktop-app.md`):

- **`rushes mcp`**: the Rushes tools served over the Model Context Protocol on stdio.
- **`rushes agent`**: launch your own installed, logged-in agent CLI with those tools, through an `agent` port.

## The tools are the CLI

Every tool is exactly one `rushes ... --json` command line, run as a child process; the tool returns that command's
JSON envelope unchanged. There is no tool logic of its own.

| Tool | Command line |
|---|---|
| `rushes_contract` | `rushes contract --json` |
| `rushes_stages` | `rushes stages --json` |
| `rushes_run` | `rushes run <take> [--from S] [--to S] [--only S ...] [--force] [--profile/--hardware/--set/--out] --json` |
| `rushes_run_stage` | `rushes run <take> --only <stage> ... --json` |
| `rushes_status` | `rushes status <take> ... --json` |
| `rushes_profile_show` | `rushes profile show <name> ... --json` |
| `rushes_profile_validate` | `rushes profile validate <name> ... --json` |
| `rushes_qa_result` | `rushes qa <take> ... --json` (reads `out/qa.json`) |
| `rushes_review_pack` | `rushes review <take> [--frames N] ... --json` |

`rushes mcp --list --json` prints the table with each tool's input schema, without starting a server. Feedback tools
join when the review loop's feedback command (R3) exists.

Why a child process per call: **parity**. An agent session and a headless run take the same code path, so they write
the same files; a test drives the sample take through the MCP tools with the fake adapter and compares every file in
the run folder with a headless `rushes run --json` of the same take (byte for byte, after replacing the absolute run
folder in JSON/text files, the clock fields in `state.json` (run times and each file's size and mtime record), and
the write time libsndfile puts in a float WAV's `PEAK` chunk; two headless runs differ in exactly those places too). It also keeps the MCP stdio channel
clean: nothing a stage or ffmpeg prints can reach it.

## The agent port

`rushes.agent` defines the port: `AgentSession` (prompt, working folder, turn limit, model), `AgentEvent` (`init`,
`text`, `tool_use`, `tool_result`, `result`, `error`, `other`) and `AgentResult`. Adapters are imported only when
selected, with `rushes agent --adapter NAME` or the `RUSHES_AGENT` variable:

| Adapter | What it runs |
|---|---|
| `claude-code` (default) | your `claude` CLI (Claude Code), headless |
| `fake` | no model: plays a JSON script of tool calls through a real MCP client against `rushes mcp` (tests, dry runs) |

Other agents (Codex CLI, a local model) fit the same port. No vendor code is in core: the MCP SDK is the optional
extra `rushes[agent]` (`mcp`, MIT; its dependency tree is MIT, BSD-3-Clause, Apache-2.0, PSF-2.0 and MIT-0), and a
plain `rushes run` never imports it or any adapter.

### Claude Code

```sh
pip install "rushes[agent]"
rushes agent --prompt "Run the talking-head profile on ./take and tell me whether QA passed" --max-turns 8
```

The adapter runs (flags from `claude --help`, Claude Code 2.1.340; `--max-turns` is accepted there but not listed in
the help):

```sh
claude -p --output-format stream-json --verbose \
  --mcp-config '{"mcpServers": {"rushes": {"type": "stdio", "command": "<python>", "args": ["-m", "rushes", "mcp"]}}}' \
  --strict-mcp-config --tools "" --allowedTools mcp__rushes --max-turns 8 --no-session-persistence
```

with the prompt on stdin. `--strict-mcp-config` ignores your other MCP servers, `--tools ""` removes the built-in
tools (no shell, no file edits), and `--allowedTools mcp__rushes` lets the Rushes tools run without a permission
prompt. So the session can only do what the Rushes CLI does. Each stream-json line becomes an `AgentEvent`.

To use the tools from an interactive Claude Code session instead, add the server yourself:
`claude mcp add rushes -- python -m rushes mcp`.

## Credentials and subscriptions

- Rushes never reads, stores, proxies or logs a credential or token. The agent CLI keeps its own login; the adapter
  starts it with the environment it inherited, untouched, and passes nothing extra.
- Rushes never shares a subscription: `rushes mcp` speaks only stdio to the one agent process that started it; it
  opens no port and there is no hosted or shared session.
- A test enforces the first rule: with planted credential files in a fake home folder and credential variables in the
  environment, a fake-adapter session and a Claude Code adapter run (a stand-in `claude`) run under a Python audit
  hook in every Rushes process (the agent command, the MCP server and each tool's `rushes` child). No credential file
  is opened and no credential variable is read. A static check keeps credential names out of `rushes.agent`.

## Open item before any public release

**Check the agent vendors' current consumer and SDK terms for third-party apps that drive a user's own
subscription, and record the outcome.** This spike does not decide it. Until it is checked, `rushes agent` stays a
beta command documented as a spike, and no release, README or launch material presents it as a supported way to use a
consumer subscription.

## Limits of the spike

- One-shot sessions only (`claude -p`); a multi-turn session inside an app (stream-json input) is D2's question.
- Tool calls block until the command finishes; progress events (D1) are not forwarded yet.
- No review-loop feedback tool yet (R3).
