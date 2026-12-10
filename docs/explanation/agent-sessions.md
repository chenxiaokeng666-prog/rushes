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
JSON envelope unchanged. There is no tool logic of its own beyond the checks below.

| Tool | Command line |
|---|---|
| `rushes_contract` | `rushes contract --json` |
| `rushes_stages` | `rushes stages --json` |
| `rushes_run` | `rushes run <take> [--from S] [--to S] [--only S ...] [--force] [--profile/--hardware/--set/--out] --json` |
| `rushes_run_stage` | `rushes run <take> --only <stage> ... --json` |
| `rushes_status` | `rushes status <take> ... --json` |
| `rushes_profile_show` | `rushes profile show <name> ... --json` |
| `rushes_profile_validate` | `rushes profile validate <name> ... --json` |
| `rushes_qa_result` | `rushes qa <take> ... --json` (reads `out/qa.json`; `current` is false when qa did not run after the latest render) |
| `rushes_review` | `rushes review <take> [--frames N] ... --json` |
| `rushes_review_pack` | `rushes review-pack <take> [--dest DIR] ... --json` (every decision with a stable id) |

`rushes mcp --list --json` prints the table with each tool's input schema, without starting a server. Feedback tools
join when the review loop's feedback command (R3) exists. Sign-off (`rushes signoff`, `rushes run --no-signoff`) is
deliberately not a tool: it is the human's gate before the final render, and an agent never signs or skips it.

## What an agent may pass

An agent's arguments can come from text it read (a transcript, an earlier tool result), so the tools treat them as
untrusted and are narrower than the CLI. Every refusal is a `usage` envelope, and nothing starts before the checks pass.

- **`set` is an allowlist** (`SAFE_SET_KEYS` in `rushes/setkeys.py`, the one list shared with `edits.json` and
  `rushes serve`): creative and quality keys only, such as cut
  timing, captions, retakes, chapters, picture layout, audio levels and the voice chain, matte, skin and bokeh, camera
  overlay, graphics options, render size, shorts, thumbnail count and text, and the title and tags. Values must be
  finite (no `nan` or `inf`). Never `llm.*`
  (an endpoint plus `api_key_env` would send a credential anywhere), `hardware.*`, `publish.*`, `plugins.*`,
  `cache.*`, `ingest.*`, the safety gates (`scan.*`, `qa.*`, `lint.*`, `stages.skip`), or any key whose value is a
  path, URL, glob, template name, raw ffmpeg argument or environment variable name. A test checks every allowed key
  against the schema. Anything else belongs in a profile the user writes.
- **Paths are confined** to the session folder (`rushes mcp --root`, which the adapters set to the take or session
  folder). `take` and `out` are resolved, symlinks included, and refused when they land outside it (`..`, absolute
  paths elsewhere, a symlink out).
- **Profiles are names, never files.** A profile or hardware preset is a bare name (letters, digits, `-`, `_`); there
  is no `profile_path` argument. Each tool child runs through `rushes.agent.child`, which sets
  `RUSHES_PROFILE_SEARCH=builtin,user`, so names resolve only in the built-in profiles and your own
  `~/.config/rushes/profiles`, never in `./profiles`, a take folder or `RUSHES_PROFILE_PATH`. It also sets
  `RUSHES_AGENT_GUARD=1`: any profile layer that is not built in (your config profiles, their `extends` chain, a
  hardware preset) may not set `llm.*`, `hardware.remote*` (except `hardware.remote = "off"`, which keeps work on
  this machine) or any `*_env` key during an agent session; such a profile fails with `profile_invalid`. A relative
  `extends` in such a profile resolves against that profile's own folder, never the working folder, and must stay
  inside the built-in or user profile folders. Other keys in your own profiles (brand, ingest globs, intro, music,
  `publish.*`, which only the `rushes publish` command reads and no agent tool runs) stay usable, because they only
  read local files into the video.
- **`plugins.allow` in your own profile runs programs.** An engine id you list there makes Rushes start the matching
  `rushes-engine-<name>` executable from your `PATH`, during an agent session too. Those are programs you installed
  and opted in to; the agent cannot add to the list (`plugins.*` is not in the `set` allowlist), but a tool call that
  reaches the stage starts them. Plugins run in their own session; a cancelled or timed-out call SIGKILLs each live
  plugin's process group, and on Linux a plugin also dies with the tool child that started it (`PR_SET_PDEATHSIG`).
- **Media stays in the take.** During an agent session the ingest stage refuses a media file in the take folder whose
  resolved path is outside it (a symlink out), with `usage` and a fix.
- **Processes are bounded.** Each tool child runs in its own process group with a timeout
  (`RUSHES_AGENT_TOOL_TIMEOUT` seconds, default 7200). On timeout, on a cancelled call or when the server exits or
  gets SIGTERM, the group gets SIGTERM, then SIGKILL once the leader has exited or after a 4 s grace, whichever comes
  first, so ffmpeg and grandchildren that ignore SIGTERM go too. After a normal exit the group gets SIGKILL as well,
  so nothing the command left running in the background outlives the call. The server's 4 s window fits inside the agent
  adapter's 10 s grace. If `rushes mcp` itself is SIGKILLed, on Linux each tool child has armed `PR_SET_PDEATHSIG`
  and takes its whole group down; on macOS and Windows such a child runs until its command ends. Tool children write
  their logs to the MCP server's stderr, which the agent program keeps in its own log.

Why a child process per call: **parity**. An agent session and a headless run take the same code path, so they write
the same files; a test drives the sample take through the MCP tools with the fake adapter and compares every file in
the run folder with a headless `rushes run --json` of the same take (byte for byte, after replacing the absolute run
folder in JSON/text files, the clock fields in `state.json` (run times and each file's size and mtime record), and
the write time libsndfile puts in a float WAV's `PEAK` chunk; two headless runs differ in exactly those places too).
It also keeps the MCP stdio channel clean: nothing a stage or ffmpeg prints can reach it.

## The agent port

`rushes.agent` defines the port: `AgentSession` (prompt, working folder, turn limit, model, overall timeout), `AgentEvent` (`init`,
`text`, `tool_use`, `tool_result`, `result`, `error`, `other`) and `AgentResult`. Adapters are imported only when
selected, with `rushes agent --adapter NAME` or the `RUSHES_AGENT` variable:

| Adapter | What it runs |
|---|---|
| `claude-code` (default) | your `claude` CLI (Claude Code), headless |
| `fake` | no model: plays a JSON script of tool calls through a real MCP client against `rushes mcp` (tests, dry runs) |

The fake's script is a JSON list of `[tool, arguments]`, or `{"calls": [...], "pass_env": ["NAME", ...]}`. The server
it starts gets only the MCP SDK's safe default environment plus `RUSHES_*` and `XDG_*`; `pass_env` forwards further
variables by name. The script is your own file, so a `pass_env` in it forwards whatever you list, credentials
included: do not list one.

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
  --mcp-config '{"mcpServers": {"rushes": {"type": "stdio", "command": "<python>",
                 "args": ["-m", "rushes", "mcp", "--root", "<session folder>"]}}}' \
  --strict-mcp-config --setting-sources user --tools "" --allowedTools mcp__rushes \
  --max-turns 8 --no-session-persistence
```

with the prompt on stdin, in its own process group, stopped (SIGTERM, then SIGKILL) after `rushes agent --timeout`
seconds (default 3600). `claude` runs in a fresh, empty temporary folder (removed afterwards), not in the take, so no
`CLAUDE.md` or `.claude/` folder in a take you were sent loads as project context; the take reaches the tools only
through `--root`. A smoke run with a canary `CLAUDE.md` and a canary skill in the take confirmed neither loaded.

- `--strict-mcp-config` ignores your other MCP servers.
- `--setting-sources user` loads only your user-level settings: project and local settings (a `.claude/` folder or
  settings file inside a take folder someone sent you) never load.
- `--tools ""` removes the built-in tools: no shell, no file reads or edits, no web fetch.
- `--allowedTools mcp__rushes` lets the Rushes tools run without a permission prompt.

This narrows what the model can do to the Rushes tools, but **it is not a sandbox**: your own user-level settings
still apply, including your user-level hooks (they run with your rights, as in any `claude` session you start) and
your user-level memory file. Each stream-json line becomes an `AgentEvent`.

To use the tools from an interactive Claude Code session instead, add the server yourself:
`claude mcp add rushes -- python -m rushes mcp --root <session folder>`.

## Credentials and subscriptions

- Rushes never reads, stores, proxies or logs a credential or token. The agent CLI keeps its own login; the adapter
  starts it with the environment it inherited, untouched, and passes nothing extra.
- Rushes never shares a subscription: `rushes mcp` speaks only stdio to the one agent process that started it; it
  opens no port and there is no hosted or shared session.
- A test enforces the first rule. A fake home folder holds planted credential files and the environment carries
  credential variables. Three sessions then run under a Python audit hook in every Rushes process (the agent command,
  the MCP server and each tool's `rushes` child):
  - a fake-adapter session through every read tool;
  - the Claude Code adapter with a stand-in `claude` that starts `rushes mcp` itself, from the `--mcp-config` it was
    given and with its full environment, and makes a tool call;
  - the `llm.*` exfiltration attack through `set`, which is refused before any child starts.

  No credential file is opened and no credential variable is read. A static check keeps credential names out of
  `rushes.agent`.

## Open item before any public release

**Check the agent vendors' current consumer and SDK terms for third-party apps that drive a user's own
subscription, and record the outcome.** This spike does not decide it. Until it is checked, `rushes agent` stays a
beta command documented as a spike, and no release, README or launch material presents it as a supported way to use a
consumer subscription.

## Limits of the spike

- One-shot sessions only (`claude -p`); a multi-turn session inside an app (stream-json input) is D2's question.
- Tool calls block until the command finishes (or its timeout); progress events (D1) are not forwarded yet.
- No review-loop feedback tool yet (R3).
