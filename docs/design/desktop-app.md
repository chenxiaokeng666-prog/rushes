# Desktop app: a UI version of Rushes (design note, exploration)

Status: backlog, an exploration (spike) after the v0.3 review loop (PLAN.md, "v0.3 track: desktop app spike").
Nothing is built. The spike answers the questions below and ends in a go / no-go with a recommended shape.

## Question

Would an actual desktop app, a UI version of Rushes, unlock visual iteration in the review step and let the creator
watch the video being made, without weakening the headless, scriptable engine?

The intent: a more visual, interactive way to create a video that stays about 99 % automated. The iteration step and
the progress become visual. The app is a single pane of glass: the agent session that drives Rushes, the entry point
and everything else run through it.

## Shape (to decide)

1. **Thin GUI over the existing CLI.** The app starts `rushes` commands and reads their `--json` envelopes and a
   progress stream on stdout. Smallest change to the engine; the UI is just another client.
2. **Local web UI served by `rushes serve`, wrapped as a desktop app.** The engine serves a page and a small API on
   127.0.0.1 only; a desktop shell (Tauri preferred over Electron for size and memory) opens it. The same page works in
   a browser without the shell. The review loop's optional review page (R6) is the seed of this UI.
3. **Native toolkit** (Qt, GTK or similar). Best platform feel, most code to keep in step with the engine, and the
   licence of the toolkit and its bindings must fit the licence rules.

Recommendation going in: option 2 (local web UI plus Tauri), unless the spike measures a reason not to (frame-accurate
playback, latency, packaging pain). In every shape the engine stays headless; the app holds no logic that the engine
lacks.

## What it could unlock

- **Live progress:** a stage timeline, per-stage previews as they land (stills, short clips), ETA, CPU/GPU use and
  which backend each engine runs on.
- **The review loop, visually:** a draft player with the numbered decisions beside it, approve / reject per decision,
  notes at timestamps, and re-runs of only the affected stages (review-loop.md points 2-4).
- **Before / after per stage:** side by side or a wipe for matte, skin and bokeh on the same frame.
- **Profile editing with instant feedback:** change a key, see the draft (or one sample piece at full quality) update.

## Agent inside the app

The app is the entry point for the agent session that drives Rushes. The creator chats with or directs the agent in
the app; the agent runs Rushes stages; drafts, decisions and progress appear in the same window. The fully automated
path stays the default, and human input is asked for only at the review and sign-off gates (review-loop.md point 5).

**How it connects (design rule).** The app launches the user's own locally installed and logged-in agent CLI (for
example Claude Code headless, `claude -p` with stream-json output, or the Claude Agent SDK running as the user's own
client). Rushes is exposed to that agent as tools, through an MCP server or the existing JSON-over-stdio protocol.

- The app never stores, proxies or handles the user's subscription credentials; login stays inside the agent CLI.
- The app never offers one person's subscription to others (no shared or hosted sessions).
- Before any public release, the spike checks the agent vendors' current consumer and SDK terms for third-party apps
  that drive a user's own subscription, and records the outcome.

**Provider-neutral port.** Following the ports-and-adapters design, the agent backend is an adapter behind an
`agent` port: Claude Code first, with others (Codex CLI, a local LLM) possible. No vendor is required by the core and
no vendor code lives in it.

**Parity.** Everything the UI or the agent does goes through the same CLI/JSON surface, so a headless agent run and a
session in the app stay equivalent and produce the same files.

## Engine requirements it implies

- A **progress event stream**: structured events per stage and piece (start, progress, preview written, gate result,
  done, error), with a schema in the contract, on stdout for the CLI and over the local API for the app.
- **Draft-tier renders** (R1), **stable decision ids** (R2), **feedback apply** (R3) and **cache-aware partial re-runs**
  (R4). These overlap with the review loop almost completely, so the review loop ships first and the app is built on
  top of it.

## Constraints

- **Agent-first:** everything the UI does must also be possible through the CLI with `--json`. The UI adds no
  capability of its own.
- **Neutral project:** no personal branding or presets in the app; the same look for every user.
- **Cross-platform:** Linux, Windows and macOS. The spike notes packaging per OS (AppImage or deb, MSI, dmg), code
  signing needs and update behaviour (no auto-update calls without consent).
- **Network:** the local server binds to 127.0.0.1 only and makes no network calls; the app ships no telemetry.
- **Licences:** the shell, the frontend libraries and any player component must fit the licence rules (Tauri is
  MIT / Apache-2.0). A heavy frontend framework needs a reason.

## Spike exit criteria

- A clickable prototype against a real public-domain take: progress view while a run is going, the draft with its
  decision list, one approve / reject and one note applied, and a partial re-run.
- Measured latency: draft re-run after a moved graphic, after a rejected cut and after a profile key change, each
  from click to updated draft, on CPU.
- Install size and memory of the shell on each OS tried.
- From inside the prototype, a full session on a real take: start the agent, it runs the first pass, the draft
  appears with live progress, the user gives two rounds of visual feedback, the agent re-runs only the affected
  stages, and the user signs off. Time per round measured.
- The terms check above, recorded.
- A written go / no-go with the chosen shape and the engine work it needs.
