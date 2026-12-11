# 0019: The UI is a Svelte 5 web app served by `rushes serve`; web first, a desktop shell later

## Status
Proposed.

## Date
2026-12-09

## Principle
**North Star (first principle, verbatim):** "Putting the user in the driver seat of this agentic automated AI video
production studio tool and let them fully interact and shape and mold the video alongside the agent to produce exactly
what they want; if they want to be totally hands off that should also be supported."

On the Agent panel: "It should also display what it's working on but also working on next, preparing, thinking about,
deciding between, etc. It needs to give full transparent visibility into the AI agent."

Every view is judged against these two. Concretely: an autonomy dial (hands-off, guided, hands-on) that maps to CLI
flags; every agent choice reviewable and reversible (approve, reject, undo/redo, "pick this instead"); direct
manipulation (cut points on the waveform, caption timing, overlay boxes, look sliders) recorded as proposed changes
before anything is applied; and an always-visible Agent panel fed only by structured events (now, next with its reason,
preparing, considering with candidates and scores, decided with the rejected alternatives and confidence, waiting,
uncertain), which renders a finished run's recorded events the same way as a live one.

## Context
The desktop-app spike (desktop-app.md, PLAN.md row D2) needs a UI that shows what Rushes is doing while it runs
(stages, live frames, progress, the device) and makes the review loop visual (draft player, decisions, notes,
sign-off). The engine stays headless: the UI is a client of `rushes serve`, whose every endpoint maps to a CLI command.
The licence rules (ADR 0003) allow only permissive dependencies in what we ship. The note recommended a local web UI
wrapped in Tauri.

Two questions: which frontend stack, and whether the first deliverable is a desktop installer or the web page.

## Decision
- **Web first.** `rushes serve` serves the built UI (`ui/dist`); `rushes serve --open` opens the default browser, so
  a user still runs one command. The same page works from another machine's browser on the LAN when serve binds a
  private address. The UI uses only relative URLs, takes the session token from the page URL and sends it with each
  request. A desktop shell (Tauri, MIT / Apache-2.0) is a later thin wrapper around the same page; the UI uses no
  shell API, and anything that touches the host (opening the output folder) is a serve endpoint.
- **Svelte 5 + Vite + TypeScript**, no UI component library. Svelte (MIT) compiles to small, framework-light
  JavaScript, its runes give fine-grained updates for a view that changes several times a second (progress, live
  frames, the playhead) without a virtual DOM or memoisation work, and the build is a static folder that Python can
  serve. Vite (MIT) builds it; Vitest (MIT), Testing Library (MIT) and Playwright (Apache-2.0) test it.
- **Fonts and look:** Inter and JetBrains Mono (both OFL-1.1, from Fontsource), bundled, never fetched. Dark theme by
  default, neutral identity with the Rushes name only, all colours, type, spacing, radii, elevation and motion in one
  token file (`ui/src/lib/tokens.ts`) so a visual direction is a theme swap.
- **Visual direction: C, "Signal" (guided), the default theme.** Three directions were mocked on the same NASA
  frames (A "Console": a dense log-first workspace; B "Darkroom": picture-first with a strip of stage thumbnails; C
  "Signal": a guided stepper, a progress ring with a plain-language headline, and cards for the device and the gates).
  C was chosen because it reads at a glance for someone who is not an editor, puts the agent's current step in words
  ("Matting the speaker"), and has room for the Agent panel without crowding the picture. It keeps B's stage
  thumbnail strip under the video. Its review view has a decision list synced to the playhead, Cut / Look / Package
  sign-off pills, notes at the playhead and a Draft / Master / Before-after toggle. The accent is a single flat
  purple, used for the current item and primary actions, never as a gradient. A and B stay as alternate token sets.
  Every text/background pair in every theme meets WCAG AA (a unit test computes the contrast ratios); motion is 150 to
  250 ms and is turned off under `prefers-reduced-motion`.
- **Multi-file takes.** A take is one or more files (an OBS-style take keeps `cam.mkv`, `screen.mkv` and
  `program.mkv` apart). The take list and the run view show each source with its role, resolution, offset and length
  from `GET /api/takes` `sources`, falling back to roles guessed from file names. The player only plays rendered
  outputs (the master, or the draft proxy), never a source file, and seeks with HTTP Range requests, so playback over
  the LAN stays smooth with a 4K camera.
- **Capabilities, not versions.** The UI reads `serve.capabilities` from `/api/contract` (feedback, draft,
  open_folder) and any 501; a missing capability shows as "coming soon" rather than a dead control.
- **Supply chain:** exact versions and a committed `package-lock.json`; Node 22 LTS; `npm ci --ignore-scripts` in
  CI; `scripts/licence_check_js.mjs` fails CI on any production dependency whose licence is not permissive. No
  telemetry anywhere (none of these tools sends any), no CDN, no network call except to the serve origin.

## Amendment (2026-12-10): black and white, and component libraries
The maintainer asked for a black-and-white look ("Don't do the purple stuff") and for proven open-source libraries
instead of hand-rolled controls. Superseding the matching points above:
- **Look:** one black-and-white theme with a light mirror; the purple accent and the alternate "Console" and
  "Darkroom" token sets are removed. Primary actions are white on dark (black on light). The only hues are a restrained
  red for errors and a muted amber for "needs attention" (DESIGN.md section 8.10).
- **Components:** "no UI component library" is replaced by shadcn-svelte components on bits-ui primitives, Tailwind
  CSS v4, Lucide icons and svelte-sonner (all MIT or ISC, exact versions, `scripts/licence_check_js.mjs`). Reason: their
  accessible keyboard and focus behaviour (tabs, radio groups, dialogs, menus, sliders) is maintained upstream rather
  than re-implemented here. Cost: the home page's JavaScript grows from about 73 kB to about 110 kB gzipped; the take
  views and the new-project flow load on demand.
- **Sources:** the player may now play a take's own files before a run exists (`/media/{take}/source/{name}`, Range
  requests, confined to the take folder), so the preview is never an empty box. Rendered outputs stay the default.

## Alternatives considered
- **React + Vite.** The largest ecosystem and equally permissive, but more runtime and more ceremony (memoisation,
  effects) for a live view; nothing here needs its ecosystem.
- **Solid, Preact, Lit.** Light and permissive, smaller communities and fewer ready answers; Svelte is as light with a
  larger user base.
- **Tauri installer first.** Rust toolchain per OS, an installer per OS, code signing, WebView differences (WebKitGTK
  on Linux, WebView2 on Windows) and no viewing from another machine. Web first iterates faster (reload, no rebuild
  of a native shell), needs no installer or signing, and lets the owner watch and review a run from another machine
  on the LAN. The shell adds packaging later without UI changes.
- **Electron.** Bundles Chromium: about ten times the install size and memory of Tauri for the same page.
- **Native toolkit (Qt, GTK).** The most code to keep in step with the engine and the licence of the bindings needs
  care (desktop-app.md, shape 3).

## Consequences
- The repository gets a Node toolchain for the UI (dev only; users get the built folder in the wheel or a release
  asset), a second lockfile to keep current, and a CI job for it.
- Python users never need Node: serve falls back to a placeholder page when `ui/dist` is absent.
- Packaging per OS, installer size and memory are measured when the shell is built, not now.
