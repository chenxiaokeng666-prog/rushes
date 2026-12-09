# 0017: The UI is a Svelte 5 web app served by `rushes serve`; web first, a desktop shell later

## Status
Proposed.

## Date
2026-12-09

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
  token file so a visual direction is a theme swap.
- **Supply chain:** exact versions and a committed `package-lock.json`; Node 22 LTS; `npm ci --ignore-scripts` in
  CI; `scripts/licence_check_js.mjs` fails CI on any production dependency whose licence is not permissive. No
  telemetry anywhere (none of these tools sends any), no CDN, no network call except to the serve origin.

## Alternatives considered
- **React + Vite.** The largest ecosystem and equally permissive, but more runtime and more ceremony (memoisation,
  effects) for a live view; nothing here needs its ecosystem.
- **Solid, Preact, Lit.** Light and permissive, smaller communities and fewer ready answers; Svelte is as light with a
  larger user base.
- **Tauri installer first.** Rust toolchain per OS, an installer per OS, code signing, WebView differences (WebKitGTK
  on Linux, WebView2 on Windows) and no viewing from another machine. Web first ships the same page sooner; the shell
  adds packaging later without UI changes.
- **Electron.** Bundles Chromium: about ten times the install size and memory of Tauri for the same page.
- **Native toolkit (Qt, GTK).** The most code to keep in step with the engine and the licence of the bindings needs
  care (desktop-app.md, shape 3).

## Consequences
- The repository gets a Node toolchain for the UI (dev only; users get the built folder in the wheel or a release
  asset), a second lockfile to keep current, and a CI job for it.
- Python users never need Node: serve falls back to a placeholder page when `ui/dist` is absent.
- Packaging per OS, installer size and memory are measured when the shell is built, not now.
