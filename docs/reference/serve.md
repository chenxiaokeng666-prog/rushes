# The local API (`rushes serve`)

`rushes serve` runs the local API and the web UI for a folder of takes. Every endpoint is one CLI command, or a
read-only view of files a run wrote, so the UI holds no logic the CLI lacks. The full spec is OpenAPI 3.1 in
[serve-api.yaml](serve-api.yaml). `rushes contract --json` lists the endpoints under `data.serve`, with the CLI
command each one mirrors and the capability flags.

```sh
pip install 'rushes[serve]'                 # starlette, uvicorn, websockets, segno: all BSD-3-Clause
rushes serve --root ~/videos --open         # 127.0.0.1, a free port; opens the browser
```

## Starting it

| Flag | Default | What |
|---|---|---|
| `--root DIR` | `.` | the folder whose subfolders are takes (a take is a folder with a video file or a `_rushes/` run folder) |
| `--host ADDR` | `127.0.0.1` | the bind address: loopback, or a private LAN address (see [LAN](#on-a-lan)) |
| `--port N` | `0` | `0` picks a free port |
| `--open` | off | open the default browser on the URL with the token |
| `--ui DIR` | packaged UI | the built web UI (`index.html` and its assets). Without one, `/` is a placeholder page |
| `--profile-path DIR` | - | extra profile folders. `<root>/profiles/` is always searched |
| `--allow-origin O` | - | an extra Origin for a desktop shell: only `tauri://localhost`, `http(s)://tauri.localhost` |
| `--json` | off | errors as a v1 envelope |

When it is ready, it prints one JSON line on stdout and nothing else:

```json
{"url": "http://127.0.0.1:41817/?t=...", "token": "...", "port": 41817, "host": "127.0.0.1", "root": "...", "pid": 1234, "lan": false}
```

A desktop shell or a script reads this line. Logs and the human URL line go to stderr. Stopping the server (Ctrl-C)
cancels the runs it started.

## Answers

Every JSON answer is the v1 envelope of `rushes ... --json` (`rushes_json`, `command`, `ok`, `data`, `error`,
`warnings`). An endpoint that mirrors a command runs that command's own code in-process (`rushes.cli.call`) and
returns the envelope the command would print. A test compares the two for `status`, `review-pack`, `signoff status`
and `contract`. The HTTP status follows the error kind:

| Status | When |
|---|---|
| 200 / 202 | ok (202: a run was started) |
| 400 | `usage`, `profile_invalid` |
| 401 / 421 / 403 | no or wrong token / foreign Host / foreign Origin |
| 404 | not there yet (the `fix` names the command that makes it), or outside the root |
| 409 | `locked` (a run holds the folder), `gate_failed` |
| 501 | not in this build: feedback (R3) until it merges, the draft tier (R1), pause on Windows |
| 503 | `missing_tool` (ffmpeg) |

## Endpoints in short

| Endpoint | Mirrors |
|---|---|
| `GET /api/contract` | `rushes contract` (with `serve.capabilities`: `feedback`, `draft`, `pause`, `open_folder`) |
| `GET /api/takes` | the takes under the root, their run folders and states |
| `GET /api/takes/{take}/status?profile=` | `rushes status` |
| `POST /api/takes/{take}/run` | `rushes run ... --events fd:N` in a subprocess (202 with `run_id`; 409 when locked) |
| `POST /api/takes/{take}/rerun {profile, stage}` | `rushes run --force --only <stage>` |
| `GET /api/runs`, `GET /api/runs/{id}` | the runs this server started: `running`, `paused`, `done`, `failed`, `cancelled` |
| `POST /api/runs/{id}/cancel`, `/pause`, `/resume` | SIGTERM to the run's process group (SIGKILL after 5 s), SIGSTOP, SIGCONT |
| `WS /api/events/{take}?profile=` | `work/events.ndjson`: replayed from the top, then followed |
| `GET /api/takes/{take}/review-pack` | `rushes review-pack` |
| `GET /api/takes/{take}/signoff`, `POST .../signoff/{cut,look,package}` | `rushes signoff status`, `rushes signoff <group>` |
| `GET, POST /api/takes/{take}/feedback`, `POST .../feedback/apply` | R3, 501 until it merges |
| `GET /api/takes/{take}/qa` | `out/qa.json` |
| `GET /api/takes/{take}/data/{words,edl,peaks}` | `work/words_out.json`, `work/edl.json`, audio peaks (cached in `work/peaks.json`) |
| `POST /api/takes/{take}/open {profile, what}` | open the out, run or take folder in the file manager on the serve host |
| `GET /media/{take}/{profile}/master`, `/draft` | `out/master.mp4`, `work/draft/draft.mp4`, with HTTP Range |
| `GET /media/{take}/{profile}/preview/{path}` | a file a `preview` event names (images and videos under `out/` or `work/`) |
| `GET /media/{take}/{profile}/live/{stage}.jpg` | the stage's latest live frame (`frame` events) |
| `GET /media/{take}/{profile}/beforeafter/{stage}?at=&view=&h=` | PNG: the source frame against the stage's picture at output time `at` |

A run started over the API is `rushes run` itself, in its own process group. Its output goes to the run folder as
always, and its envelope is in `GET /api/runs/{id}` when it ends. A cancelled run still writes its `error`
(`interrupted`) and `run_end` events, because `rushes run` treats SIGTERM like Ctrl-C.

The events WebSocket sends every line verbatim, whatever its type, so new event types reach the UI without a server
change. When a new run truncates the file, the socket sends the new run from its top; its `run_start` (seq 0, a new
`run` id) tells the client to reset.

## Threat model

The server can start renders, sign off edits and read every file in your takes. These rules keep that inside your
machine, or inside your LAN when you ask for it.

- **Bind.** `127.0.0.1` by default. `--host` accepts only a loopback address or a private LAN address (10.0.0.0/8,
  172.16.0.0/12, 192.168.0.0/16, fc00::/7, fe80::/10). `0.0.0.0` and `::` are refused rather than checked
  interface by interface: a wildcard bind also listens on any public interface the machine has or gets later (a VPN,
  a new network). Names are refused too: they resolve to whatever the resolver says.
- **Token.** Each process makes a random token with `secrets.token_urlsafe(32)`. Every request carries it, the
  static UI included, in one of three ways: `Authorization: Bearer`, a `t=` query, or the `rushes_t` cookie. A
  valid `t=` sets the cookie (HttpOnly, SameSite=Strict, Path=/), so the UI's relative asset, media and WebSocket
  URLs work after the first load. Tokens are compared in constant time.
- **DNS rebinding.** The Host header must be the bound address with its port (or `localhost:<port>` on loopback).
  A page on another site that rebinds its name to 127.0.0.1 sends its own Host and is refused with 421.
- **Cross-site requests.** A request with an Origin header must come from the server's own origin (or an
  `--allow-origin` shell origin), else 403. WebSocket handshakes are checked the same way. Other origins get no CORS
  headers, and the SameSite=Strict cookie is not sent on cross-site requests.
- **Paths.** A take is one path segment naming a folder directly under the root. Profiles, stages and media names
  are single safe segments, and profiles are names, never paths. Every file path is resolved with symlinks followed
  and must stay inside the root (or the run folder, for media). A symlink that leaves it answers 404, the same as a
  missing file, so nothing about the outside leaks. The source video that before / after reads must also lie under
  the root. A property test (Hypothesis) checks the confinement function against arbitrary segments.
- **Processes.** Runs are `rushes run` with an argument list built from validated fields: stage names from the
  stage list, `--set` entries as `KEY=VALUE`. No shell is ever used. The open-folder endpoint runs `xdg-open`,
  `open` or `explorer` with the path as one argument, and only for a client on the same machine (loopback).
- **No network, no telemetry.** The server only listens. ffmpeg reads local files. Nothing is fetched or reported.

### On a LAN

```sh
rushes serve --root ~/videos --host 192.168.1.20
```

This is for a trusted home or studio network: watching a render from a laptop, say. The server prints a loud
warning and a QR code of the URL on stderr (with `segno`, part of the extra). The token is still required, and
Host / Origin accept the LAN address only (not localhost, since the server does not listen there). Never forward the
port or expose it to the internet: anyone who has the URL holds the token. A LAN client cannot open folders on the
serve host (403, with the path in `error.file`), and `capabilities.open_folder` is `false` for it.

## Licences

The `serve` extra and everything it pulls in are permissive. `scripts/licence_check.py serve` checks the installed
dependency closure in CI: starlette, uvicorn, websockets, click, idna and segno are BSD; anyio and h11 are MIT;
typing-extensions is PSF-2.0. The test client (`httpx`, BSD-3-Clause) is a dev dependency only.
