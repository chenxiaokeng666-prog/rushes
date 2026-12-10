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
| `--new-token` | off | replace this root's saved server token (existing browser sessions must reopen the printed URL) |
| `--open` | off | open the default browser on the URL with the token |
| `--ui DIR` | packaged UI | the built web UI (`index.html` and its assets). Without one, `/` is a placeholder page |
| `--profile-path DIR` | - | extra profile folders. `<root>/profiles/` is always searched |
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
| 501 | not in this build: pause on Windows |
| 503 | `missing_tool` (ffmpeg, or no `xdg-open` for the open-folder endpoint) |
| 415 | a POST without `Content-Type: application/json` |
| 411 / 413 / 429 / 507 | an upload without `Content-Length` / over the upload limit / while 2 others run / that would leave under 1 GiB free |

## Endpoints in short

| Endpoint | Mirrors |
|---|---|
| `GET /api/contract` | `rushes contract` (with `serve.capabilities`: `feedback`, `draft`, `pause`, `open_folder`, `outputs`, `frame_history`, `cam_corner`, `signoff`: run bodies take `"signoff": true`, `new_take`, `upload`, `example`, `source_media`) |
| `GET /api/takes` | the takes under the root, their run folders and states |
| `GET /api/profiles` | `rushes profile list` (name and description; the profiles a run of this server can use) |
| `POST /api/takes {name, exist_ok?}` | make a new take folder under the root (201; 409 when it exists, unless `exist_ok`) |
| `GET /api/takes/{take}/files` | the take's video and audio files (also for an empty folder) and a count of the rest |
| `PUT /api/takes/{take}/upload/{name}` | upload one video or audio file (raw body with `Content-Length`); never overwrites |
| `POST /api/takes/example {}` | copy the bundled CC0 sample take to `<root>/sample-take` (501 when the install has none) |
| `GET /api/takes/{take}/status?profile=` | `rushes status`; without `profile`, the take's running run, newest run folder, then `talking-head` |
| `POST /api/takes/{take}/run` | `rushes run ... --events fd:N` in a subprocess (202 with `run_id`; 409 when locked) |
| `POST /api/takes/{take}/rerun {profile, stage}` | `rushes run --force --only <stage>` |
| `GET /api/runs`, `GET /api/runs/{id}` | the runs this server started: `running`, `paused`, `done`, `failed`, `cancelled` |
| `POST /api/runs/{id}/cancel`, `/pause`, `/resume` | SIGTERM to the run's process group (SIGKILL after 5 s), SIGSTOP, SIGCONT |
| `WS /api/events/{take}?profile=` | `work/events.ndjson`: replayed from the top, then followed |
| `GET /api/takes/{take}/review-pack` | `rushes review-pack` |
| `GET /api/takes/{take}/signoff`, `POST .../signoff/{cut,look,package}` | `rushes signoff status`, `rushes signoff <group>` |
| `GET, POST /api/takes/{take}/feedback`, `POST .../feedback/apply {force?, dry_run?}` | `rushes feedback show`, `rushes feedback save` (checked, then written to `<take>/feedback.json`), `rushes feedback apply` (starts no run) |
| `GET /api/takes/{take}/outputs?profile=` | the files directly under `out/`: path, size, mtime, kind |
| `GET /api/takes/{take}/frames?stage=` | the stage's kept live frames (`work/live/<stage>/<k>.jpg`, the `kept` of its `frame` events) |
| `GET /api/takes/{take}/qa` | `out/qa.json` |
| `GET /api/takes/{take}/data/{words,edl,peaks}` | `work/words_out.json`, `work/edl.json`, audio peaks of the master, else the draft, else the take's own audio (`from`: master, draft or source; 404 "no audio track") |
| `POST /api/takes/{take}/open {profile, what}` | open the out, run or take folder in the file manager on the serve host |
| `GET /media/{take}/source/{name}` | a video or audio file directly in the take folder, with HTTP Range (the take before any run) |
| `GET\|HEAD /media/{take}/source/{name}/poster.jpg?at=` | one JPEG frame of a source video, `at` in whole seconds (cached in `<take>/_rushes/_posters/`); HEAD answers the headers only |
| `GET /media/{take}/{profile}/master`, `/draft` | `out/master.mp4`, `work/draft/draft.mp4`, with HTTP Range |
| `GET /media/{take}/{profile}/preview/{path}` | a file a `preview` event names (images and videos under `out/` or `work/`) |
| `GET /media/{take}/{profile}/live/{stage}.jpg` | the stage's latest live frame (`frame` events) |
| `GET /media/{take}/{profile}/live/{stage}/{k}.jpg` | a kept live frame, for scrubbing a running stage |
| `GET /media/{take}/{profile}/file/{name}` | a file directly under `out/`; text as `text/plain`, JSON as `application/json`, `?download=1` to save it |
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
  172.16.0.0/12, 192.168.0.0/16, fc00::/7; not link-local fe80::/10, whose zone id a browser URL cannot carry). `0.0.0.0` and `::` are refused rather than checked
  interface by interface: a wildcard bind also listens on any public interface the machine has or gets later (a VPN,
  a new network). Names are refused too: they resolve to whatever the resolver says.
- **Token.** Each served root has a random token made with `secrets.token_urlsafe(32)`, stored under the Rushes user
  data directory (`RUSHES_DATA`, then `$XDG_DATA_HOME/rushes`, then the platform default). The root path is hashed for
  the filename; the file is written atomically with mode 0600 and contains no other credential. The token survives
  restarts so an open browser keeps working. Creation and rotation are serialised across servers for the same root;
  `--new-token` rotates it and running servers immediately reject the old token. Every request carries it, the
  static UI included, in one of three ways: `Authorization: Bearer`, a `t=` query, or the `rushes_t_<port>` cookie.
  A valid `t=` sets the cookie (HttpOnly, SameSite=Lax, Path=/), so the UI's relative asset, media and WebSocket
  URLs work after the first load. The cookie is named per port because browsers send a host's cookies to every port
  on it: another service on 127.0.0.1 never receives it, and two servers do not overwrite each other's. It has no
  `Secure` flag on purpose: the server speaks plain http on loopback or a LAN, where a `Secure` cookie would never be
  sent; HttpOnly keeps it from page scripts. It is SameSite=Lax, not Strict: a Strict cookie is not sent when the URL is opened from a link on another site (a chat, a mail), so the user would land on a 401. Lax sends it only on top-level GET navigations, and every state change is a POST, which must be `application/json` (a preflight that the Origin check refuses). A page load (a GET with
  `Sec-Fetch-Mode: navigate`, or an `Accept` with `text/html` from an older client) carrying a valid `t=` answers 303
  to the same URL without `t`, with the cookie set, so the token leaves the address bar, the history and bookmarks at
  once. Other requests (a fetch, `<video>`, `<img>`) still accept `t=` as a fallback. Tokens are compared in
  constant time.
- **DNS rebinding.** The Host header must be the bound address with its port (or `localhost:<port>` on loopback).
  A page on another site that rebinds its name to 127.0.0.1 sends its own Host and is refused with 421.
- **Cross-site requests.** A request with an Origin header must come from the server's own origin, else 403.
  WebSocket handshakes are checked the same way. There is no CORS for any other origin (no `--allow-origin`): the
  desktop shell loads the UI from the server's own URL, so it is same-origin and needs none, and a preflight from
  anywhere else is refused (403) before the token check. Every POST must be `Content-Type: application/json` (else
  415, the media type compared exactly, parameters such as charset allowed), which a cross-site form cannot send
  without a preflight. The SameSite=Lax cookie is not sent on cross-site subrequests or POSTs either.
- **Paths.** A take is one path segment naming a folder directly under the root. Profiles, stages and media names
  are single safe segments, and profiles are names, never paths. Every file path is resolved with symlinks followed
  and must stay inside the root (or the run folder, for media). A symlink that leaves it answers 404, the same as a
  missing file, so nothing about the outside leaks. The source video that before / after reads must also lie under
  the root. A property test (Hypothesis) checks the confinement function against arbitrary segments.
- **Writes.** The server writes only where you ask it to: new take folders (one `mkdir` directly under the root,
  never through a link), uploads and the sample take into such a folder. An upload is a `PUT` (cross-site, that
  needs a preflight, which the Origin check refuses; the SameSite=Lax cookie is not sent with it). Its name is a
  single safe segment with a video or audio extension; the body goes to a hidden temp file created with `O_EXCL`
  and `O_NOFOLLOW` beneath a descriptor of the take folder opened without following links, and gets its name with
  a hard link, so an existing file is never replaced. Where hard links fail (some network and FAT file systems) the
  temp file is renamed with `renameat2(RENAME_NOREPLACE)` on Linux, which is atomic and refuses a taken name; on
  any other POSIX system the upload is refused with an error that says the file system cannot publish safely,
  rather than rename over a file made in between. Limits: `Content-Length` required, 64 GiB per file, two uploads at
  once, and 1 GiB left free on the take's disk after the uploads that are running have taken their full
  `Content-Length` (two uploads that each fit do not together eat the reserve: the second is a 507). The JSON bodies
  of `POST /api/takes` and `POST /api/takes/example` are read with a 64 KiB limit (413 past it). Windows has no
  `openat`: there the same steps go by path after link checks (and `os.rename` refuses an existing name), and a
  file created between a check and the rename could be replaced (best effort).
- **Settings over the API.** `set` on run and rerun takes only the keys in `rushes.setkeys.SAFE_SET_KEYS`, the one
  reviewed list that agents and `edits.json` use too: creative and quality choices, never network, credential, path,
  plugin or gate keys. Anything else is a 400 naming the key. Without this a client could, for example, set
  `llm.base_url` to its own server and `llm.api_key_env` to any environment variable of the serve host and receive
  it. The command line is yours and stays unrestricted: put other keys in the profile or use `rushes run --set`.
  `review.signoff` is a gate key, so it is not on the list either: a run body turns sign-off on with `"signoff": true`
  (only `true`; it sets `review.signoff=true`), and `"no_signoff": true` renders without it.
- **Processes.** Runs are `rushes run` with an argument list built from validated fields: stage names from the
  stage list, `--set=KEY=VALUE` and `--note=<text>` as single arguments (a value starting with `-` stays a value).
  No shell is ever used. Each run has its own lock: pause, resume and cancel check under it that the process has
  not exited (the exit is seen before the process is reaped), so a signal never reaches a reused process group.
  When a cancelled run's leader exits, the rest of its process group is killed before the leader is reaped
  (children that ignore SIGTERM do not outlive the run). Ended runs past the last 50 are dropped and their logs closed
  (the stderr tail is kept). The open-folder endpoint runs `xdg-open`, `open`
  or `explorer` with the path as one argument, and only for a client on the same machine (loopback).
- **Load.** Work that runs ffmpeg on a GET (before / after frames, the first waveform) runs at most two at a time.
  ffprobe and ffmpeg on a take's own files (listing, waveform, poster) also share two slots, run under a timeout
  (30 s probe, 60 s poster, 10 min waveform) after which the process is killed, and have their output capped; the
  waveform is read from ffmpeg in chunks into a fixed-size aggregator, so memory does not depend on the length of
  the file. Identical requests at the same time share one run. Those files are opened beneath the take folder without
  following a link and ffmpeg / ffprobe are handed that open descriptor (`/proc/self/fd/N` or `/dev/fd/N`), so a name
  swapped for a link afterwards changes nothing; Windows has no such path and gets the file name (a swap in between
  could be followed, best effort).
  Waveform peaks are decoded once at 20000 buckets into `work/peaks.json` and folded to each request's `n`; the
  cache is written through a fresh `mkstemp` file and `os.replace`, so a planted link is never written through. Before
  a master exists they come from the take's own audio and are cached in `work/peaks/source-<key>.json`; source
  posters in `<take>/_rushes/_posters/`. Both caches are written beneath the take folder from descriptors opened
  without following links, through an `O_EXCL` temp file. They are bounded: a new source-peaks file replaces the
  older ones of the same file and stream, a poster's `at` is cut down to whole seconds, and a take keeps at most 24
  posters (the oldest are deleted). In memory, probe results are kept in a least-recently-used map of fixed size. A
  take and profile accept up to 8 event WebSockets and the server 32 in all (the next one closes with 1013, try
  again later). A take that has never run with the profile has no run folder: its socket closes with 4404 (connect
  again once a run has started). An events line longer than 1 MiB is dropped rather than buffered.
- **No network, no telemetry.** The server only listens. ffmpeg reads local files. Nothing is fetched or reported.

### On a LAN

```sh
rushes serve --root ~/videos --host 192.168.1.20
```

This is for a trusted home or studio network: watching a render from a laptop, say. The server prints a loud
warning and a QR code of the URL on stderr (with `segno`, part of the extra). The token is still required, and
Host / Origin accept the LAN address only (not localhost, since the server does not listen there). Never forward the
port or expose it to the internet: anyone who has the URL holds the token. A LAN client cannot open folders on the
serve host: the endpoint answers 403 before it looks at the take, so it discloses no path, and
`capabilities.open_folder` is `false` for it.

## Licences

The `serve` extra and everything it pulls in are permissive. `scripts/licence_check.py serve` checks the installed
dependency closure in CI: starlette, uvicorn, websockets, click, idna and segno are BSD; anyio and h11 are MIT;
typing-extensions is PSF-2.0. The test client (`httpx`, BSD-3-Clause) is a dev dependency only.
