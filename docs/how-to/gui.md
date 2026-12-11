# Open the Rushes studio in your browser

`rushes serve` starts the web studio: watch a run stage by stage, see what the agent is considering and deciding,
shape the cut, captions and look, then sign off. Everything stays on your machine.

## Start it

```bash
pip install "rushes[asr,serve]"
rushes serve --root ~/Videos/takes --open
```

- `--root` is the folder whose subfolders are takes (default: the current folder).
- `--open` opens your default browser on the session URL. Without it, copy the URL from the
  `rushes serve: http://127.0.0.1:<port>/?t=...` line.
- `--port` picks a fixed port (default: a free one).

The URL carries a session token; the browser swaps it for a cookie on the first visit. Rushes keeps one private token
per served root, so restarting the server does not sign the browser out. Use `rushes serve --new-token` to rotate it;
all running servers for that root notice the rotation and reject the old token. Anyone who learns a bearer token keeps
access until you rotate it, so treat the printed URL as a credential.

## Start a new project

The home page lists your projects (each is a folder under `--root`) with what state each one is in and the next step.
Press **New project** (or `N`):

1. **Name** it: Rushes makes a folder with that name under the root.
2. **Add footage**: drop video or audio files on the page, or copy them into the folder it shows (**Copy path**). Files
   appear as they arrive; a file still being copied shows as *copying*.
3. **Pick a profile**, or **Make your own** by answering a few questions (it is saved for every video after this one).
4. **Start run**, then watch it stage by stage and review each decision.

In a source checkout, **Try the example** adds the bundled CC0 sample take. The theme switch in the header toggles
between dark and light.

At the top of a run, the pipeline is a graph built from the stages' real dependencies. Parallel stages share a
branch, joining again before their dependant; every node says queued, running (with percent, speed and ETA), done,
cached, skipped or failed. Select a node for its device, time and re-run action. On a phone the same graph runs
vertically, so it never disappears off the right edge. A one-stage re-run still summarizes the whole pipeline (for
example, *26 stages: 25 cached, 1 re-run*) instead of pretending the pipeline contains one stage.

**Hands-off** is the default and runs straight through. **Guided** stops wherever the profile's `review.signoff` says;
**Hands-on** stops for the cut, look and package. The sentence under the control resolves that choice for the current
profile; **What's this?** opens the full sign-off guide.

## Open it from another computer on your network

Rushes listens on 127.0.0.1 only, unless you pass this machine's private LAN address:

```bash
rushes serve --root ~/Videos/takes --host 192.168.1.20
```

It prints a QR code and this warning:

> rushes serve is listening on your local network. It is for a trusted LAN only: never forward this port or expose
> it to the internet. Anyone with the URL (it holds the token) can run and read your takes.

`0.0.0.0`, host names and public addresses are refused. Large camera files are streamed with HTTP range requests, so
the browser on the other machine can scrub without copying the take.

## Use it on a phone or tablet

Open the same private LAN or tailnet URL. The header stays at the top, the run cards form one non-overlapping column,
and the timeline accepts finger scrubbing, horizontal swipes and a two-finger pinch. **Agent** and **Decisions** open
as bottom sheets, leaving the preview usable. Buttons and editing grips are at least 44 px.

Use the browser's **Add to Home Screen** action for a standalone window. Rushes supplies a web app manifest and safe
area spacing for notches and home indicators. It does not install a service worker or cache footage for offline use:
the browser always reads current private data from `rushes serve`.

## Arrange the picture by hand

In the review view, **Arrange** shows a grip on everything you can move. Drag it with a finger, a pen or the mouse,
or focus it (Tab) and use the arrow keys (on the band and a crop, Shift takes bigger steps). Every grip is at least 44 px.

| What | How | What it changes |
|---|---|---|
| The webcam | drag it toward a corner; it snaps to the nearest one. Its handle, or two fingers, resize it | the camera overlay's `corner` (when this build takes `camoverlay.corner`; otherwise it stays on its side) |
| Graphics and lower thirds | drag to move; they snap to the places the card can take | the card's placement |
| The captions band | drag the band's pill up or down | `captions.position`, for this take |
| A punch-in or push-in | seek into it, then drag the crop to move it, pinch (or the wheel, or `+` / `-`) to zoom | the move's framing: centre and scale |
| The preview | pinch or Ctrl+wheel to zoom, two fingers to pan; `0` or the zoom label fits it again | nothing: only your view |

A change shows at once on the picture and joins the proposed edits. **Apply and re-run from <stage>** saves your
feedback, applies it and re-runs from the earliest stage it touches (for example `captions` for the band, `moves`
for a crop). The same feedback can be written by hand: see [Give feedback on a draft](feedback.md).

## If the page says the UI is not built

A pip-installed Rushes ships the built studio. In a source checkout, build it once (Node 22 or newer):

```bash
cd ui && npm ci && npm run build
```

or point `--ui` (or `RUSHES_UI_DIR`) at a built `dist` folder.

Building a wheel (`uv build`) runs the same two npm steps with a private npm cache (`~/.cache/rushes-npm`, or under
`XDG_CACHE_HOME`), so a `~/.npm` holding root-owned files from an earlier `sudo npm` cannot fail it. Your own
`npm_config_cache` is respected. If npm still fails, the build names the fix: `npm_config_cache=<a folder you own> uv
build`, or `sudo chown -R $USER ~/.npm`.
