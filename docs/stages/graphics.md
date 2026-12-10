# graphics

**Layer:** picture (after skin, before captions). Off by default (`[graphics] enabled = false`); on in `screen-tutorial` (the lower third, chapter cards off).

## What it does

Designed cards over the picture: a lower third at the first sentence, a link card when a registered phrase is spoken,
a chapter card at each chapter, an optional silent subscribe-and-bell click and an end card over the last seconds, plus any card the edits file asks for
(`overlays`: `{sid, kind, params}`). Each card is rendered once as an alpha clip and composited by the render; the
browser never touches camera or screen footage (ADR 0008).

1. **Cues** in output time, snapped to the output frame grid. A card lasts `graphics.hold` seconds, clamped to its
   template's hold window and to the end of the video. Link cards appear at most once per link and at least
   `graphics.min_gap` seconds apart; a mention that comes too soon waits for that link's next mention. Addresses are
   shown without their scheme.
   The subscribe cue appears exactly once when `graphics.subscribe = true`: at the end of the first sentence with
   salience at least 0.7 after 20% of the runtime when `work/salience.json` is present, otherwise at the sentence end
   or speech pause nearest 30%. If its three-second window meets B-roll, a chapter card or another graphic, it advances
   to the first clear sentence end or pause. Its whole window stays outside the first and last 15 seconds; a video too
   short to do that records a skip reason. The on-screen clicks are always silent and never become SFX events.
2. **Placement**: the template's anchors (corners, best first) are tried in order; the first box (title-safe margins)
   that overlaps neither a face from the analyze face track during the card's window nor any overlay registered by
   another stage or an earlier card wins. A card with no clear box is skipped with the reason.
3. **Render**: the `graphics` port renders the template at the box's pixel size: ProRes 4444 with alpha holding exactly
   the cue's frames at the output rate. The clip goes to `work/graphics/<id>.mov` and the box to
   `work/overlays/graphics.json` (z 20), which the render composites (PTS-shifted, output time) and captions avoid.

## Templates

`<kind>/<style>` folders with `index.html` and `params.json` (`rushes/data/templates`): `lower-third/clean`,
`link-card/clean`, `chapter-card/clean`, `end-card/clean`, `subscribe/clean`. Text comes from parameters with neutral defaults; fonts from
the brand (`brand_values.font` + `font_dir`) or the bundled Inter (OFL-1.1, `rushes/data/fonts/OFL-inter.txt`); the
accent colour from `brand_values.accent_color` (kept out of a template that paints text in the accent when it would
read under 4.5:1 on the template's surface). A brand's own template folder (DESIGN `templates_dir`, shadowing built-ins
by name) is supported by `rushes.templates.resolve(name, extra)` but not wired yet: the brand file has no
`templates_dir` key in this release, so the stage uses the built-ins. Motion follows cut-the-curve: the surface and
text reveal as one grouped arrival (all text/detail begins within two frames of the surface, so no empty card is
shown), using `power4.out`, travel 3.5-6.5 % of the frame height by weight, and blur falling from 10 px on text and
18 px on surfaces. Exits are the mirror (`power4.in`, the same
distance onward, cut at peak velocity). On exit the whole card moves as one group: the `data-exit` wrapper travels the
heavy weight's distance with `power4.in` and blurs to the text peak; the clip's last frame is mid-exit.

**Template lint** (run on every template the stage uses; fails the stage): no `http(s)://` or protocol-relative
reference anywhere, local references stay in the folder, fonts are `var(--font)` or declared, the composition root is
there, arrival eases `power4.out`/`expo.out`, exit `power4.in`, no linear easing, per-part arrivals 0.08-0.30 s, exits
0.15-0.45 s, overlap 1-2 frames, travel at most 12 % of the frame, blur at most 10 px on text and 20 px on surfaces
(18-20 px on a full-frame surface), an exit wrapper (`data-exit`), text contrast at least 4.5 against the surface over
black and white (the accent too when the template paints text in it).

A render that comes back more than one frame short fails the stage (`gate_failed`); one frame short is padded with a
fully transparent frame, never a copy of the card.

QA samples each graphics cue at its intro, midpoint and outro. `overlays_not_blank` rejects a visible box whose inset
has neither text/detail edges nor variance; a hands-off run trims blank edge frames (or drops a blank midpoint cue),
re-renders from graphics onward and checks once more.

## Why this tool

- **HyperFrames** 0.10.25 (Apache-2.0): HTML and CSS seeked frame by frame in headless Chrome, alpha output.
  Installed pinned by `rushes tools install hyperframes` from the committed lockfile
  (`rushes/data/node/hyperframes/package-lock.json`, `npm ci --ignore-scripts`) into
  `~/.cache/rushes/node/hyperframes@0.10.25`, with chrome-headless-shell 158.0.8127.107 checked against the folder
  digests HyperFrames pins. That command is the only network use; `rushes run` never installs or downloads. Every call
  sets `HYPERFRAMES_NO_TELEMETRY=1`, `DO_NOT_TRACK=1`, no update check, no auto-install, a page restricted to the local
  render server, and keeps HyperFrames' config, history and locks inside the install folder. Rushes never runs
  `npx <pkg>@latest` or the cloud, share, auto, publish or transcribe commands. Its dependency tree is permissive except
  sharp's prebuilt libvips (LGPL-3.0), loaded only inside the HyperFrames process.
- Needs Node 22.19 or newer: `node` on `PATH`, or `RUSHES_NODE=/path/to/node` (recorded at install).

Alternatives: Remotion 4.x (plugin only, source-available), Playwright stills (thumbnails fallback).

## Profile keys it reads

`[graphics]`, `brand_values`, `render.width`, `render.height`.

| Key | Default | Meaning |
|---|---|---|
| `graphics.enabled` | `false` | Turn the stage on. |
| `graphics.engine` | `"graphics/hyperframes"` | Graphics engine. |
| `graphics.style` | `"clean"` | Style for rule cues (`<kind>/<style>`). |
| `graphics.lower_third` | `{ template = "lower-third/clean", at = "first_sentence", title = "", subtitle = "" }` | Empty title: the brand name; empty template or `at = "off"`: none. |
| `graphics.link_cards` | `true` | Link cards for phrases in `graphics.links`. |
| `graphics.links` | `{}` | Spoken phrase -> `{ label, url }`. |
| `graphics.chapter_cards` | `true` | A card at each chapter after the first. |
| `graphics.subscribe` | `false` | One silent three-second subscribe-and-bell click after value has landed. |
| `graphics.end_card` | `{ template = "", title = "", subtitle = "" }` | End card (off while template or title is empty). |
| `graphics.min_gap` | `20.0` | Seconds between link cards. |
| `graphics.hold` | `5.0` | Seconds a card stays. |

## Inputs and outputs

- Input: `work/edl.json`, `work/words.json`, `work/sentences.json`, optional `work/salience.json`, `work/broll.json`, `work/analysis.json`, `<take>/edits.json`, other
  stages' `work/overlays/<stage>.json`, the templates, the bundled fonts and the brand's `font_dir` files.
- `work/graphics.json` (`rushes.graphics/1`): each card (template, text, frames, box, clip) and each skipped cue with
  its reason. `work/graphics/<id>.mov`: the clips. `work/overlays/graphics.json`: the boxes.

## How to drive it

```
rushes tools install hyperframes          # once: the pinned install (network)
rushes tools status hyperframes
rushes run <take> --set graphics.enabled=true --set graphics.subscribe=true --only graphics render
```

## How to update the tool

A new HyperFrames pin changes `HYPERFRAMES_PIN`, `CHROME_PIN` and `CHROME_DIGESTS` in `rushes/tools.py` and the
lockfile, and must pass the `node` golden test (`tests/golden/graphics_lower_third.png`, SSIM >= 0.98).
