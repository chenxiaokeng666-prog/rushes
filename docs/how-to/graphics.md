# Add a lower third, link cards and an end card

Goal: designed cards over the video (your name or topic at the start, a card when you mention a link, an end card)
that animate cleanly, never cover your face, the camera overlay or the captions, and use your brand's font and colour.

## 1. Install the renderer once

Cards are HTML templates rendered frame by frame by HyperFrames in headless Chrome, as clips with an alpha channel.
It needs Node 22.19 or newer.

```bash
rushes tools install hyperframes      # the pinned install from the committed lockfile: the only network step
rushes tools status hyperframes
```

No Node 22.19 or newer (Debian 13 ships Node 20)? The install offers to fetch a pinned private Node, checked against
its sha256 from nodejs.org, into `~/.local/share/rushes/node/<version>` (`$XDG_DATA_HOME/rushes/node/...` when
`XDG_DATA_HOME` is set; `RUSHES_DATA` moves the whole folder), and uses it from then on. `--yes` fetches
without asking (scripts, no terminal); without a terminal and without `--yes` it stops and prints the command:

```bash
rushes tools install hyperframes --yes
```

Your own Node elsewhere? Set `RUSHES_NODE=/path/to/node`; it always wins. HyperFrames always runs with telemetry and
update checks off and can only load files from the template folder. With graphics on but HyperFrames not ready, a run
warns (a `notice` event with the fix) and skips the cards with the reason; `rushes doctor` shows the same.

## 2. Turn graphics on

`screen-tutorial` has graphics on with the lower third. For any other profile:

```toml
[graphics]
enabled = true
subscribe = true
lower_third = { template = "lower-third/clean", at = "first_sentence", title = "Measuring a warming world", subtitle = "Part 2" }
end_card = { template = "end-card/clean", title = "Thanks for watching", subtitle = "" }

[graphics.links]
"the docs" = { label = "Read the docs", url = "https://example.org/docs" }
```

- **Lower third**: shown at the first kept sentence for `graphics.hold` seconds (5 by default). An empty title uses the
  brand's name; no title and no brand means no lower third (recorded as skipped). `at = "off"` turns it off.
- **Link cards**: when a phrase in `graphics.links` is spoken, a card shows the label and the address (without
  `https://`). Each link appears at most once, at least `graphics.min_gap` seconds after the previous card; a mention
  that comes too soon waits for the next one.
- **Chapter cards**: one at each chapter after the first (`graphics.chapter_cards`, off in `screen-tutorial`).
- **Subscribe + bell**: `graphics.subscribe = true` adds one subtle, silent three-second click animation. It follows
  the first salient sentence after 20% when `work/salience.json` is available, or a sentence end or pause near 30%,
  and moves later to avoid B-roll and other graphics. It is skipped with a recorded reason if it cannot stay outside
  the first and last 15 seconds. It never triggers a sound effect.
- **End card**: over the last seconds while its template and title are set.

Add a card at a specific sentence without touching the profile with `edits.json`:

```json
{"overlays": [{"sid": 7, "kind": "link-card", "params": {"label": "Source code", "url": "https://example.org/code"}}]}
```

## 3. Brand it

```toml
# brand.toml (the profile says brand = "brand.toml")
[brand]
name = "My Show"
font = "Inter"
font_dir = "fonts"          # the font files; without them the bundled Inter (OFL) is used
accent_color = "#F2C14E"    # kept off text where it would read under 4.5:1
```

The same font is used by the thumbnails, so cards and thumbnails match.

## Where cards go

Each card tries its template's anchors, best corner first, and takes the first title-safe box that overlaps neither
a face (from the analyze face track during the card's window) nor any box another stage registered (the camera
overlay, earlier cards). A card with no clear box is skipped with the reason in `work/graphics.json`. Captions then
choose a baseline clear of the cards, and qa's `overlay_captions` and `overlay_overlap` gates check the master.
Every placed card, including the subscribe cue, is a vetoable review-pack decision with its placement reason. Graphic
feedback can change `time` (output seconds) to move it while retaining the original decision anchor.

Every template is linted before it is used: no remote references, the motion rules (eased arrivals and exits, short
overlaps, limited travel and blur) and text contrast of at least 4.5:1.

Reference: [stages/graphics.md](../stages/graphics.md) (templates, motion rules, keys), the brand file in
[profiles.md](../profiles.md).
