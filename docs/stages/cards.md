# Source cards (`cards`)

The experimental, off-by-default `cards` stage floats user-supplied source material over the edit for the sentence
that names it. The source is tilted 3--6 degrees with a soft shadow; the lower picture layers become a blurred, dim
plate; a marker sweeps in time with the spoken source phrase; and a monospace caption credits its publisher, path and
date.

The rc3 fallback performs no network capture. It accepts only a local HTML file or a screenshot image supplied by the
user. A source without either file is skipped with a warning notice. Network capture is planned to return in a later
release.

Local HTML rendering needs the optional browser support:

```bash
pip install 'rushes[cards]' && playwright install chromium
```

Screenshots do not need Playwright. When an HTML source is selected but browser support is unavailable, the stage
emits a warning notice containing that exact installation fix and skips only the HTML cards.

## Choose sources

Every source keeps an HTTP(S) URL as its stable name and caption; rc3 never opens that URL. Give it a transcript
`phrase` (or `trigger`) and exactly one local material path:

```toml
[cards]
enabled = true
tilt_deg = 4.5
min_s = 3.0
max_s = 6.0
accent = "#e7c85b"
sources = [
  { phrase = "the field note", url = "https://example.com/notes/field", html = "sources/field.html" },
  { trigger = "on the repository", url = "https://example.com/repo", screenshot = "sources/repo.png" },
]
```

Profile paths are relative to the profile file; paths in `edits.json` are relative to the take folder. The same source
objects may be put in `edits.json` under `cards`. Source paths are deliberately not GUI safe-set keys. A legacy
`{phrase, url}` mapping and a directly spoken URL are still detected, but without supplied local material they produce
a clear skip notice and no network attempt.

Each match is bounded by its sentence and clamped to `min_s`--`max_s`. A source card is an opaque picture interval for
camera-move planning: A-roll remains underneath only as the blurred plate. The registered card box makes captions and
later graphics avoid it. The take's own screen recording is never turned into a card.

## Offline rendering

HTML opens as `file://` in a fresh Chromium context with JavaScript and service workers disabled. Chromium routing
allows the main file and subresources only when their resolved paths stay inside that HTML file's directory. All other
requests, including every network scheme and local paths outside that directory, are blocked. The capture is rendered
at a 1920x1080 viewport and device scale 2. The browser finds the trigger phrase in visible page text and uses its word
rectangles for the timed marker; if the phrase is absent, that card is skipped.

A supplied screenshot is copied and validated locally. Because it has no DOM text positions, its word-timed marker
sweeps along a narrow strip near the image's lower edge. Both input forms retain the same tilted card, source caption,
blurred plate, duration and placement behavior.

## Review and outputs

Every placed card is a stable, vetoable `card:` decision in the review pack. Rejecting it writes a `{url, t, hide}`
entry to `edits.json`; re-running removes that one card while leaving its source mapping intact.

The stage writes `work/cards.json`, copied or rendered captures and alpha clips under `work/cards/`, plus entries in
`work/overlays.json`. The edits/feedback/review-pack flow is unchanged.
