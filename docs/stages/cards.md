# Source cards (`cards`)

The experimental, off-by-default `cards` stage captures a named external web page and floats the capture over the edit for the sentence
that names it. The page is tilted 3--6 degrees with a soft shadow. The lower picture layers become a blurred, dim
plate, while a yellow marker sweeps across the cited phrase in time with the spoken words. A monospace caption credits
the publisher, path and page date.

It is experimental and off by default. Install its browser support explicitly:

```bash
pip install 'rushes[cards]' && playwright install chromium
```

When that extra or browser is unavailable, the stage emits a warning notice containing that exact fix and writes no
cards. It never skips silently.

External network capture is Linux-only in this release, where the browser supervisor can contain and reap the whole
process tree. On other platforms a cache miss is skipped with `network capture needs Linux in this release`. Existing
daily capture-cache screenshots and local HTML/screenshot-based graphics still render without a network fetch.

## Choose sources

Directly spoken `http://` and `https://` addresses are detected. Phrases such as “on the repository”, “the paper”, or
“this article” need an explicit mapping because Rushes does not guess which external page the speaker meant:

```toml
[cards]
enabled = true
tilt_deg = 4.5
min_s = 3.0
max_s = 6.0
accent = "#e7c85b"
sources = [
  { phrase = "the field note", url = "https://example.com/notes/field" },
  { trigger = "on the repository", url = "https://example.com/repo" },
]
```

The same `{phrase, url}` or `{trigger, url}` entries may be put in `edits.json` under `cards`. Profile `sources` is not
a GUI safe-set key because it carries arbitrary URLs; the other five keys are.

Each match is bounded by its sentence and clamped to `min_s`--`max_s`. A source card is an opaque picture interval for
camera-move planning: the A-roll remains underneath only as the blurred plate, and the user's own screen recording is
never tilted or turned into a card. The registered card box also makes caption and later graphics placement avoid it.

## Capture and privacy

The stage launches a fresh incognito browser context with no saved state, clears cookies, requests dark mode, and uses
a 1920x1080 viewport at device scale 2. JavaScript and Chromium's preconnect, prefetch, DNS-prefetch and speculative
loading paths are disabled. Every HTTP request is resolved to public addresses and fetched by the IP-pinned Python
fetcher, including each redirect hop; Chromium receives only the bounded response. Request credentials and response
authentication/cookie headers are discarded. A successful capture is cached by the query- and fragment-free URL and
the current date.

Each response, including its headers and any Python-decoded content encoding, is limited to 5 MB; all responses for a
card are limited to 15 MB. Navigation, screenshots and bounded DOM inspection share one 30-second card deadline.

The browser finds the trigger phrase in visible page text with a fuzzy token match and returns each word's rectangle.
Those rectangles become the marker sweep. A page where the phrase cannot be located is skipped with a warning rather
than drawing a misleading highlight.

## Review and outputs

Every placed card is a stable, vetoable `card:` decision in the review pack. Its reason includes both the trigger
phrase and URL. Rejecting it writes a `{url, t, hide}` entry to `edits.json`; re-running the stage removes that one
card while leaving the explicit source mapping intact.

The stage writes `work/cards.json`, rendered alpha clips under `work/cards/`, captures in the daily user cache, and
entries in `work/overlays.json`. The source capture is an external page only: B-roll and the take's screen recording
continue through their own stages unchanged.
