# Source cards (`cards`)

The experimental, off-by-default `cards` stage floats a named source over the edit for the sentence that cites it.
The capture is tilted 3--6 degrees over a blurred, dim A-roll plate, with a word-timed marker and a publisher/path/date caption.
Each card is a stable, vetoable `card:` decision.

Install browser support for local HTML and network captures:

```bash
pip install 'rushes[cards]' && playwright install chromium
```

Supplied screenshots do not need Playwright. Missing browser support emits a warning with that exact installation fix;
it does not silently omit browser-backed cards.

## Choose local or network material

Every explicit source has a transcript `phrase` (or `trigger`) and an HTTP(S) URL used as its stable identity and caption.
Add one local `html` or `screenshot` path to use offline material. If neither is present, Rushes captures the URL from
the network. Directly spoken HTTP(S) URLs are network sources.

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
  { phrase = "the release notes", url = "https://example.com/releases" },
]
```

Profile paths are relative to the profile file; paths in `edits.json` are relative to the take folder. The same source
objects may be placed under `cards` in `edits.json`. Local material paths are not GUI safe-set keys.

Each match is sentence-bounded and clamped to `min_s`--`max_s`. The take's own screen recording is never turned into a
source card. The registered card box makes captions, later graphics, and camera moves avoid it.

## Local capture

A local HTML card opens from `file://` in a fresh Chromium context with JavaScript and service workers disabled.
Rushes parses the page without walking its directory and permits only the HTML file and the bounded set of referenced
stylesheets, images, SVGs, and fonts whose resolved paths remain inside that file's folder. Host/UNC file URLs,
dotfiles, unreferenced files, paths outside the folder, network URLs, and unsupported extensions are refused.
Resource-hint links are removed before loading.

The browser has QUIC, WebRTC, DNS prefetch, preconnect, speculative loading, and direct network resolution disabled.
It is pointed at a closed loopback proxy. On Linux Rushes also tries a user and network namespace; if namespaces are
unavailable, local capture continues behind the closed proxy and records that fallback warning in the card reason.
On non-Linux systems local capture uses the same closed-proxy containment and records the warning. Local HTML remains
available off Linux.

A supplied screenshot is validated and copied locally. Because it has no DOM text positions, its marker sweeps along
a deterministic strip near the lower edge. Screenshots never launch Chromium.

## Network capture and containment

Network capture is experimental, Linux-only, and disabled unless `cards.enabled = true`. A cache miss on another
platform is skipped with `network capture needs Linux in this release`; local HTML and screenshot cards still work.

Chromium runs without a usable network path inside a user and network namespace, behind a closed proxy, under a
subreaper supervisor that kills and reaps the worker's descendants. Chromium never fetches a page itself. Each HTTP
request is handed to the Python h11 transport, which resolves DNS in a killable child, accepts only effectively global
unicast addresses and ports 80/443, pins the socket to the validated address, revalidates every redirect hop, and sends
only identity encoding. Request credentials and response cookies/authentication headers are stripped; resource hints
are removed before fulfillment.

Each response, including raw framing and headers, is limited to 5 MB; all responses for one card share a 15 MB budget.
Resolution, fetching, navigation, bounded DOM inspection, and the screenshot share a 30-second wall-clock deadline.
A successful capture is cached by query- and fragment-free URL plus date. A page whose cited phrase cannot be located
is skipped instead of drawing a misleading highlight.

## Review and outputs

Rejecting a card writes a `{url, t, hide}` veto while preserving its source mapping. The stage writes `work/cards.json`,
local captures and alpha clips under `work/cards/`, daily network captures in the user cache, and registrations in
`work/overlays.json`. The edits, feedback, and review-pack flow is the same for local and network cards.
