# 0008: HyperFrames renders graphics and thumbnails: pinned, local only, telemetry off, out of process

## Status
Proposed.

## Date
2026-12-09

## Context
**Graphics** (lower thirds, link cards, chapter cards, end cards) and **Thumbnails** need real typography: outside
strokes, stacked shadows, gradient text, alpha-following drop shadows, text tucked behind a cut-out subject. PIL cannot
do this well; the predecessor pipeline already moved thumbnails to HTML in headless Chromium. Candidates: HyperFrames
(Apache-2.0, HTML/CSS/GSAP seeked frame by frame in headless Chrome, alpha output), Remotion (source-available, free
only for small teams, 5.0 licence changes pending), Revideo (MIT, telemetry on by default, low activity), plain
Playwright (Apache-2.0, stills only). Hands-on evaluation of HyperFrames 0.10.25 (2026-12-08): overlays, captions and
a 1280x720 thumbnail rendered cleanly; 4K full-frame rendering ran about 4x slower than real time on CPU; telemetry is
on by default (PostHog), its skills call unpinned `npx hyperframes@latest`, some commands upload audio to the vendor,
and it ships about 3.5 releases a day on 0.x.

## Decision
- HyperFrames is the default engine of the `graphics` and `thumbnail_render` ports (ADR 0004), used **only** to render
  alpha overlay clips (ProRes 4444 `yuva444p10le` or VP9 WebM `yuva420p`) and PNG stills. ffmpeg composites them; the
  browser never renders camera or screen footage.
- It is installed **pinned** into a Rushes-managed folder (`~/.cache/rushes/node/hyperframes@<pin>` with a committed
  `package-lock.json`), invoked through that folder's binary, never through `npx <pkg>@latest`. `rushes doctor`
  checks Node >= 22.19 and the pin.
- Every invocation sets `HYPERFRAMES_NO_TELEMETRY=1` and `DO_NOT_TRACK=1`; Rushes never calls `cloud`, `auto`,
  `share`, `transcribe --engine heygen` or any command that uploads media. Fonts come from the **Brand**'s font folder
  or bundled OFL fonts; templates must not reference CDNs (a template lint fails on any `http(s)://` asset URL).
- Templates are Rushes-owned HTML files (Apache-2.0) with a small parameter schema; the vendored HyperFrames skills
  stay as agent doctrine only.
- Playwright (Apache-2.0) with a pinned Chromium is the fallback `thumbnail_render` engine (stills only), so a machine
  without Node 22 still gets thumbnails. Remotion is a plugin only, pinned to 4.x.
- Motion follows the cut-the-curve rules (mirrored power4 eases at seams, partial travel about 12 % of the frame,
  10 px blur on text and 18-20 px on full-frame surfaces, binary-opacity waterfall entries); the template lint checks
  the eases and durations it can read.

## Alternatives considered
- **Remotion**: mature and fast, but source-available with a headcount threshold and pending 5.0 changes. Plugin only.
- **Revideo / Motion Canvas**: permissive, but lower activity (Motion Canvas stale since 2024-12) and Revideo needs its
  telemetry turned off too. Rejected as default.
- **Satori / Takumi**: fast, no browser, but a CSS subset (stroke and blur support incomplete). Kept as a future fast
  path for simple stills.
- **Draw graphics with ffmpeg drawtext**: no dependency, but poor typography and no easing. Rejected.

## Consequences
- Node 22.19+ becomes an optional system dependency (only for graphics and the best thumbnails).
- A nightly pin bump of HyperFrames must pass the golden graphics renders pixel-compared (SSIM >= 0.98) before merge.
- If HyperFrames' licence or behaviour changes, the port lets Playwright or a plugin take over without touching stages.
