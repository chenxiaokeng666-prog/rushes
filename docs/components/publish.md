# publish

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## google-api-python-client (YouTube Data API v3)

- **Tier:** core
- **Licence:** Apache-2.0
- **Pinned:** `2.204.0 (+ google-auth-oauthlib 1.5.0)`  **Update source:** `pypi:google-api-python-client`
- **Repo:** https://github.com/googleapis/google-api-python-client  **Home:** https://developers.google.com/youtube/v3
- **Install:** `pip install google-api-python-client google-auth-oauthlib`
- **Used by:** publish, analytics  **Formats:** all  **Hardware:** cpu
- **Fallback:** porjo/youtubeuploader (Apache-2.0 Go binary, v1.25.5)

As of Nov 2026 privacyStatus defaults to PUBLIC if omitted and unverified projects are no longer forced private: always send privacyStatus=private explicitly and read it back. videos.insert has its own 100/day bucket; thumbnails.set 50, captions.insert 400, playlistItems.insert 50; status.publishAt for scheduling (private only); containsSyntheticMedia write-only; hasPaidProductPlacement must be set. End screens, cards and Test & Compare are Studio-only (no API).

## Postiz (multi-platform scheduler)

- **Tier:** plugin (flags: agpl)
- **Licence:** AGPL-3.0
- **Pinned:** `v2.26.2`  **Update source:** `github:gitroomhq/postiz-app`
- **Repo:** https://github.com/gitroomhq/postiz-app  **Home:** https://postiz.com
- **Install:** `optional plugin, self-hosted Docker bound to 127.0.0.1, talked to over HTTP only`
- **Used by:** publish, repurpose  **Formats:** vertical, all  **Hardware:** cpu
- **Fallback:** per-platform official APIs (TikTok Content Posting, Instagram Graph Reels, LinkedIn Videos, X v2 media, Vimeo tus)

Covers TikTok/Reels/LinkedIn/X/YouTube etc. Each user needs their own approved developer app per platform; TikTok unaudited clients post private only; Instagram needs a publicly reachable video URL (conflicts with no-exposure setups).

