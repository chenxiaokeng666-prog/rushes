# publish

**Layer:** none. `publish` is a separate command, not a pipeline stage, and it never runs as part of `rushes run`.

## What it does

Uploads the passed master (or one of the shorts) to YouTube, then sets the thumbnail, uploads the SRT caption track, and adds the video to a playlist if the profile names one. Privacy is private by default. It is always sent explicitly and always read back from YouTube after the upload.

## v0.1 status

**Full for YouTube.** Other platforms (TikTok, Instagram Reels, LinkedIn, Vimeo, X) are on the roadmap behind a `Publisher` interface whose default output is a draft or private upload. Each user will register their own developer app per platform.

## Why this tool

- **google-api-python-client** (Apache-2.0) with google-auth-oauthlib is the official client. Uploads are resumable and chunked.
- YouTube's default for an upload with no `privacyStatus` is now public. Rushes therefore never omits it: the body always carries `private`, `unlisted` or `public`. After the insert it re-reads the video's status and raises an error if it differs from what was requested.
- `public` needs `--confirm-public` on the command line, even if the profile says `public`.
- Scheduled publishing (`publish.publish_at`) only works with `private`.
- Titles and descriptions containing `<` or `>` are refused, as is an empty title.
- It refuses to run unless `out/qa.json` passed and `out/meta.json` exists; a failed gate is refused with `kind: gate_failed`.

Not available through the API, so they stay manual: end screens, cards, and Test and Compare thumbnails.

Alternatives:

| Tool | Licence | Note |
|---|---|---|
| youtubeuploader (Go) | Apache-2.0 | Runner-up uploader. |
| Postiz | AGPL-3.0 | Plugin only: reached over HTTP, self-hosted, never imported. |

## Profile keys it reads

`[publish]` (read by `package` and by the command).

| Key | Default | Meaning |
|---|---|---|
| `publish.target` | `"youtube"` | `youtube`, or `none` to only print the request (same as `--dry-run`). |
| `publish.privacy` | `"private"` | `private`, `unlisted` or `public`. `--privacy` on the command line overrides it. |
| `publish.made_for_kids` | `false` | `selfDeclaredMadeForKids`. |
| `publish.synthetic_media` | `false` | `containsSyntheticMedia` (realistic altered or generated content). |
| `publish.paid_placement` | `false` | Declares paid product placement. |
| `publish.publish_at` | `""` | ISO 8601 time for a scheduled publish. |
| `publish.playlist` | `""` | Playlist id to add the upload to. |

## Inputs and outputs

- Input: `out/meta.json`, `out/qa.json`, `out/master.mp4`, and optionally `out/thumbnail_1.jpg` and `out/captions.srt`. With `--short N`, `out/shorts.json` and the Nth clip.
- Output: a line with the video id, the privacy read back and the privacy requested (or JSON with `--json`). `--dry-run` prints the request body and uploads nothing.
- Exit codes: 0 on success, 1 (`gate_failed`) when `out/qa.json` says the master failed its gates, 2 when there is no finished run or no shorts, 4 (`publish_refused`) when the upload is refused or the privacy read-back differs.

## Setup

Rushes does not ship OAuth credentials. Use your own Google Cloud project.

1. Install the extra: `pip install "rushes[publish]"`.
2. In your Google Cloud project, enable the YouTube Data API v3 and create an OAuth client of type "Desktop app". Download the client JSON.
3. Set `RUSHES_YOUTUBE_CLIENT_SECRETS` to that file's path.
4. Run a publish once. It prints a URL, you approve access in a browser, and the token is cached at `RUSHES_YOUTUBE_TOKEN` (default `~/.config/rushes/youtube-token.json`, mode 0600).

Credentials are never stored in profiles. Use `--dry-run` first. If the OAuth app is unverified, uploads from the API may be locked private by YouTube until the project passes its audit, which is a Google policy rather than a Rushes setting.

Quota: the thumbnail call costs 50 units, the caption upload 400 and a playlist insert 50, on top of the video insert. Check your project's daily quota before batch uploads.

## GPU and hardware

None. The upload is network-bound.

## How to drive it

```
rushes publish <take> --profile talking-head --dry-run
rushes publish <take> --profile talking-head
rushes publish <take> --profile talking-head --privacy unlisted
rushes publish <take> --profile talking-head --privacy public --confirm-public
rushes publish <take> --profile talking-head --short 1
```

The profile you pass must match the one used for `rushes run`, because it decides which output folder is read.

## How to update the tool

Registry ids: `google-api-python-client`, `postiz` (plugin).

```
rushes deps check google-api-python-client
rushes deps bump google-api-python-client
```
