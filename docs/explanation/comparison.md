# Rushes compared with other video tools

*As of 2026-12-10.* Products change often; every claim about another product below links to the page it came from, and
we only state what that page says. Where a page was silent we say "not stated" rather than guess. If something is out of
date or wrong, please open an issue with a link and we will fix it.

This page is not a ranking. These tools solve different problems, and for many people one of them is the better
choice. Rushes is a local, profile-driven command-line pipeline that turns raw takes into a finished, quality-checked
video and is meant to be driven by a person or an AI agent. It is pre-alpha software.

## At a glance

| | Rushes | Descript | CapCut | OpusClip | auto-editor |
|---|---|---|---|---|---|
| **Local / offline** | Yes. `rushes run` makes no network call except an LLM endpoint you name or a remote worker you configure ([SECURITY.md](../../SECURITY.md)) | Desktop app for macOS and Windows ([1](https://www.descript.com/download)); offline use not stated | Desktop, online, tablet and mobile products ([2](https://www.capcut.com/)); offline use not stated | Hosted service: takes video links and publishes to social platforms ([3](https://www.opus.pro/)) | Yes. Command-line program (Windows, macOS, Linux) ([4](https://auto-editor.com/installing)) |
| **Price** | Free | Free plan (watermarked 720p export); paid plans from $16 to $24 per person per month for Hobbyist, depending on billing period (the page does not label which is which) ([5](https://www.descript.com/pricing)) | Free plan; Pro $19.99/month or $179.99/year ([6](https://www.capcut.com/pricing)) | Free plan; Starter $15/month, Pro $29/month ([7](https://www.opus.pro/pricing)) | Free |
| **Open source** | Apache-2.0 | No (not stated as open source on the pages read) | No (not stated as open source on the pages read) | No (not stated as open source on the pages read) | Yes, Unlicense / public domain ([8](https://github.com/WyattBlue/auto-editor)) |
| **Scriptable / CLI / agent-drivable** | CLI with a versioned JSON contract; MCP server `rushes mcp` (spike, optional extra) ([docs](agent-sessions.md)) | API and an MCP integration offered; an AI agent ("Underlord") ([9](https://www.descript.com/)) | Not stated on the pages read | Video Editing API, Scheduler API and an MCP connector on the Pro plan ([7](https://www.opus.pro/pricing)) | CLI ([8](https://github.com/WyattBlue/auto-editor)) |
| **Talking-head polish** (cut-out, captions, moves) | Subject matte and background blur, skin evening, captions (running or emphasis), push-ins and punch-ins driven by what is said, camera overlay ([stages](../stages/README.md)) | Captions; Studio Sound (noise removal, voice enhancement); eye-contact correction ([9](https://www.descript.com/)) | Auto captions; background remover ([2](https://www.capcut.com/)) | Auto captions; ReframeAnything keeps moving subjects centred ([3](https://www.opus.pro/)) | Cuts dead space (silence, motionless sections); not described as a caption or cut-out tool on the pages read ([8](https://github.com/WyattBlue/auto-editor)) |
| **Multicam / screen** | Screen recording with a camera overlay placed clear of the action; extra camera and audio files synced automatically. Speaker-driven camera switching is **not** shipped (the `podcast-2cam` profile is a stub) | "Automatic Multicam" is listed as an AI feature ([9](https://www.descript.com/)) | Not mentioned on the pages read ([2](https://www.capcut.com/)) | Not mentioned on the pages read; accepts recordings from Zoom, Riverside and StreamYard links ([3](https://www.opus.pro/)) | Not described on the pages read; exports to Premiere, Resolve, Final Cut Pro, ShotCut and Kdenlive ([8](https://github.com/WyattBlue/auto-editor)) |

## What each does better than Rushes

Being honest about this is the point of the page.

- **Descript** is a collaborative editor with a real-time interface: you edit video by editing a transcript, and you can
  "send a link, get comments right on the video" ([source](https://www.descript.com/)). Rushes has a local studio
  (`rushes serve`) for reviewing and signing off decisions, but no shared, multi-user editing and no transcript-as-timeline
  editor. Descript also offers eye-contact correction and AI templates, which Rushes does not.
- **CapCut** is a full consumer editor with mobile and tablet apps and a large library of one-click templates
  ([source](https://www.capcut.com/)). Rushes has no mobile app and no template marketplace; it ships profiles you
  write and read as text.
- **OpusClip** specialises in turning a long video into short clips. It rates each clip with a Virality Score from 0 to
  99 ([source](https://help.opus.pro/docs/article/virality-score)) and publishes to social platforms in one click
  ([source](https://www.opus.pro/)). Rushes can cut vertical shorts with a deterministic window finder, but it does not
  predict virality and does not post to social platforms (publishing is YouTube only, private by default).
- **auto-editor** is a small, focused, single-purpose program that is fast to learn and exports its cuts to
  Premiere Pro, DaVinci Resolve, Final Cut Pro, ShotCut and Kdenlive
  ([repository](https://github.com/WyattBlue/auto-editor)). If cutting dead
  space is all you need, it is simpler than Rushes. Rushes uses auto-editor as one of its optional cut engines.

## What Rushes is for

- **One profile per video type**, a text file you can version, share and re-run. Change one key and only the stages
  that read it run again.
- **Deterministic first.** Cuts, retake detection, captions, loudness and QA gates are code; a language model is
  optional and only proposes, and code validates.
- **Quality gates before anything ships:** loudness, true peak, A/V sync, black frames, leftover pauses, caption reading
  speed, platform limits and secrets on screen.
- **Inspectable and open.** Every stage writes its artifacts, and the edit can be exported as an editable timeline
  (`.otio` or `.edl`) for Resolve, Premiere or Kdenlive.
- **Local by default,** on CPU with faster paths on NVIDIA, AMD, Intel and Apple hardware ([hardware](../hardware.md)).

## Choosing

| If you want... | Consider |
|---|---|
| To edit together with other people, in a visual editor | Descript or CapCut |
| Phone editing and a template library | CapCut |
| Many short clips from a long recording, with a score per clip | OpusClip |
| Only to remove silence and export to your editor | auto-editor |
| A repeatable, local, scriptable pipeline with checked output, driven by you or an agent | Rushes |

These are not exclusive: auto-editor is a Rushes engine, and Rushes exports timelines you can finish in a conventional
editor.

## Sources

All pages were opened on 2026-12-10.

1. https://www.descript.com/download
2. https://www.capcut.com/ (also https://www.capcut.com/tools/desktop-video-editor)
3. https://www.opus.pro/
4. https://auto-editor.com/installing
5. https://www.descript.com/pricing
6. https://www.capcut.com/pricing
7. https://www.opus.pro/pricing
8. https://github.com/WyattBlue/auto-editor
9. https://www.descript.com/
10. https://help.opus.pro/docs/article/virality-score
