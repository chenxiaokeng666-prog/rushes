# README demo plan: before/after clip

Status: footage chosen, storyboard drafted (2026-12-09). Renders at PLAN.md task L4, once bokeh (V5), camoverlay (V6)
and graphics (V7) exist. Resolves open decision 3: **public-domain/CC footage, never the author.**

## 1. Footage

Two public-domain US government files, both from NASA Goddard's Scientific Visualization Studio (SVS). The SVS states
"All of our content is in the public domain (unless otherwise noted)" (https://svs.gsfc.nasa.gov/help/); neither page
notes an exception, and neither file carries music. Accessed 2026-12-09.

| Role | Source page | File | Trim used | Why it works |
|---|---|---|---|---|
| A-roll: raw talking head | https://svs.gsfc.nasa.gov/14553/ (NASA Earth Science Subject Matter Experts Interviews, 2024-03-25) | `Gavin_SVS_Final_Questions_2.mp4`, 3840x2160 29.97 fps, 631 s | 129.45-181.75 s (52.3 s): one complete, uncut answer between two black question cards | real fillers ("uh" about 11 times), two false starts ("if you are, if you have..."; "it's the, it's basically..."), quiet audio (-27.6 LUFS integrated, peak -10 dBFS), bright windows, a room with a globe and plants (good for matting and background blur), lots of hand movement (a hard matte case) |
| B-roll: screen | https://svs.gsfc.nasa.gov/5207/ (Global Temperature Anomalies from 1880 to 2023, 2024-01-12) | `2023GISTEMP_Map_HD.mp4`, 1920x1080 30 fps, 30 s, no audio | about 4 s | it is the data the speaker is describing, so the cam-over-screen beat makes sense; no person, no logo |

Credit line (README caption, `demo/SOURCES.md`, release notes, social posts):

> Footage: NASA Goddard Space Flight Center / Scientific Visualization Studio (public domain). NASA does not endorse Rushes.

Conditions we keep, from NASA's media guidelines (https://www.nasa.gov/nasa-brand-center/images-and-media/): current
employees' names, likenesses or titles must not be used on commercial products or advertising, and nothing may imply
NASA endorses a product. Rushes is free Apache-2.0 software and the demo is informational, but to stay well clear:

- no speaker name or title in any Rushes graphic or post; the lower third carries the source credit instead;
- no NASA logo or insignia (none is visible in the trim; nothing is added);
- no wording such as "used by NASA" or "as seen with NASA" anywhere.

Provenance (source URLs, licence statements, original specs, trims, sha256 of every file) lives with the media in the
maintainer's working store as `provenance.json`; it is copied into the release described in section 4.

Decision, 2026-12-10 (maintainer): the README hero is this NASA example, a before/after loop built from the run by
`scripts/make_readme_demo.py`. Mitigations for NASA's guideline on current employees' likenesses in promotional
material: a visible credit line under the hero ("Footage: NASA / Goddard Scientific Visualization Studio (public
domain). NASA does not endorse this project."); no NASA logo or insignia in any frame or caption, and no lower third
or title card naming the speaker; neutral wording that shows what the tool did, never that NASA uses or endorses it;
and not the social card or `og:image` (the brand image stays). Recorded with the files in
`docs/assets/demo/MANIFEST.md`. Stock libraries (Pexels, Mixkit, Pixabay) were re-checked the same day: their
talking-head clips carry no speech (no audio track, or digital silence) and run 4-41 s.

## 2. Candidates rejected

| Candidate | Licence | Why not |
|---|---|---|
| SVS 14553, Lesley Ott interview (4K) | public domain | very polished delivery, almost no fillers; the one retake is too short to show; busy map wall behind her |
| SVS 14553, Katherine Calvin interview (4K) | public domain | same package, edited with question cards inside answers; less raw |
| SVS 15073 / 15111 canned interviews (1080p) | public domain | NASA studio set with the NASA logo and mission art in frame; delivery already polished |
| NASA image library soundbite packages (GSFC GOLD, OSIRIS-REx; 720p-1080p) | public domain | already edited soundbites with title cards; some speakers are contractor or university staff, not government officials |
| NASA HQ "AVATAR MVT interview" (4K) | public domain | speaker is a private company employee wearing that company's logo |
| SVS 12634, 2017 home interview with a retired NASA astronomer (4K) | public domain | a private home and an elderly, since-deceased subject; using it to sell editing features would be in poor taste |
| NASA ISS/JSC live-shot recordings (720p, up to 2 h) | public domain | 720p, NASA backdrop, long satellite-delay gaps rather than natural speech |
| Wikimedia Commons: "Podcasting about Wikimedia in your language" (1080p, desk setup) | CC BY 4.0, self-published by the speaker | best "creator at a desk" look and clean consent, but a scripted, edited talk with almost nothing to fix; kept as the fallback if the NASA likeness conditions are ever judged too tight |
| Wikimedia Commons CC0 interviews (for example a 1080p teacher interview) | CC0 by uploader | a private individual; the uploader's CC0 does not cover the subject's likeness |
| Commons CC BY vlogs mirrored from YouTube | CC BY 3.0 | already edited (jump cuts, music), mostly private individuals or political parties |
| Pexels, Pixabay, Mixkit, Coverr | own licences | not CC0/public domain and restrict redistribution; excluded by rule |

## 3. Storyboard (18 s, 1280x720, 30 fps, silent-friendly)

Everything on the "after" side comes from a real `rushes make` run on the trim; the before/after frame around it is
made by a small compose script (ffmpeg) that is also committed. All numbers on screen are read from the run's
`qa.json` and `edl.json`, never typed by hand.

| Time | Picture | Shows |
|---|---|---|
| 0.0-2.5 s | Dark terminal, the command types itself: `rushes make demo/take --profile demo/talking-head.toml`. To the right, the profile file scrolls through `[cut]`, `[audio]`, `[bokeh]`, `[graphics]` | one command, one profile file |
| 2.5-7.0 s | **BEFORE**, full frame, untouched trim (starts at "...if you are, if you have a weather station, uh,"). Small badge top-left `RAW · 52 s · -27.6 LUFS`. A thin timeline strip along the bottom marks every filler and pause in red as the playhead passes | the problems: fillers, false start, quiet audio, distracting bright window |
| 7.0-7.6 s | Wipe from left to right, a soft vertical edge following the matte of the speaker (cut-the-curve timing) | transition |
| 7.6-11.0 s | **AFTER**, same sentence: tight jump cuts, word-highlight captions low in frame, background blurred behind a clean matte (hands and hair edge stay sharp), badge `-16 LUFS`. Lower third slides in on the first sentence: `Footage: NASA GSFC · public domain` | jump cuts, captions, loudness, background blur, lower third |
| 11.0-14.5 s | On "temperature anomalies" the speaker shrinks into a rounded cut-out bottom-right over the GISTEMP map; a link card appears top-right: `GISTEMP data · data.giss.nasa.gov/gistemp` (registered phrase in `[graphics.links]`) | camoverlay, cut-out, link card |
| 14.5-16.0 s | Back to full frame for the closing line ("...fill out the gaps much more effectively"), captions continue | cam returns |
| 16.0-18.0 s | Split freeze: left `before 52 s`, right `after 31 s` (actual value from the run); below, `11 fillers · 2 false starts cut · -27.6 -> -16 LUFS`, then `pipx install rushes` | outcome in numbers |

The demo profile (committed as `examples/demo/talking-head.toml`, shown on screen):

```toml
name = "demo-talking-head"
description = "README demo: one raw interview answer, public-domain footage"
extends = "talking-head"

[matte]
enabled = true

[bokeh]
enabled = true
strength = 0.8

[camoverlay]
enabled = true

[graphics]
enabled = true
lower_third = { template = "lower-third/clean", at = "first_sentence", title = "Footage: NASA GSFC", subtitle = "public domain" }
link_cards = true

[graphics.links]
"temperature anomalies" = { label = "GISTEMP data", url = "https://data.giss.nasa.gov/gistemp/" }
```

Key names follow DESIGN.md section 9 and PLAN.md V5-V7; adjust to the final schema when those tasks land.

A second cut for social posts: the same 18 s as a side-by-side (left raw, right Rushes) at 1280x720, with the credit
line burned into the last two seconds.

## 4. Hosting

Large media never goes into git history.

- **Source trims** (52 s 1080p MP4 about 37 MB, the 30 s map clip, `SOURCES.md`, `provenance.json`, `SHA256SUMS`): a
  GitHub Release asset `demo-footage-v1`. `examples/demo/fetch.sh` downloads them and checks the sha256 so anyone can
  rebuild the demo with one command. The NASA source URLs stay in `provenance.json` as the upstream of record.
- **README video:** the 18 s MP4 (H.264, 1280x720, under 10 MB, `-map_metadata -1`) uploaded as a GitHub
  `user-attachments` video and linked in the README, as in the readme study.
- **In the repository** (small files only): `docs/assets/demo.webp` (960 px wide, 12 fps, at most 15 s, under 5 MB,
  autoplay fallback linked to the MP4), `docs/assets/demo-poster.png`, `demo/SOURCES.md`, and the compose script.
- Checks before publishing: file sizes under the limits, no metadata tags (`ffprobe -show_format` shows none), the
  scrub check passes, the credit line is present in the README caption.

## 5. Open points

- The after-side length and counts depend on the `talking-head` cut settings; if the result is under 25 s the
  timeline badge says so honestly rather than trimming further by hand.
- If the matte on the waving hands fails the halo gate, use the 4K trim (better edges) or pick a calmer 15 s inside
  the same answer (around 34-48 s into the trim).
