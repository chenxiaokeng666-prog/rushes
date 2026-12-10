# Stage reference

Rushes turns raw footage into a finished video in ordered stages plus an explicit `publish` command. Each stage has one job, reads a fixed set of profile keys, writes named files, and is cached on exactly those inputs. Edit one key and re-run: only the stages that read it (and the stages downstream of their outputs) run again.

Every run writes to `<take>/_rushes/<profile>/`:

- `work/` holds intermediate files (transcript, edit list, audio, caption files).
- `out/` holds deliverables (master, captions, metadata, thumbnails, shorts, QA report).
- `state.json` records the status, cache key and timing of each stage.

Nothing is derived from a master that failed QA. If `qa` fails, `package`, `thumbnails` and `shorts` do not run.

## Index

"Full" means the stage is the intended implementation for v0.1. "Simple" means it is a working, deterministic version and a stronger tool is planned. Each page says what is on the roadmap.

| Stage | Layer | What it does | v0.1 status | Page |
|---|---|---|---|---|
| ingest | source | Finds the media in the take, probes it, extracts the 48 kHz mono master audio, syncs extra files. | Full | [ingest](ingest.md) |
| analyze | source | Face track (face port) and screen activity per rush, shared by later stages. | Full (v0.2) | [analyze](analyze.md) |
| transcribe | words | Word-timed transcript and sentences (whisper.cpp, faster-whisper or a sidecar file). | Full | [transcribe](transcribe.md) |
| retakes | words | Flags dropped takes, false starts, pure filler and talk aimed at the editor. | Full | [retakes](retakes.md) |
| plan | words | Chapters and a topic line. | Simple | [plan](plan.md) |
| cut | words | Builds and validates the edit decision list; exports an editable timeline. | Full | [cut](cut.md) |
| scan | safety | Looks for secrets and personal data in what the edit keeps. | Simple | [scan](scan.md) |
| picture | picture | Plans layout, fit, denoise, LUT and grade. | Simple | [picture](picture.md) |
| broll | picture | B-roll inserts: short clips (a screen recording, a data animation) over the A-roll where their phrases are spoken; the voice goes on, the speaker can sit in the camoverlay card over them. Each span a vetoable `broll:` decision. | Full (v0.3) | [broll](broll.md) |
| cards | picture | Experimental, off by default: presents user-supplied local HTML or screenshots as tilted source cards with a word-timed marker, source caption and blurred A-roll plate. Each card is vetoable; rc3 performs no network capture. | Full (v0.3) | [cards](cards.md) |
| layout | picture | Presenter appearances: the camera full frame for the hook, opinions, section edges and the close of a screen recording, the screen with the card elsewhere; whole sentences, a target share, every beat a vetoable, movable `layout:` decision. | Full (v0.3) | [layout](layout.md) |
| audio | picture | Cuts, cleans and levels the voice to a loudness target; mixes the soundscape's music and ambience beds ([soundscape](soundscape.md)). | Full (with roadmap items) | [audio](audio.md) |
| matte | picture | Soft subject alpha per kept piece with a face (matte port: BiRefNet or MediaPipe + temporal filter). Off by default. | Full (v0.2) | [matte](matte.md) |
| skin | picture | Very faint deterministic skin evening on the face (frequency separation, guided filter, redness pull; never generative). Off by default. | Full (v0.2) | [skin](skin.md) |
| bokeh | picture | Background blur behind the subject like a fast lens: clean plate, disc kernels in linear light, edge decontamination, subject bit-exact. Off by default. | Full (v0.2) | [bokeh](bokeh.md) |
| moves | picture | Camera moves on the base picture: slow push-ins toward the face, punch-ins that hide jump cuts (alternating framing), Ken Burns on screen pieces; crop + one scale, sub-pixel, never on overlays. `subtle` by default. | Full (v0.3) | [moves](moves.md) |
| camoverlay | picture | The camera over the screen, placed from face direction with a busyness tie-break or pinned to an explicit corner (rounded, circle or cut-out), registered as overlays so captions and graphics avoid it. Off by default; on in screen-tutorial. | Full (v0.2) | [camoverlay](camoverlay.md) |
| graphics | picture | Lower third, link, chapter and end cards as alpha clips (HyperFrames, pinned, telemetry off) placed clear of the face. Off by default; on in screen-tutorial. | Full (v0.2) | [graphics](graphics.md) |
| chapterstrip | picture | Small current-chapter label in a selected corner, hidden for the opening hook, cards, full-screen B-roll and Shorts. Off by default. | Full (v0.3) | [chapter strip](chapter-strip.md) |
| captions | picture | Readable caption chunks, styled ASS for burn-in, SRT and VTT. | Full | [captions](captions.md) |
| sfx | picture | Soft SFX limited to configured picture-event groups, licence-checked and mixed after the picture layers exist. Off in base; talking-head and screen-tutorial default to graphics only, capped at one per minute. | Full (v0.3) | [soundscape](soundscape.md) |
| render | picture | Renders the master in one ffmpeg pass. | Full | [render](render.md) |
| qa | gate | Deterministic gates on the master. | Full | [qa](qa.md) |
| package | derived | Title variants, description, chapters, tags, upload metadata. | Simple | [package](package.md) |
| thumbnails | derived | Real frames, real cut-outs, HTML templates, feed-size scorecard. | Full | [thumbnails](thumbnails.md) |
| shorts | derived | Stand-alone 9:16 clips with word-highlight captions. | Simple | [shorts](shorts.md) |
| publish | (command) | Uploads the passed master to YouTube, private by default. | Full for YouTube | [publish](publish.md) |

## Layers

Stages run in this order, most fundamental first.

1. **source**: ingest, analyze.
2. **words**: transcribe, retakes, plan, cut. These decide what is said and what is kept.
3. **safety**: scan. It runs on what is kept, before any picture work.
4. **picture**: picture, broll, cards, layout, audio, matte, skin, bokeh, moves, camoverlay, graphics, chapterstrip, captions, sfx, render. These build the master.
5. **gate**: qa. A failed gate stops the run.
6. **derived**: package, thumbnails, shorts. `publish` is a separate command and never runs by itself.

## Common ways to drive a stage

```
rushes stages                                   # list stages
rushes run <take> --profile talking-head        # run everything
rushes run <take> --profile talking-head --only <stage>
rushes run <take> --from cut --to render        # a range
rushes run <take> --force                       # ignore the cache
rushes run <take> --set cut.max_pause=0.6       # override one profile key
rushes status <take>                            # stage table for a take
```

`--set key=value` can be repeated. `--out <dir>` changes the output folder. Add `--json` for machine-readable output, which is what an agent should use.

### edits.json

A file named `edits.json` in the take folder lets a human or an agent override decisions without touching the profile:

```json
{"cut": [12, 13], "keep": [4], "chapters": [{"id": 0, "title": "Intro"}, {"id": 21, "title": "Setup"}], "cards": [{"phrase": "the field note", "url": "https://example.com/note", "screenshot": "sources/note.png"}]}
```

- `cut`: sentence ids to drop from the edit (read by `cut`).
- `keep`: sentence ids to keep even if a stage flagged them (read by `cut`; it wins over `cut` and over flags).
- `chapters`: replaces generated chapters; ids are sentence ids (read by `plan`).
- `cards`: adds explicit source phrase/URL mappings or vetoes one reviewed source card (read by `cards`).

Sentence ids are the numbers in `work/transcript.txt` and `work/sentences.json`. The cache keys of `plan`, `cut` and `scan` include `edits.json`, so changing it re-runs them.

## Updating tools

Every third-party tool, library and model is listed in `components/registry.yaml` with its licence tier, pinned version and update source. Each stage page names its registry ids.

```
rushes deps check <id>            # compare the pin with the latest upstream version
rushes deps bump <id>             # rewrite the pin (add --to VERSION to choose)
rushes deps check --tier plugin   # only one licence tier
```

Licence tiers: `core` (permissive, or a GPL/LGPL program called as a separate process), `plugin` (GPL, AGPL, source-available, non-commercial or custom licence: opt-in, installed by the user, run out of process, never a default), `reference` (ideas only, no code is used).

See also the [profile reference](../profile-reference.md) for every profile key.
