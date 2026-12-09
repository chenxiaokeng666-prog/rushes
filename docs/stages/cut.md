# cut

**Layer:** words

## What it does

Builds the edit decision list (EDL): the list of source time ranges that make up the video. It drops flagged sentences, tightens long pauses, adds a little breath before and a beat after speech, snaps every boundary to a frame, validates the result, places chapters on output time, and exports an editable timeline so a human can open the same cut in an editor.

## v0.1 status

**Full** for the three engines: word-boundary cutting from the transcript, silence detection, and auto-editor. Speaker-driven multicam switching (cut to whoever is talking, for podcasts and interviews) is on the roadmap.

## Why this tool

The default `words` engine cuts on word boundaries from the transcript, so it never slices through a word and it can drop whole sentences. Every engine's result goes through the same validator: whole sentences only, no boundary inside a kept word, no pause left above `max_pause`, no stutter pieces, frame-accurate boundaries. A cut that fails validation stops the run and is written to `work/edl.json` under `reject`.

| Engine | When to use it |
|---|---|
| `words` | Speech with a transcript (default). |
| `silence` | No transcript, or music-only footage. Uses ffmpeg `silencedetect`. |
| `auto-editor` | Audio analysis by auto-editor (Unlicense), read back from its timeline export. |
| `none` | Keep everything. |

If `words` is selected but the transcript is empty, the stage switches to `silence` and logs it.

Alternatives:

| Tool | Licence | Note |
|---|---|---|
| auto-editor | Unlicense | Used as an engine. |
| OpenTimelineIO | Apache-2.0 | Used for the timeline export when installed (otherwise a CMX3600 EDL is written). |
| Silero VAD | MIT | Possible future detector. Not used in v0.1. |
| pyannote.audio | MIT code; weights CC-BY-4.0, gated | Roadmap: speaker turns for multicam switching. |

## Profile keys it reads

`[cut]`, `plan.chapter_min_gap`, `plan.min_chapters`, `render.export_timeline`.

| Key | Default | Meaning |
|---|---|---|
| `cut.engine` | `"words"` | `words`, `silence`, `auto-editor` or `none`. |
| `cut.max_pause` | `0.75` | Pauses longer than this (seconds) are tightened. |
| `cut.pre_roll` | `0.25` | Seconds kept before speech starts (breath). |
| `cut.post_roll` | `0.32` | Seconds kept after speech ends (beat). |
| `cut.min_piece` | `0.6` | No kept piece shorter than this; shorter ones merge into a neighbour. |
| `cut.fade_ms` | `30` | Audio fade at every cut, in ms. Applied by `audio`. |
| `cut.silence_db` | `-35.0` | `silence` and `auto-editor` engines: level (dBFS) below which audio counts as silence. |
| `cut.max_cuts_per_min` | `12.0` | Warn when there are more jump cuts per minute than this. |
| `plan.chapter_min_gap` | `10.0` | Chapters closer than this are dropped. |
| `plan.min_chapters` | `3` | Fewer chapters than this are dropped entirely, with a warning. |
| `render.export_timeline` | `true` | Also write an editable timeline next to the master. |

## Inputs and outputs

- Input: `work/ingest.json`, `work/words.json`, `work/sentences.json`, `work/flags.json`, `work/plan.json`, `edits.json` in the take folder.
- `work/edl.json` (`rushes.edl/2`, schema in `src/rushes/data/schema/artifacts/edl.json`): `pieces` (`rush`, source start and end, output start and end, output-rate frame indices `f0`/`f1` whose differences sum exactly to the runtime in frames, sentence ids), `out_fps`, `runtime`, `cut_sentences`, `kept_sentences`, `chapters` (with output-time `t`), `warnings`, `reject`.
- `out/timeline.otio` when OpenTimelineIO is installed, otherwise `out/timeline.edl`.

Which sentences are cut: those flagged by `retakes` (retake, filler, editor, fragment, false start, tangent, aside), plus `cut` ids from `edits.json`, plus sentences `scan` asked to drop, minus `keep` ids from `edits.json`.

## GPU and hardware

CPU only.

## How to drive it

```
rushes run <take> --profile talking-head --only cut
rushes run <take> --profile talking-head --set cut.max_pause=0.5 --only cut
rushes run <take> --profile talking-head --set cut.engine=silence --set cut.silence_db=-38 --only cut
rushes run <take> --profile talking-head --set cut.engine=auto-editor --only cut
```

Override single decisions in `edits.json` in the take folder, using sentence ids from `work/transcript.txt`:

```json
{"cut": [12, 13], "keep": [4]}
```

The `auto-editor` engine needs the `cut` extra: `pip install "rushes[cut]"`.

## How to update the tool

Registry ids: `auto-editor`, `opentimelineio`, `ffmpeg`, `pyannote-audio` (roadmap), `speaker-driven-camera-switcher` (roadmap, built into Rushes).

```
rushes deps check auto-editor opentimelineio
rushes deps bump auto-editor
```
