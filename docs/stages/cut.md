# cut

**Layer:** words

## What it does

Builds the edit decision list (EDL): the list of source time ranges that make up the video. It drops flagged sentences, tightens long pauses (never to maximum tightness: short pauses stay as spoken and a key point keeps its pause), gives the video a lead-in beat before the first word and a tail beat after the last, snaps every boundary to a frame, validates the result, places chapters on output time, and exports an editable timeline so a human can open the same cut in an editor.

With an intro clip and `intro.place = "after_hook"`, cut also chooses the hook boundary. A `work/salience.json` hook sentence wins when it is kept and ends by 20 seconds; otherwise the hook is the first one or two complete sentences whose end is at least 4 seconds and at most 20 seconds. The insertion frame is the first frame after the sentence's last word and may never fall inside a word. If no such sentence exists, the intro stays at the start and the EDL records why. The decision and its reason are stored in `edl.json` `intro`, exported as an intro clip in the editable timeline, and listed as a vetoable `intro:` review-pack decision.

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

`[cut]`, `plan.chapter_min_gap`, `plan.min_chapters`, `intro.place`, `render.intro`, `render.export_timeline`.

| Key | Default | Meaning |
|---|---|---|
| `cut.engine` | `"words"` | `words`, `silence`, `auto-editor` or `none`. |
| `cut.max_pause` | `0.9` | Pauses longer than this (seconds) are tightened (before 0.3.1: 0.75). |
| `cut.pre_roll` | `0.35` | Seconds kept before speech starts (breath) at every cut (before: 0.25). |
| `cut.post_roll` | `0.45` | Seconds kept after speech ends (beat) at every cut (before: 0.32). A tightened pause keeps `pre_roll + post_roll` (0.8 s). |
| `cut.lead_in` | `0.8` | Quiet before the first word of the video: the lead-in beat. Measured from the voice's own onset on the envelope, never before the scene start. `0` starts on the first breath. |
| `cut.tail` | `0.7` | Quiet after the last word: the tail beat. Never into cut speech, never past the source's end. |
| `cut.key_pause` | `1.1` | After a key point a pause up to this long stays whole (keep it at or under `qa.max_pause`). |
| `cut.key_post` | `0.65` | A longer pause after a key point is tightened to this much quiet after the word. |
| `cut.end_complete_within_s` | `15` | The edit never ends on an unfinished sentence when a finished one ended within this many seconds before it: it ends there, plus the tail beat, with the review warning "ending trimmed to the last complete sentence: the source ends mid-sentence" (`edits.json` `keep` overrides it; with none in reach nothing changes and `edges_clean` judges the end). A sentence is unfinished when its last word is a function word (in, of, the, and, to, that, is ... even with a full stop), when the recording stops within 0.5 s of it, when the pitch over its last word does not fall (statements; `edges.pitch_falls`, no verdict on unvoiced words), or when it has no terminal punctuation and no 0.4 s pause after it. `0` = off. |
| `cut.edge_fade` | `0.4` | Where the source has less room than `lead_in` or `tail`, the picture fades up from / down to black over this long instead (`edl.json` `fade_in_s`, `fade_out_s`); `0` = never. |
| `cut.min_piece` | `0.6` | No kept piece shorter than this; shorter ones merge into a neighbour. |
| `cut.fade_ms` | `30` | Audio fade at every cut, in ms. Applied by `audio`. |
| `cut.silence_db` | `-35.0` | `silence` and `auto-editor` engines: level (dBFS) below which audio counts as silence. |
| `cut.max_cuts_per_min` | `12.0` | Warn when there are more jump cuts per minute than this. Joins a word-level trim made are counted apart (`trims.json` `joins`, and the cut's log line), not here. |
| `cut.fillers` | `"keep"` | `remove`: cut filler sounds (uh, um, er; per language) inside kept sentences. `keep`: list them in `work/trims.json` only. `talking-head`, `short-vertical` and `screen-tutorial` set `remove` (with `cut.false_starts`); `vlog` and the rest keep. |
| `cut.repeats` | `"keep"` | Immediate repeats ("the the"): `keep` or `remove`. |
| `cut.false_starts` | `"keep"` | An abandoned phrase restarted ("if you are, if you have"): `keep` or `remove`. |
| `cut.filler_words` | `[]` | Extra words that count as fillers for this speaker (the built-in lists hold sounds only). |
| `cut.max_false_start_words` | `5` | Longest abandoned run (words) that counts as a false start. |
| `cut.min_trim` | `0.12` | A word-level removal shorter than this (s) stays. |
| `cut.min_gap` | `0.2` | Quiet (s) left at a word-level join when there is room, half on each side. |
| `plan.chapter_min_gap` | `10.0` | Chapters closer than this are dropped. |
| `plan.min_chapters` | `3` | Fewer chapters than this are dropped entirely, with a warning. |
| `render.export_timeline` | `true` | Also write an editable timeline next to the master. |
| `intro.place` | `"after_hook"` | `after_hook` inserts the intro after a complete 4-20 s hook; `start` explicitly keeps the head placement. |

## How the video begins and ends (PACE)

Pacing rules (findings 52 and 53): the video never starts the instant the speaker does, never cuts all the dead air, keeps a natural rhythm, and never ends in the middle of a sentence. The words engine does this from the voice's own envelope (`work/voice.wav`, 10 ms frames; "voiced" = the quiet floor + 6 dB), never from the recogniser's word times alone (`src/rushes/edges.py`):

- **Lead-in beat.** The first piece starts `cut.lead_in` before the voice's onset. The onset is found by walking back from the first kept word along the envelope to the start of the voiced run, so a recogniser time that is 0.6 s late (or a number such as "2023", which the aligner now spells out: "twenty twenty three") cannot start the video inside the word. The start is never before the scene start `analyze` found (a black question card ends there) and never inside speech the cut removes. A piece whose first word lies in a later scene never starts before that scene either.
- **Tail beat.** The last piece ends `cut.tail` after the voice's last sound, held back by the source's end and by cut speech. `edl.json` records `lead_s`, `tail_s` and the facts under `edges` (`onset`, `scene_start`, `voice_end`, `last_word_t1`, `sentence_end`, `source_end_s`). Where the source has less room than the beats, the EDL warns and the render fades the picture up or down (`fade_in_s`, `fade_out_s`, `cut.edge_fade`); the audio stage already fades the voice at both ends over the room tone or the music bookend.
- **A recording that stops mid-sentence.** A last sentence whose last word ends within 0.15 s of the source's end with the voice still 10 dB over the floor is a fragment. It is dropped with an EDL warning (`dropped sentence N ... keep it with edits.json keep: [N]`); `keep` overrides it (`edges.override`). The mirror case is indeterminate and never dropped: voice already sounding at the source's first frame may be a whole first word or half of one, so the cut warns, records `edges.start_open`, and `edges_clean` fails until `edits.json` `keep` names that sentence (`edges.start_keep`); the held lead-in picture cannot prove a word whole. A sentence with no aligned word and no sound under it (at most 5 % of its frames over -60 dBFS: a recogniser's invention over a black card) is dropped as `no_voice`; one that is only quiet next to the floor is kept and listed as a review warning. A validator "partly kept" rejection drops a sentence only when there is no sound under it (repeated until nothing new fails); otherwise, or when `keep` names it, the run fails with the sentence and word. `transcribe` first splits such a run-on last sentence at its last pause of 0.5 s or more, so the complete thought before it is kept ("... longer time series.") and only the cut-off part goes.
- **Pauses.** Pauses up to `cut.max_pause` stay as spoken; longer ones keep `pre_roll + post_roll`. After a key point the pause stays up to `cut.key_pause`. Key points come behind a small interface (`edges.KeyPoints`): the plan's per-sentence `salience` when `plan.json` has it, else rules (a sentence that asks or introduces with a colon, and one followed, after a pause of 0.5 s or more, by a stressed word: its first 0.3 s peak 6 dB over the speech's median level).

- **One master timeline.** The held lead-in picture is joined in front of the edit like an intro, so the master is `master_offset_s` (`rushes.timeline`) longer in front. Every external track adds that single frame-exact offset: SRT/VTT cues, published chapters and `meta.json` runtime (`package`), the CMX and OTIO exports; a rendered `master.json` (`intro_frames`) wins over the plan. A stage that inserts time before the edit (an intro sting) adds to `edl.json` `master_offset_s` and everything follows. Burned captions and graphics stay in edit time inside the windows.

Every number is a profile key; `short-vertical` keeps its tighter values.

## Inputs and outputs

- Input: `work/ingest.json`, `work/words.json`, `work/sentences.json`, `work/flags.json`, `work/plan.json`, `work/analysis.json` (scene starts), `work/voice.wav` (the envelope), optional `work/salience.json`, the intro clip when hook-first is requested, and `edits.json` in the take folder.
- `work/edl.json` (`rushes.edl/2`, schema in `src/rushes/data/schema/artifacts/edl.json`): `pieces` (`rush`, source start and end, output start and end, output-rate frame indices `f0`/`f1`, sentence ids), `out_fps`, `runtime`, `cut_sentences`, `kept_sentences`, `chapters` (with output-time `t`), `warnings`, `reject`. An after-hook intro adds `intro` and leaves its exact frame span between two pieces; `runtime` and every later output time include that span. The EDL also records `edges`, `lead_s`, `tail_s`, `lead_pad_s`, `tail_pad_s`, `fade_in_s`, `fade_out_s`, and the master-time offsets `master_offset_s` (the held first picture or an intro clip joined in front; an after-hook sting is already inside `runtime` and every cue time) and `master_tail_s` (tail pad and outro).
- `work/trims.json` (`rushes.trims/1`): every word-level trim candidate (see above). `edl.json` gains `trimmed_words` (word indices) when a trim is cut.
- `out/timeline.otio` when OpenTimelineIO is installed, otherwise `out/timeline.edl`.

Which sentences are cut: those flagged by `retakes` (retake, filler, editor, fragment, false start, tangent, aside), plus `cut` ids from `edits.json`, plus sentences `scan` asked to drop, minus `keep` ids from `edits.json`.

## Word-level trims: fillers, repeats, false starts

Rules first and deterministic (`src/rushes/trims.py`):

- **Fillers:** filler sounds per language (en, de, fr, es, it, pt, nl), plus `cut.filler_words`. A run of fillers is one trim.
- **Repeats:** the same word or phrase twice in a row ("the the"), except grammatical doubles ("had had", "is is").
- **False starts:** a run of at most `cut.max_false_start_words` words that the speaker restarts with the same 1-3
  words, ending on a break (a comma or dash, a 0.15 s pause or a filler). With one restarted word the run is at most
  two words ("it's the, it's basically"), so "it's cold and it's wet" is never touched.

Trims are found only inside sentences the cut keeps. They are cut only on aligned (or JSON sidecar) word times
(`transcribe.align`): whisper's own times can be a second off, and `.srt`/`.vtt` sidecar words are only spread over
their cue. Alignment is judged per word: a trim is cut only when its words and the kept word on each side say
`aligned: true` (`work/words.json`); a chunk the aligner could not place keeps the recogniser's times and its trims
stay (`why: unaligned`). When no word is aligned because the aligner could not run (no onnxruntime, the model not
fetched, `transcribe.align = "none"`), the trims stay too, and the run says so: one `WARNING` and a `notice` event
whose fix names only what is missing (from `work/transcribe.json` `align`), never a silent skip. Once the fix is in,
the next run re-runs transcribe by itself and aligns. A language without an aligner is one info `notice`.
An older `rushes.transcribe/1` align record without all of `problem`, `fix`, `rerun` and `level` is not trusted for
advice: cut derives the advice again from the current language, setting and aligner readiness. Its old singular
`model` field is still exposed as the notice's `models` metadata.

The cut points are not the word times (aligned times
mark letter onsets): each is the quietest 10 ms frame between the kept word and the removed sound, found in the voice
envelope, nearest the kept speech, with `min_gap` of quiet left when there is room and the pause under `max_pause`.
Touching trims are one removal. Its cut points are put on frames (the removal widens to the next frame, so snapping
leaves them be), and no removed word may stay half or more outside it, beyond a slack of two frames that is never
more than a quarter of the word: else `why: tight`. A kept stretch between removals shorter than `min_piece` keeps the later removal
(`why: min_piece`), so the edit never stutters. The audio stage fades every join (`fade_ms`, 30 ms) and the render
extracts each piece and concatenates them losslessly, as for any cut. Captions leave the removed words out
(`trimmed_words` in the EDL). The validator rejects an EDL in which a removed word lies half or more inside the
pieces, beyond the same slack (two frames, at most a quarter of the word): what passes refine passes here.

**Every trim is a review decision.** `work/trims.json` (`rushes.trims/1`) lists every candidate, cut or not:

| Field | Meaning |
|---|---|
| `anchor` | `trim:<rush>:<ms0>-<ms1>`: the removed words' take time, integer milliseconds (review-pack rounding) |
| `id` | the review pack's id (`rushes review-pack`, section `trims`): `trim:` + 10 hex digits of SHA-256 over the key `[rush, ms0, ms1]` (longer only on a hash clash) |
| `reason` | `filler`, `repeat` or `false_start` |
| `words`, `w0`, `w1`, `t0`, `t1` | the removed words and their indices and times |
| `action`, `why` | `cut`, or `keep` with `veto`, `profile`, `min_trim`, `min_piece`, `tight` or `unaligned` |
| `cut0`, `cut1` | the source span actually removed (cut only) |
| `vetoed_by` | the `keep_trims` entry that kept it when the words had moved (below) |

and, for the whole file: `timing`, `kinds`, `removed_s`, `joins` (joins the cut trims made), `unmatched_vetoes` and `aligned_share` (share of the words alignment placed; absent without alignment).

Keep one (veto) in `edits.json` by its anchor or id; only the cut and later stages re-run:

```json
{"schema": "rushes.edits/2", "keep_trims": ["trim:main:3120-3160"]}
```

A new transcription can move the words a little, and with them the anchor and id. An entry that names no candidate
then falls back to a candidate of the same reason, with words in common, whose ends moved by at most 150 ms from the
item it named in the last `trims.json` (the item with that anchor or id, or the one the entry kept before,
`vetoed_by`). Without that item nothing says which words or kind the entry meant, so there is no fallback. An entry
that still names nothing is logged and listed in `trims.json` `unmatched_vetoes`; it is never silently dropped.

When `cut.fillers` or `cut.false_starts` is `remove` only because a built-in profile says so (no profile of yours,
and no `--set`, set it), the cut logs one line naming the profile and the keys that opt out.

On the README demo take (NASA GSFC interview, 52.3 s; hand-labelled fixture in
`tests/fixtures/disfluency/`): 13 candidates, every labelled filler and false start, all 13 cut, precision 1.0,
recall 1.0; 52.3 s -> 43.7 s.

## GPU and hardware

CPU only.

## How to drive it

```
rushes run <take> --profile talking-head --only cut
rushes run <take> --profile talking-head --set cut.max_pause=0.5 --only cut
rushes run <take> --profile talking-head --set cut.engine=silence --set cut.silence_db=-38 --only cut
rushes run <take> --profile talking-head --set cut.engine=auto-editor --only cut
```

`talking-head`, `short-vertical` and `screen-tutorial` remove fillers and false starts inside sentences. Repeats too, or none of them:

```
rushes run <take> --profile talking-head --set cut.repeats=remove
rushes run <take> --profile talking-head --set cut.fillers=keep --set cut.false_starts=keep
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

### Held last picture and master time (PACE review round)

- When speech the cut removes runs straight on after the last kept word (no silence to give `cut.tail`), the render holds the last picture over silence for the missing part of the tail beat (`edl.json` `tail_pad_s`, frames in `master.json` `tail_pad_frames`); `cut.lead_pad = false` turns this and the lead hold off.
- Voice at the recording's first frame (the first 30 ms over the floor + 10 dB, with no quiet or ramp before it): the start is flagged whatever the recogniser wrote (a capital letter proves nothing, a recording can begin mid-word) as a vetoable review warning plus a QA notice; it never fails `edges_clean` (a whole word looks the same), and `edits.json` `keep` says the first sentence is whole. A start after a beat of quiet or a ramp is never flagged.
- `no_voice` drops need digital silence (at most 2 % of the span over -80 dBFS and no aligned word); quiet speech is only reviewed.
- `edl.json` `master_offset_s` / `master_tail_s` are what the master carries before and after the edit (the held picture or `render.intro`; the tail pad plus `render.outro`). SRT/VTT, chapters, CMX/OTIO, runtime and the review pack's `master_offset_s` add them.
