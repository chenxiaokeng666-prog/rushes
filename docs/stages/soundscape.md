# Soundscape: music bed, room ambience and sound design (`audio` + `sfx`)

## What it does

The soundscape is three layers under the finished voice. Each layer is a reviewable choice, and each asset carries a
licence on record.

The default taste rule is **sound supports, never distracts**. Beds disappear beneath the voice, and sound design is
reserved for a rare, meaningful graphic beat—not routine camera motion.

- **Music bed** (mixed in `audio`). The edit is split into intro, body and outro. Edits under 60 s, or with
  `sound.music_sections = false`, get one section. Each section scores the licensed tracks on mood and tempo. The body
  is chosen first, and the intro and outro get a bonus for keeping the body's track, so the track changes only when
  another one clearly fits better. `none` is always a candidate.
  - **Level.** The bed sits `sound.music_gap_db` (12 dB) under the voice's loudness between phrases, and
    `sound.music_under_db` (20 dB in base; 24 dB for talking-head and screen-tutorial, usual range 18-25) under it
    while the voice speaks.
  - **Duck.** The duck uses the voice chain's `audio.duck_attack` / `duck_release`. It holds through pauses shorter than
    `audio.duck_hold`, and starts four attack constants before each word, so the bed is fully down when the word
    starts.
  - **Section changes.** A change is an equal-power crossfade inside a word gap of at least 0.5 s (at most 2 s long,
    50 ms clear of the words). The head fade ends at the first word, and the tail fade starts after the last word.
  - **Bookends.** With `sound.music_where = "bookends"`, only the intro and the outro get music, and the body gets
    `none` (its decision says why). The intro and the outro last at most `sound.bookend_max_s` (20 s). The bed fades out
    with an equal-power fade in the word gap that ends the intro, and fades back in the same way in the gap before the
    outro. Edits under 60 s get no music in this mode, but the ambience stays.
  - **Beat alignment.** With `sound.beat_align`, the incoming track starts on the phase that puts one of its beats on
    the crossfade centre. The beats come from the licence file's `bpm` and `beat0`, or from a small built-in tracker
    (spectral flux onset envelope, autocorrelation tempo, comb phase).
- **Room ambience** (mixed in `audio`). A continuous stereo bed at `sound.ambience_db` (-58 dBFS RMS per channel in
  gaps), ducked a further 24 dB under actual speech with a fast envelope. This is just below the `pause_floor`
  ceiling of -55 dBFS: enough to keep a gap or cut above digital silence without sounding like a bed.
  - `auto` uses the take's own room tone (`chain.room_tone`: its quietest pause frames, two decorrelated loops) when at
    most 12 dB of gain reaches the level. Otherwise it uses the starter pack's `room-air`.
  - `roomtone` and `pack` force one source; `none` turns the bed off.
- **Sound design** (the `sfx` stage, after `captions`). `sound.sfx_on` chooses which event groups may carry sound.
  The shipped default is `["graphics"]`: camera moves and camera-overlay transitions are silent. Opt-in `moves`
  permits punch-ins with `subtle`; `energetic` also permits push-ins and Ken Burns moves, a little louder.
  - **Limits.** The shipped profiles allow at most one sound in any 60 s, and never two within 1.5 s. Priority is
    graphic, then transition, then punch-in, then move. A plain cut never gets a sound.
  - **Mix.** The sounds go in centred, then the master true-peak limiter runs again. The result is `work/mix_sfx.wav`,
    which the render muxes. With nothing placed, the render keeps `work/mix.wav` itself.

The master stays at the platform's loudness: the beds are mixed before the gain solve and the true-peak limiter, so
-14 LUFS / -1 dBTP holds with them in. With a bed on, the `pause_floor` gate measures the voice's own floor, because
the beds fill the pauses by design.

Why SFX run in their own pass after the picture layers: [ADR 0017](../design/adr/0017-sound-design-after-the-picture.md).

## Assets and licences (Content ID safety)

Assets come from two places:

- **The bundled starter pack.** Four beds (calm-pad 72 bpm, warm-keys 84, upbeat-pulse 112, focus-drone 60), a room
  ambience (`room-air`) and five SFX (`whoosh-soft`, `swish-soft`, `click-soft`, `pop-soft`, `whoosh-low`). The code in
  `rushes.audio.soundpack` synthesises them. They are CC0-1.0 and made by the project, so no third-party recording is
  in them. They are rendered once into the user cache (`<cache>/sound/pack-<version>/`), with a licence file and the
  sha256 per asset. No audio is stored in the repository.
- **Your library** (`sound.library`, a folder searched recursively). A library asset with the same id as a pack asset
  replaces it.

Every audio file needs a licence file next to it, `<name>.licence.json`:

```json
{"id": "my-bed", "title": "My bed", "kind": "music", "licence": "CC0-1.0", "source": "https://...",
 "author": "...", "mood": "calm", "bpm": 90, "beat0": 0.12}
```

`kind` is `music`, `ambience` or `sfx`. `mood` is one of calm, warm, upbeat and focus. `bpm` and `beat0` (the first
beat, in seconds) are optional.

Accepted licences are CC0, public domain, or any other licence with its `terms` written out (a purchased or written
grant). A licence marked `NC` (non-commercial) is refused.

How each kind of track is treated:

| Track | What happens |
|---|---|
| Unlicensed, chosen automatically | Never chosen. |
| Unlicensed, chosen by `sound.music = <id>` | Mixed, but the qa gate `sound_licence` fails the master. `out/qa.json` names the asset and the fix. |
| `audio.music` (an explicit file) | Needs the same licence file. |

Every asset used is recorded as the provenance: file, sha256, licence, source, author. The records go in
`work/audio.json` (`sound.assets`), `work/sfx.json` (`assets`) and `out/qa.json` (`info.sound_assets`).

**AI music is opt-in only.** Most open music models are non-commercial, so Rushes ships no generator. A plugin may
write a track and its licence file into your library, with `"source": "plugin:<id>"` and the model's `terms`. Such a
track is refused unless `<id>` is in `plugins.allow`. Its terms are then recorded with the asset.

## Reviewable choices

Every choice is an R2 decision with a stable id and a reason:

| Decision | Id |
|---|---|
| Music, per section | `music:<hash of ["music", section]>` |
| Ambience | `ambience:<hash of ["ambience"]>` |
| Each SFX | `sfx:<hash of [event kind, rush, take time of the event in ms]>` |

They appear in the review pack's `sound` section and in the agent-mind events:

- `considering` lists the candidates with their scores, for example calm-pad 2.0 / warm-keys 1.5 / none 0.25.
- `decided` gives the choice, the reason, what was rejected, the confidence and the decision id.

To change a choice, set a profile key: from the command line with `--set`, or from an agent or the GUI (every `sound.*`
key except `sound.library` is in the safe-set allowlist). Only `audio` and `sfx` read these keys, so a swap re-runs
audio, sfx, render and what follows the master, never a picture stage.

Feedback on the review pack works too: `reject` on a `sfx:` id adds it to `sound.sfx_mute`, on `music:` sets
`sound.music = "none"`, on `ambience:` sets `sound.ambience = "none"` (docs/how-to/feedback.md). Feedback writes the
take's `edits.json`, which every stage from `plan` on reads, so a feedback veto re-runs more than a `--set` does.

```sh
rushes run <take> --profile talking-head --set sound.music=warm-keys        # one track for the whole video
rushes run <take> --profile talking-head --set sound.music=none             # no music
rushes run <take> --profile talking-head --set sound.sfx=off                # no SFX
rushes run <take> --profile talking-head --set 'sound.sfx_mute=["sfx:0123456789"]'   # drop one sound
```

## Loudness with beds

The voice bus sits at the platform target; the beds are added to it, then one master gain and the true-peak limiter
make the master. The beds lift the pauses over the loudness gate's relative threshold, which pulls the gated
loudness down, so the gain solve would push the limiter hard to win it back. With beds on, the master gain is bounded
at what the voice alone needs plus 1 dB (`capped_at_db` in audio.json's master stage when the bound holds): the
master can end a few tenths of a LU under the target, never with the limiter pumping.

## Profiles

| Profile | Music | Ambience | SFX |
|---|---|---|---|
| base | none | none | off |
| talking-head | auto (light bed, 24 dB under speech) | auto at -58 dBFS, ducked under speech | subtle, graphics only, max 1/min |
| screen-tutorial | auto, focus mood, one track, 24 dB under speech (very light) | auto at -58 dBFS, ducked under speech | subtle, graphics only, max 1/min |
| podcast-2cam | none | none | off |

## Profile keys

| Key | Default (base) | What it does |
|---|---|---|
| `sound.library` | `""` | Your folder of licensed music, ambience and SFX (not settable by agents: a path). |
| `sound.music` | `"none"` | `auto`, `none` or a track id. |
| `sound.music_mood` | `"auto"` | auto (upbeat intro, calm body, warm outro), calm, warm, upbeat, focus. |
| `sound.music_sections` | `true` | Allow the intro and outro their own track. |
| `sound.music_where` | `"all"` | `all` = music under the whole video; `bookends` = under the intro and outro only. |
| `sound.bookend_max_s` | `20.0` | With bookends, the longest the intro and the outro may be (s, 8-60). |
| `sound.music_under_db` | `20.0` | Music under the voice while it speaks (dB). |
| `sound.music_gap_db` | `12.0` | Music under the voice's loudness between phrases (dB). At least 10 keeps the gaps under the loudness gate's relative threshold; more than `music_under_db` is clamped to it, with a notice. |
| `sound.beat_align` | `false` | Section changes on a beat of the incoming track. |
| `sound.ambience` | `"none"` | auto, roomtone, pack, none. |
| `sound.ambience_db` | `-58.0` | Ambience level in gaps, dBFS RMS per channel; ducked another 24 dB under speech. |
| `sound.sfx` | `"off"` | subtle, energetic, off. |
| `sound.sfx_on` | `["graphics"]` | Event groups allowed to carry sound: graphics, transitions, moves. |
| `sound.sfx_max_per_min` | `1` | Cap per 60 s (0 = the style's). |
| `sound.sfx_mute` | `[]` | SFX decision ids to leave out. |

## Inputs and outputs

- `audio`: also reads the library's files, which are hashed, so a changed track re-runs the stage. It writes the beds'
  levels, decisions and assets under `sound` in `work/audio.json`.
- `sfx`: reads `work/mix.wav`, `work/audio.json`, `work/edl.json`, `work/graphics.json`, `work/camoverlay.json` and
  `work/moves.json`. It writes `work/sfx.json` (`rushes.sfx/1`), plus `work/mix_sfx.wav` when it placed a sound.

## Why no librosa

librosa is ISC, but since 0.10 it depends on `soxr` (LGPL-2.1). The licence rules keep LGPL code out of core and out
of extras. aubio is GPL-3. The built-in tracker covers what the beds need: steady-tempo music with a licence file that
usually gives `bpm` anyway.
