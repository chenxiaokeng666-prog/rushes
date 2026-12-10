# ingest

**Layer:** source

## What it does

Finds the media files in the take folder, probes the main video, and extracts the master audio as 48 kHz mono float WAV. If there is a separate camera file or a separate audio recorder file, it measures how far each is offset from the master audio by cross-correlation and records the offset. Every later stage works on the master audio's clock.

## v0.1 status

**Full.** Same-clock sync (files that share a timeline, such as one recording with several tracks) and cross-correlation sync are implemented. A multi-device drift check (measure the offset at the start and at the end of the take, then correct for clock drift) with audalign is on the roadmap. Today the offset is measured on the first 180 seconds only and treated as constant.

## Why this tool

- **FFmpeg and ffprobe** (LGPL/GPL, called as separate programs, never linked) do the probing and audio extraction.
- **NumPy, SciPy and soundfile** (BSD) do the FFT cross-correlation. It needs no clap or sync tone and works on speech.

Alternatives:

| Tool | Licence | Note |
|---|---|---|
| audalign | MIT | Planned for multi-device sync and drift. Roadmap. |
| syncstart | MIT | Command-line sync of two files. Runner-up. |
| GStreamer | LGPL | Alternative media engine. Not used. |

## Profile keys it reads

The whole `[ingest]` section.

| Key | Default | Meaning |
|---|---|---|
| `ingest.main` | `""` | Glob (relative to the take folder) for the main video. Empty means the largest video file. |
| `ingest.cam` | `""` | Glob for a separate camera file (picture-in-picture layouts). Empty means none. |
| `ingest.cam_as_main_when_alone` | `false` | When true, a sole file matched by `ingest.cam` becomes the main video. `news-explainer` enables this for presenter-only takes; other built-in profiles keep the missing-main failure. |
| `ingest.audio` | `""` | Glob for a separate audio recorder file to use as the master audio. Empty means the main file's own audio. |
| `ingest.audio_track` | `"auto"` | Which audio stream is the voice: `auto`, a stream index (`0` = first), or part of a stream title. See below. |
| `ingest.sync` | `"xcorr"` | `xcorr` measures offsets by audio cross-correlation. `none` assumes all files start together (offset 0). |

## Which audio track is the voice

A multi-track recording (OBS with a finished mix, a raw mic, the desktop, ...) carries several audio streams. With `ingest.audio_track = "auto"` (the default), ingest reads each stream's title, or its handler name when there is no title. It takes the stream marked as the voice to edit, scoring these words with the stronger one winning:

- `edit` +8, `raw` +4, `mic` +2 (`microphone` too), `voice` +1.
- `mix`, `desktop`, `game` and `music` each score -16, so a "Mic mix" is avoided.

The best positive score wins, and a tie goes to the earlier stream. When no title marks a voice, ingest takes the first stream. For the OBS tracks "Mix (polished)", "Mic raw (edit)", "iPad" and "Desktop", it picks "Mic raw (edit)", stream 1.

To override the choice:

- A number picks that stream: `ingest.audio_track = 1`.
- Any other text picks the first stream whose title contains it, ignoring case: `ingest.audio_track = "desktop"`.
- An index past the last stream, or text that no title contains, stops the stage with a usage error that lists the streams.

The choice applies to the file the voice comes from: the main file, or the `ingest.audio` file when one is set.

The choice and the reason are logged and recorded in `work/ingest.json` under `audio_track`: file, index, title, mode, reason, every candidate with its score, the decision id `track:<10 hex>`, and `override_key: "ingest.audio_track"`. When the file has more than one audio stream, the stage also emits a `considering` / `decided` event pair, so the web UI can show the choice. `ingest.audio_track` is a safe set key, so a take's `edits.json`, an agent or the web UI can override it.

## Inputs and outputs

- Input: the video and audio files in the take folder (the folder itself, not subfolders).
- `work/ingest.json`: chosen files, duration, size, frame rate, codec, rotation, audio stream count, the voice track choice (`audio_track`), and `offsets` (seconds, plus a `_confidence` value per measured file).
- `work/voice.wav`: the master audio, 48 kHz mono.
- Helper files `work/cam_audio.wav` or `work/main_audio.wav` (8 kHz copies used for sync) when extra files exist.

A confidence below 1.5 prints a "weak peak" warning in the log. Check such an offset by ear before trusting it.

## GPU and hardware

CPU only. Decoding and the correlation are cheap.

## How to drive it

```
rushes run <take> --profile screen-tutorial --only ingest
rushes run <take> --profile talking-head --set ingest.main='*main*' --set ingest.audio='*.wav' --only ingest
rushes run <take> --profile talking-head --set ingest.sync=none --only ingest
```

The stage fails with a clear message when there is no video file, when only the camera file matched and `ingest.cam_as_main_when_alone` is false, or when no audio stream can be found.

## How to update the tool

Registry ids: `ffmpeg`, `ffprobe-start-time-offsets-ffmpeg-axcorr`, `audalign` (roadmap).

```
rushes deps check ffmpeg audalign
rushes deps bump audalign
```
