# audio

**Layer:** picture

## What it does

Cuts the master audio to the edit list with a short fade at every cut (no clicks), cleans the voice, optionally mixes a ducked music bed, and normalises the result to a loudness target with a true-peak ceiling. It then measures the output and applies the gates. The result is `work/mix.wav`, which `render` muxes into the master.

Chain, in order: high-pass, denoise (only when the room tone needs it), optional de-esser, a gentle 2:1 leveller, optional music bed with ducking, two-pass loudness normalisation, measurement, and one linear trim if the loudness is still off.

## v0.1 status

**Full for the voice chain, loudness and gates.** DeepFilterNet is used when its `deep-filter` binary is installed. Planned: LSP Plugins (LV2 compressors and expanders) as an optional plugin chain, and a speech-activity mask for ducking instead of the sidechain compressor.

## Why this tool

- **FFmpeg filters** (`highpass`, `afftdn`, `deesser`, `acompressor`, `sidechaincompress`, `loudnorm`) give a deterministic chain with no extra install.
- **DeepFilterNet** (MIT or Apache-2.0, code and weights) removes steady noise without chopping speech. It runs far faster than real time on one CPU core.
- **ffmpeg-normalize** (MIT) does the two-pass EBU R128 normalisation when installed. Without it, a two-pass ffmpeg `loudnorm` run in linear mode is used.

Denoise `auto` measures the room tone relative to speech loudness. If it is quiet enough (below about -45 dB relative), no denoise is applied. Otherwise DeepFilterNet is used when present, else ffmpeg `afftdn`.

Loudness target: YouTube's reference is about -14 LUFS and it turns loud audio down but never quiet audio up. The default here is -16 LUFS, which keeps more dynamics for speech. Set `audio.target_lufs = -14` if you prefer to match the reference.

Alternatives:

| Tool | Licence | Note |
|---|---|---|
| ffmpeg `arnndn` (RNNoise) | BSD-3-Clause | Lighter denoise option. |
| LSP Plugins | LGPL-3.0 | Plugin only, roadmap (via `lv2apply`). |
| pedalboard | GPL-3.0 | Plugin only; never imported by core. |
| pyloudnorm | MIT | Loudness measurement. |
| Silero VAD | MIT | Roadmap: speech mask for music ducking. |
| python-audio-separator | MIT code; weights vary | Plugin only (separating game or desktop audio). |

### Installing DeepFilterNet

Rushes looks for a `deep-filter` executable on `PATH`. Download the prebuilt binary for your platform from the DeepFilterNet releases page (or build it with cargo) and put it on `PATH`. If `audio.denoise = "deepfilternet"` is set and the binary is missing, the stage fails with a message. With `auto`, it silently uses `afftdn` instead.

## Profile keys it reads

`[audio]`, `cut.fade_ms`, `qa.loudness_tolerance`, `qa.max_true_peak`.

| Key | Default | Meaning |
|---|---|---|
| `audio.target_lufs` | `-16.0` | Integrated loudness of the master (LUFS). |
| `audio.true_peak` | `-1.5` | True-peak ceiling (dBTP). |
| `audio.highpass` | `70.0` | High-pass filter in Hz for rumble; 0 is off. |
| `audio.denoise` | `"auto"` | `auto`, `off`, `deepfilternet` or `afftdn`. |
| `audio.compress` | `true` | Gentle 2:1 speech leveller before normalisation. |
| `audio.deess` | `false` | ffmpeg de-esser on the voice. |
| `audio.music` | `""` | Path to a music bed; empty is none. Record its licence yourself. |
| `audio.music_duck_db` | `18.0` | Music level under speech, in dB below the voice. |
| `cut.fade_ms` | `30` | Fade at every cut. |
| `qa.loudness_tolerance` | `1.0` | Output must be within this many LU of the target. |
| `qa.max_true_peak` | `-1.0` | Output true peak must be at or below this. |

## Inputs and outputs

- Input: `work/voice.wav`, `work/edl.json`, and `work/words.json` if present (used to measure room tone in pauses).
- `work/mix.wav`: the finished audio, 48 kHz mono.
- `work/audio.json`: measurements before and after (integrated loudness, true peak, loudness range, crest factor, room-tone floor, clipped samples), the steps applied, and the gate results.
- Intermediate files: `work/voice_edit.wav`, `work/voice_clean.wav`, `work/voice_music.wav`.

The stage fails when the integrated loudness misses the tolerance, the true peak is above the limit, or any sample clips.

## GPU and hardware

CPU only. The hardware table lists `cpu` as the single backend for this stage.

## How to drive it

```
rushes run <take> --profile talking-head --only audio
rushes run <take> --profile talking-head --set audio.target_lufs=-14 --only audio
rushes run <take> --profile talking-head --set audio.denoise=deepfilternet --only audio
rushes run <take> --profile talking-head --set audio.music=./bed.wav --set audio.music_duck_db=16 --only audio
```

Changing an audio key re-runs `audio`, then `render` and everything after it.

## How to update the tool

Registry ids: `ffmpeg-voice-chain`, `deepfilternet3`, `ffmpeg-normalize`, `pyloudnorm`, `silero-vad` (roadmap), `lsp-plugins` and `pedalboard` and `python-audio-separator` (plugins).

```
rushes deps check deepfilternet3 ffmpeg-normalize
rushes deps bump ffmpeg-normalize
```
