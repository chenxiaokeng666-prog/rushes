# audio

**Layer:** picture

## What it does

Cuts the master audio to the edit list, finishes the voice, optionally mixes a ducked music bed and placed sound effects, and brings the result to a loudness target under a true-peak ceiling. It then measures the output and applies the gates. The result is `work/mix.wav`, which `render` muxes into the master with the one AAC encode.

**Joins** (`audio.joins`, both chains). `crossfade` (default): at every join between pieces that do not touch in the source, the outgoing piece runs on into its handle and the incoming one starts early in its own. They overlap for `audio.crossfade_ms` (10 ms) around the cut with equal-power (quarter-sine) gains. The room tone on the two sides is uncorrelated, so its power stays constant: a cut never drops to digital silence. Every piece keeps exactly its own sample count, so picture timing and the frame-count and A/V gates do not move. Handles clamp to a third of each piece, and pieces that touch in the source pass through untouched. Where no handle fits (a piece at the very start or end of the source), that join gets short in-piece fades instead of a butt splice. `roomtone`: the `cut.fade_ms` fades, with the take's own room tone laid under each fade at the complementary power. The room tone is the quietest pause frames, at least 120 ms from any word, joined by sine-window overlap-add (`rushes.audio.chain.room_tone`). `fade`: the v0.1 fades to and from silence. The head and tail of the edit fade from and to silence in every mode.

Two chains, picked by `audio.chain`:

**`voice`** (default): the measured voice finish chain in `rushes.audio.chain`, written in numpy/scipy. Every threshold is relative to the take, so a quiet take and a hot take are treated the same:

1. Pre-gain to a -23 LUFS working level. Float input that peaks over full scale (a hot track recorded in float keeps its overs) is first scaled down to peak 1.0; this is a pre-scale, not a declip, so clipped tops are not rebuilt. Clipped input is listed under `warnings` in `work/audio.json`, which points to a raw microphone track (`ingest.audio_track`).
2. High-pass at `audio.highpass` Hz (3rd-order Butterworth, 18 dB/octave).
3. De-plosive (`audio.deplosive`): only the band under 150 Hz is turned down, and only when it bursts 6 dB over its own 95th percentile, by at most 10 dB. The voice's fundamental also lives in that band, which is why the band's own level is the reference.
4. Denoise, planned from the pause-floor gate. The chain works out how far the room tone in the pauses must come down so that, after the gain to the target, it lands under `qa.max_pause_floor`. Denoise runs when that is needed, or when the room tone at the working level is above -62 dBFS. It uses DeepFilterNet when its `deep-filter` binary is installed, else ffmpeg `afftdn`, and takes 4-12 dB. The room tone is measured again afterwards, and the denoiser's latency is measured and removed so the voice stays on its words.
5. Downward expander (`audio.expander`): 2:1 below a threshold 12 dB over the measured room tone, kept between the take's loudness -30 and -18 dB so that quiet speech on a noisy take is never expanded. At most -8 dB. It opens 6 ms early, holds 50 ms and closes over about 60 ms, so pauses get quieter without a gate's chop.
6. Static EQ (`audio.eq`, flat by default): peaking bells `[Hz, Q, gain dB]`.
6b. Warmth (`audio.warmth`, **on by default**; saturation and parallel compression stay opt-in). The A/B/C listening test on the NASA excerpt (A neutral, B bell + mud cut, C B + saturation) picked B, which is the default. These steps run in order:
   - A broad bell (Q 0.8) of `audio.warmth_shelf_db` (2 dB) on the chest. It is centred at 1.25 times the voice's own median pitch, clamped to 160-200 Hz (above qa's boom band), so a low voice gets it lower and a high voice higher. With `audio.warmth_guard` (on by default), the bell is eased only when the measured voice is at risk of boom: its median pitch is below 110 Hz or its 150-400 Hz energy share is above -3 dB relative to the whole. A normal 145 Hz voice keeps the configured 2 dB bell; setting the guard to false always keeps the configured gain. The pitch is a deterministic autocorrelation estimate over the loud voiced frames (`chain.voice_f0`). With no measurable pitch (fewer than 5 voiced frames), the bell sits at 160 Hz, `bell_reason` says why, and a measured rise over 0.2 dB under 150 Hz is the fallback boom-risk test.
   - With `audio.warmth_mud_cut`, a bell at 300 Hz removes any 150-400 Hz share that sits more than 1 dB over the source's, at most 4 dB. It never cuts a voice that is not muddy.
   - `audio.warmth_saturation` (0-1, default 0, opt-in): light tube-style saturation, an asymmetric tanh run at 4x oversampling, so no harmonic folds back.
   - `audio.warmth_parallel` (0-1, default 0, opt-in): parallel compression, a fast 4:1 copy mixed under the voice.

   The high-pass (`audio.highpass`, 70 Hz) still removes rumble under the bell. qa's `lowmid` and `boom` gates (below) keep warmth from turning boxy or boomy, and tone match and `harshness` catch any brightness the saturation adds.
7. De-esser (`audio.deesser`, on by default): a split band, **adaptive, not a fixed 5-9 kHz**. The band is centred on the spectral centroid (3-12 kHz, clamped to 4.5-8 kHz) of the take's own most sibilant frames, ±0.43 octave, so it spans from 4.5 kHz up to about 10.8 kHz (at most 0.45 x the sample rate). Its lower edge never goes under 4.5 kHz, so a voice with few sibilants keeps its presence band. Only that band is turned down; the rest of the spectrum passes untouched. It acts where the band exceeds loud speech minus 6 dB, or comes within 3 dB of the broadband level at that moment (the band dominating the voice: an "s", however quiet the take). Ratio 3:1, at most -8 dB.
8. AIR (`audio.air_db`, off by default): after de-essing, an optional 10 kHz high shelf adds 1-2 dB in the top octave. It does not boost the 2-5 kHz presence band. Tone match treats this explicit top-octave lift as intentional while continuing to correct accidental brightness elsewhere.
9. Speech leveller (`audio.level_lra`): slow gain riding before the compressor. It measures K-weighted three-second windows of timed speech and reduces excess variation toward the target LRA. Words separated by at most 0.5 s form one phrase, so the gain builds to the intended correction instead of returning to unity at every ordinary word gap. Gain is capped at ±6 dB and moves no faster than 3 dB/s (0.6 s attack, 1.5 s release); it returns to unity inside each phrase edge, and samples outside timed phrases are unchanged. Without word timings the leveller is skipped with a warning rather than treating arbitrary loud audio as speech. `0` is off; spoken-format profiles use `4.0` LU because it makes phrase levels even while the existing crest, limiter-share, pause-floor and tone gates still pass.
10. Compressor (`audio.compress`): RMS 2:1 at the working level (20 ms attack, 300 ms release, soft knee). This catches syllable-scale variation after the slower phrase riding.
11. Tone match (`audio.tone_match`, on by default): compression and peak catching lift consonants against vowels, which can make the voice brighter than its source. When the processed voice's energy above 5 kHz, relative to the whole band, is more than 0.5 dB over the source (plus any explicit AIR shelf), a high shelf at 4 kHz takes the excess back (at most 4 dB). It never boosts.
12. Peak catcher: a look-ahead limiter set so that peaks end 16 dB over the loudness that is left, or less where the true-peak ceiling needs it (at -14 LUFS and -1.5 dBTP, about 14.9 dB). Its gain reduction is reported (`gr_max_db`, `gr_p99_db`).
13. Linear gain to `audio.target_lufs` (no dynamic loudness normalisation, so nothing pumps).
14. Music bed (`audio.music`, kept stereo; a mono file goes on both channels): looped to length, sitting `music_duck_db - duck_db` under the voice. It ducks another `duck_db` while the voice speaks, using the words as the speech mask. Pauses between words shorter than `duck_hold` (1.2 s, measured between the words, not the padded speech mask) are held ducked, so the bed does not swell in every breath; it rises only in real gaps. Then the `duck_attack` and `duck_release` ballistics.
15. SFX bus: each event is measured on its own (max momentary loudness) and placed a set distance under the voice's 95th-percentile momentary loudness.
16. Master: a stereo bus, with the mono voice and SFX centred at -3 dB per channel (the same pan law ffmpeg uses, so loudness is unchanged) and the beds as they are. Then a linear gain solved with the limiter in the loop, so it lands within 0.05 LU of the target, then a linked 4x-oversampled look-ahead true-peak limiter at `audio.true_peak` - 0.1 dB as a safety that should rarely act.

Loudness is measured with ITU-R BS.1770-4 in numpy and checked against pyloudnorm in the tests.

No step may produce a sample that is not a number. Every step's output is checked. A few stray NaN or Inf samples (at most 1 in 1000) are set to 0, logged, and listed under `stages.nonfinite`; more than that stops the stage with a plain message that names the step. Before any gate, the stage also checks every bus it wrote (`voice_bus`, `fx_bus`, `mix`). In v0.3 a de-esser NaN on a hot OBS mic track (loud speech, then digital silence) turned the whole mix into full-scale noise. The cause was the running mean square going slightly negative after loud audio; it is now clamped at 0.

**`simple`**: the v0.1 chain, unchanged except for timing. Its afftdn and trim-limiter latencies are now taken back, so the audio stays on the picture. It runs high-pass, denoise (only when the room tone needs it), the optional ffmpeg de-esser (`audio.deess`), a gentle 2:1 leveller, an optional music bed with sidechain ducking, two-pass loudness normalisation, measurement, and one linear trim if the loudness is still off. Its output is then centred in stereo (-3 dB per channel, loudness kept) and measured there, so its levels are per channel like qa's. Its music bed is the v0.1 sidechain duck: mono, no hold. The stereo bed and the duck hold (PF8) need `audio.chain = "voice"`.

**Soundscape** (`[sound]`, v0.3): the music bed by section (intro / body / outro), the room ambience under the whole
voice, and the licence records are planned and mixed here through `chain.finish(beds=...)`, before the gain solve.
SFX are mixed later by the `sfx` stage. See [soundscape](soundscape.md).

## Gates

With the voice chain, `audio` gates the finished mix (and `qa` gates the delivered AAC again):

| Gate | Passes when | Key |
|---|---|---|
| `integrated` | Integrated loudness is within the tolerance of the target. | `qa.loudness_tolerance` |
| `true_peak` | True peak is at or below the limit. | `qa.max_true_peak` |
| `crest` | Voice crest (sample peak, and the median over 400 ms windows, against speech RMS) is at least the minimum. Natural speech is 13-16 dB; limiter-flattened speech is 8-10 dB. | `qa.min_crest` |
| `limiter` | The master limiter takes more than 0.5 dB off for less than this share of the time. | `qa.max_limiter_share` |
| `pause_floor` | Room tone in the pauses (10th percentile of 50 ms frames at least 120 ms from any word) is at or below the limit. | `qa.max_pause_floor` |
| `no_clipping` | No sample reaches full scale. | |

`qa` also gates the tone of the finished voice, on both chains. It compares `work/voice_bus.wav` (the voice chain's output, before any music bed or SFX) with `work/voice_edit.wav` (the spliced source), on speech frames. The voice bus is used, not the delivered mix: a bed 18 dB under the voice moves the mix's ratios by several dB without saying anything about the voice. The delivered audio's ratios are recorded as information only (`info.tone.mix`).

- `harshness`: the voice may be at most `qa.max_harshness` (1 dB) brighter than its source. Brightness is the speech frames' energy above 5 kHz relative to the whole band (`audiolab.hf_ratio`). A voice more than 2.5 dB darker than its source gets a notice ("may sound dull", naming `audio.deesser` and `audio.eq`), never a failure.
- `lowmid`: the 150-400 Hz share within `qa.max_lowmid` (3 dB) of the source's, either way.
- `boom`: the share under 150 Hz at most `qa.max_boom` (-6 dB), or no more than 1.5 dB over the source's. The latter
  admits the normal spectral rise from the default 2 dB warmth bell when the warmth guard finds no boom risk.

`out/qa.json` `info.tone` holds the source, voice and mix ratios and the deltas; `info.harshness` holds the harshness numbers.

`out/qa.json` `info.voice_dynamics` is informational, never a gate. `voice_lra` is p95-p10 of the VAD-gated
three-second speech series. `speech_p90_30s_lufs` lists that series' p90 for every 30-second wall-clock window that
contains speech, and `speech_p90_spread_db` is the spread between those values. The 100 ms analysis frames are selected
by overlap with timed phrases, so short and point-aligned words are retained while between-phrase pauses do not count.
Without word timings the measurement is reported as not measured because speech is not confirmed.

`qa` also checks `audio_offset` for both chains. It cross-correlates the delivered audio against the spliced source voice (`work/voice_edit.wav`), which is in sync with the picture by construction, and allows half a frame. It is skipped when an intro or outro is joined.

A failing gate stops the run with a plain-language cause and a concrete fix (`rushes.gatehelp`), then the gate names and the measured values. For example, a NaN crest reads: "The voice track is clipped or corrupted (crest factor not a number)", with the fix "Try ingest.audio_track = 1 ('Mic raw (edit)'), or turn the de-esser off with audio.deesser = false". The other track it suggests comes from the track choice in `work/ingest.json`. The cause and the fix go to the JSON envelope, state.json and the `error` event. Gate names listed in `qa.warn_only` only warn.

`pause_floor` is in `qa.warn_only` by default until real takes show how often the gate is reachable. When denoise and the expander cannot reach it, `work/audio.json` carries `pause_floor: "unreachable (needs X dB, chain max Y dB: ...)"` with a fix: record in a quieter room or closer to the mic, install deep-filter, or raise `qa.max_pause_floor`. A value that could not be measured is recorded as `not measured` and fails its gate: a pause floor without words, or a missing limiter share in `qa`.

## v0.1 status

**Full.** The voice chain and its gates are in place, and the v0.1 chain remains available as `simple`. Planned: Silero VAD for the speech mask when no words are available (until then the voice level is used), and LSP Plugins as an optional plugin chain.

## Why this tool

- **FFmpeg filters** (`highpass`, `afftdn`, `deesser`, `acompressor`, `sidechaincompress`, `loudnorm`) give a deterministic chain with no extra install.
- **DeepFilterNet** (MIT or Apache-2.0, code and weights) removes steady noise without chopping speech. It runs far faster than real time on one CPU core.
- **ffmpeg-normalize** (MIT) does the two-pass EBU R128 normalisation when installed. Without it, a two-pass ffmpeg `loudnorm` run in linear mode is used.

Denoise `auto` measures the room tone. In the voice chain it is measured in the pauses at the -23 LUFS working level, and denoise runs only above -62 dBFS. In the simple chain it is measured relative to speech loudness, and denoise runs only above -45 dB. Either way, DeepFilterNet is used when present, else ffmpeg `afftdn`.

- **numpy/scipy** (BSD-3-Clause) carry the voice chain: zero-phase band splits, envelopes and ballistics at 1 ms, and a look-ahead limiter on 4x-oversampled peaks. Each stage is a small function you can read and test.

Loudness target: `audio.target_lufs = "platform"` (the base default) takes the first listed platform's `loudness_reference_lufs`, and `qa.max_true_peak = "platform"` takes its `true_peak_dbtp`. For `youtube` that is -14 LUFS / -1.0 dBTP. YouTube turns loud audio down to about -14 but never turns quiet audio up, so a -16 master plays 2 dB quieter than its neighbours. `rushes profile explain` names the platform file as the source. A number in the profile wins; set `audio.target_lufs = -16` to keep more dynamics. `audio.true_peak` (-1.5) is the mix's limiter ceiling. It sits 0.5 dB under the delivered ceiling, as headroom for the AAC encode's inter-sample overshoot; qa gates the delivered master at `qa.max_true_peak`.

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

`[audio]`, `cut.fade_ms`, `qa.loudness_tolerance`, `qa.max_true_peak`, `qa.min_crest`, `qa.max_limiter_share`, `qa.max_pause_floor`, `qa.warn_only`.

| Key | Default | Meaning |
|---|---|---|
| `audio.target_lufs` | `"platform"` | Integrated loudness of the master (LUFS); `platform` = the platform file's (youtube: -14). |
| `audio.true_peak` | `-1.5` | True-peak ceiling of the mix (dBTP), under the delivered ceiling. |
| `audio.joins` | `"crossfade"` | `crossfade`, `roomtone` or `fade` (v0.1): how pieces join. |
| `audio.crossfade_ms` | `10.0` | Equal-power crossfade length at each join (ms, 2-30). |
| `audio.highpass` | `70.0` | High-pass filter in Hz for rumble; 0 is off. |
| `audio.chain` | `"voice"` | `voice` (measured finish chain) or `simple` (v0.1). |
| `audio.denoise` | `"auto"` | `auto`, `off`, `deepfilternet` or `afftdn`. |
| `audio.compress` | `true` | Gentle 2:1 speech compressor (both chains). |
| `audio.deess` | `false` | simple chain: ffmpeg de-esser on the voice. |
| `audio.deplosive` | `true` | voice chain: dynamic dip under 150 Hz on pops. |
| `audio.expander` | `true` | voice chain: downward expander for quieter pauses. |
| `audio.eq` | `[]` | voice chain: static EQ bells `[Hz, Q, gain dB]`; flat by default. |
| `audio.deesser` | `true` | voice chain: split-band de-esser on the take's own sibilance band. |
| `audio.level_lra` | `0.0` | voice chain: speech-only LRA target for slow gain riding before compression; 0 off, 3-5 on. Spoken-format profiles set 4.0. |
| `audio.air_db` | `0.0` | voice chain: 10 kHz AIR shelf after de-essing; 0 off, 1-2 dB on. |
| `audio.warmth` | `true` | voice chain: chest bell from the voice's pitch + mud cut on measured excess. |
| `audio.warmth_guard` | `true` | voice chain, with warmth: ease the bell only below 110 Hz f0 or above -3 dB in the 150-400 Hz share. |
| `audio.warmth_shelf_db` | `2.0` | voice chain, with warmth: chest bell gain (dB, 0-4). |
| `audio.warmth_mud_cut` | `true` | voice chain, with warmth: cut 300 Hz only on measured excess over the source. |
| `audio.warmth_saturation` | `0.0` | voice chain, with warmth: oversampled tube-style saturation (wet share 0-1). |
| `audio.warmth_parallel` | `0.0` | voice chain, with warmth: parallel compression (share 0-1). |
| `audio.tone_match` | `true` | voice chain: a high shelf takes back any brightness the chain added (never boosts). |
| `audio.duck_db` | `12.0` | voice chain: how far the music dips while the voice speaks. |
| `audio.duck_attack` | `0.05` | voice chain: ducking attack (s). |
| `audio.duck_release` | `0.5` | voice chain: ducking release (s). |
| `audio.duck_hold` | `1.2` | voice chain: pauses shorter than this (s) keep the music ducked. |
| `audio.music` | `""` | Path to a music bed; empty is none. Record its licence yourself. |
| `audio.music_duck_db` | `18.0` | Music level under speech, in dB below the voice. |
| `cut.fade_ms` | `30` | Fade at every cut with `audio.joins` `roomtone` or `fade`. |
| `qa.loudness_tolerance` | `1.0` | Output must be within this many LU of the target. |
| `qa.max_true_peak` | `"platform"` | Delivered true peak must be at or below this (youtube: -1.0). |
| `qa.min_crest` | `9.0` | voice chain: minimum voice crest (dB). |
| `qa.max_limiter_share` | `0.05` | voice chain: most time the master limiter may be in gain reduction. |
| `qa.max_pause_floor` | `-55.0` | voice chain: loudest allowed room tone in the pauses (dBFS). |
| `qa.max_lowmid` | `3.0` | Finished voice 150-400 Hz share within this many dB of the source's. |
| `qa.max_boom` | `-6.0` | Finished voice share under 150 Hz at most this (dB), unless no boomier than the source. |
| `qa.max_harshness` | `1.0` | Finished voice (voice bus) at most this many dB brighter than its source (energy above 5 kHz). |

## Inputs and outputs

- Input: `work/voice.wav`, `work/edl.json`, and `work/words.json` if present (used to measure room tone in pauses).
- `work/mix.wav`: the finished audio, 48 kHz; stereo, the voice centred at -3 dB per channel (both chains). `render` delivers stereo AAC (`-ac 2`, `render.audio_bitrate` 384k); any mono audio is upmixed at -3 dB per channel, so its loudness is kept.
- `work/audio.json`: measurements before and after (integrated loudness, true peak, loudness range, crest, crest999, window crest, band balance, room-tone floor, clipped samples), every chain stage's numbers (`stages`, including the speech leveller's before/after LRA, gain range and maximum slope), the master limiter's share of time in gain reduction (`limiter_share`), the steps applied, and the gate results.
- Intermediate files: `work/voice_edit.wav`; voice chain: `work/voice_bus.wav`, `work/fx_bus.wav`; simple chain: `work/voice_clean.wav`, `work/voice_music.wav`.

## GPU and hardware

CPU only. The hardware table lists `cpu` as the single backend for this stage.

## How to drive it

```
rushes run <take> --profile talking-head --only audio
rushes run <take> --profile talking-head --set audio.target_lufs=-16 --only audio
rushes run <take> --profile talking-head --set audio.denoise=deepfilternet --only audio
rushes run <take> --profile talking-head --set audio.level_lra=4 --set audio.air_db=1.5 --only audio
rushes run <take> --profile talking-head --set audio.chain='"simple"' --only audio
rushes run <take> --profile talking-head --set audio.music=./bed.wav --set audio.music_duck_db=16 --only audio
```

Changing an audio key re-runs `audio`, then `render` and everything after it.

## How to update the tool

Registry ids: `ffmpeg-voice-chain`, `deepfilternet3`, `ffmpeg-normalize`, `pyloudnorm`, `silero-vad` (roadmap), `lsp-plugins` and `pedalboard` and `python-audio-separator` (plugins).

```
rushes deps check deepfilternet3 ffmpeg-normalize
rushes deps bump ffmpeg-normalize
```
