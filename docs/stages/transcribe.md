# transcribe

**Layer:** words

## What it does

Produces a word-timed transcript in master-audio time, then groups the words into sentences. A sentence ends at `.`, `?` or `!`, or at a long pause after at least four words, because unscripted speech runs on. Later stages cut, caption and chapter by sentence id, so this stage defines the units the whole pipeline works with.

## v0.1 status

**Full.** Three engines work: whisper.cpp, faster-whisper, and a sidecar transcript you supply. On the roadmap: WhisperX forced alignment (tighter word boundaries and speaker labels) and Parakeet through onnx-asr (a CPU-friendly engine that leaves the GPU free).

## Why this tool

- **whisper.cpp** (MIT, Whisper weights MIT) runs on every hardware profile and is the default when a model is configured. `large-v3-turbo` is the recommended model.
- **faster-whisper** (MIT) is the Python fallback: CPU int8, or CUDA float16.
- **Sidecar** lets you reuse a transcript you already trust.

Alternatives:

| Tool | Licence | Note |
|---|---|---|
| WhisperX | BSD-2-Clause (alignment models vary) | Roadmap: word alignment and diarization. |
| Parakeet TDT 0.6B v3 via onnx-asr | MIT code; weights CC-BY-4.0 | Roadmap: CPU ASR. Weights need attribution. |
| CrisperWhisper | Code MIT; weights CC-BY-NC-4.0 | Plugin only (non-commercial weights). Keeps verbatim fillers ("um"). Opt-in on the roadmap, never a default. |

Whisper models tend to drop fillers and repeats, so filler handling does not rely on the text alone. See [retakes](retakes.md).

## Profile keys it reads

`[transcribe]`, `hardware.accel`, and `lint.proper`.

| Key | Default | Meaning |
|---|---|---|
| `transcribe.engine` | `"auto"` | `auto` uses a sidecar file if present, else whisper.cpp (when `whisper-cli` and a model are configured), else faster-whisper, else none. Also `whisper.cpp`, `faster-whisper`, `sidecar`, `none`. |
| `transcribe.model` | `"small"` | faster-whisper model name (tiny, base, small, medium, large-v3, large-v3-turbo, distil-*). |
| `transcribe.whisper_cpp_model` | `""` | Path to a ggml model for whisper.cpp. The environment variable `RUSHES_WHISPER_MODEL` overrides it. |
| `transcribe.language` | `"en"` | Spoken language code, or `auto`. |
| `transcribe.sentence_gap` | `1.6` | A pause longer than this (seconds) also ends a sentence once it has 4 or more words. |
| `transcribe.verbatim` | `"auto"` | `on`: prime the recogniser with a disfluent prompt so it writes fillers ("uh", "um") down instead of dropping them and stretching the next word over them. `auto`: on when `cut.fillers`, `cut.repeats` or `cut.false_starts` is `remove`. `off`. No prompt for `transcribe.language = auto` (a prompt in one language would steer the detection). |
| `transcribe.align` | `"auto"` | `ctc`: force-align the words on the audio (wav2vec2-base-960h, Apache-2.0, on onnxruntime; English), 20 ms word onsets. `none`: the recogniser's times. `auto`: `ctc` when word-level trims are on and the model is fetched (for a `.srt`/`.vtt` sidecar too; a JSON sidecar's times are taken as exact). |
| `hardware.accel` | `"auto"` | Used to pick the faster-whisper device. |
| `lint.proper` | `{}` | Spelling fixes applied to words: lower-case word to correct form. |

Environment: `RUSHES_WHISPER_BIN` (path to `whisper-cli`), `RUSHES_WHISPER_MODEL`, `RUSHES_MODELS` (faster-whisper model download folder).

## Inputs and outputs

- Input: `work/voice.wav`, and a sidecar file in the take folder if present. Sidecar names, in order: `transcript.json`, `words.json`, `transcript.srt`, `transcript.vtt`.
- `work/words.json`: `{schema, words: [{i, w, t0, t1}]}`.
- `work/sentences.json`: `{schema, sentences: [{id, w0, w1, t0, t1, text}]}`.
- `work/transcript.txt`: one line per sentence, `[id] start-end text`. Use this to read sentence ids for `edits.json`.
- `work/transcribe.json`: engine used, counts, `timing` (`aligned`, `asr`, `sidecar`, `none`) and `verbatim`. Aligned words keep the recogniser's times in `asr_t0`/`asr_t1`. `unheard` lists words the recogniser wrote that the audio does not hold (alignment found no letters for them where they would be, and every word around them aligns without them; a misheard word is never dropped): they are left out of `words.json`, so no caption, trim, chapter or description shows them. `work/voice16.wav` is the 16 kHz copy fed to the engine.

Sidecar formats: JSON as `[{"w", "t0", "t1"}]` or `{"words": [...]}`; SRT and VTT cue text is spread evenly across the cue, so word timing from those is approximate.

If no engine is available the stage writes an empty transcript and logs a warning. Word-based stages then fall back to silence detection.

## Verbatim words and aligned times (word-level cuts)

Whisper drops most fillers and stretches the neighbouring words over them; on the README demo take (52.3 s, 11
fillers, 2 false starts) whisper.cpp large-v3-turbo wrote 0 fillers and drifted up to 1.4 s from the audio. With
`transcribe.verbatim` it wrote all 11, and the CTC alignment put every word back on its onset. Both are what
`cut.fillers = "remove"` needs, so both switch on with it (`auto`). Alignment needs onnxruntime (the `align`
extra, also in `rushes[all]`) and the model, which is in the core set:

```
pip install "rushes[align]"
rushes models fetch --core      # includes wav2vec2-base-960h-onnx (378 MB, Apache-2.0)
```

Numbers are spelled out for the aligner ("2023" -> "twenty twenty three", "10%" -> "ten percent", "3rd" -> "third"; a
four-digit number from 1100 to 2099 reads as a year), because the model reads letters. A take that opens on a number
used to leave that word unaligned, with the recogniser's late time standing, so the video began inside it.

A last sentence that reaches the end of the recording is split at its last pause of 0.5 s or more (at least three words
before it), so the cut can drop only the part the recording cuts off (`cut`, "How the video begins and ends").


`rushes doctor` reports whether filler cuts can run (`filler_alignment` in `--json`). Without the model and
onnxruntime the transcript keeps the recogniser's times, and `cut` lists the trims and keeps them (`why: unaligned`).
That is never silent: transcribe (or cut, when the transcript comes from the cache) logs one `WARNING` and emits a
`notice` event whose fix names only what is missing (the model, onnxruntime, or `transcribe.align`), and
`work/transcribe.json` records it (`align`: `problem`, `fix`, `rerun`, `level`, and `missing` model ids when the
model is what is missing; the notice's `models` lists only those). With
`models.auto_fetch_core = true` a missing model is fetched on first need instead. While the install cannot align,
the transcribe key holds one token for it, so the next run after the fix re-transcribes and aligns by itself. A take
in another language gets one info notice (no aligner yet; `cut.fillers = "keep"` drops it) and no key change,
whatever `transcribe.align` says. With `models.auto_fetch_core` the model is fetched even when onnxruntime is
missing too; the notice then names only onnxruntime. If that fetch fails, its warning and notice are the only pair
for the degraded alignment outcome; missing onnxruntime does not add another notice.
Only English has an alignment model so far; `transcribe.align = ctc` on another language stops (before the recogniser runs) with a fix that names
it (use `auto` and the trims stay in, or a `transcript.json` sidecar with exact times).

The forced path is always *some* path, so each chunk (up to 25 s of words) is scored: the mean log-probability of its
letters at their spikes (at least -2.0) and the share of spikes the model gives 0.5 or more (at least 75 %). On the
demo take right words scored -0.24 to -0.78 with 91-94 % sure spikes; shuffled, foreign or time-reversed words -5.5
to -8.6 (26-46 %); words 8 s off their audio -3.8 to -4.1 (60-67 %). A chunk below either bar keeps the recogniser's
times. Fillers are left out of every score (the model never learnt them, so a right but very disfluent chunk would
fail). Inside a passing chunk each word is judged too: the mean over the non-filler words within two of it must be
at least -1.7, and a non-filler word's own letters at least -6.0 (a lone wrong word among four right ones can lift its
window; its own letters cannot). On the demo take right words' windows went down to -1.51 and own scores to -5.3
("a"); words swapped at random (20 %, 30 trials) had windows of -1.85 or less and own scores below -6.0 97 % of the
time. A second speaker (another public-domain NASA GSFC interview, 300 s, 700 words) held the same bars with
less room: 683 of 700 words aligned, the 17 that did not (2.4 %) sat in repeats ("the, the"), around a lone
filler or in a chunk the recogniser had misplaced, with windows down to -2.12; swapped words were caught 98 % of the
time (windows below -1.7 92 %, own scores below -6.0 95 %). A right word that fails costs little (it keeps its
recogniser times and a trim next to it is not cut); a wrong word placed costs a bad cut, so the bars stay where they
are. A word that fails keeps the recogniser's times. Every word in `work/words.json` says `aligned: true` or `false`
and keeps the recogniser's `asr_t0`/`asr_t1`.

The words stay in the recogniser's order, never re-sorted, and never overlap: a run of words that did not align sits
between the aligned words around it (each its recogniser times clamped into that room; with under 20 ms a word, the
aligned words around the run join it until there is room; a run whose clamped times collapse is spread evenly), the
chunk after a failed one never searches before that chunk's recogniser end (less 1.4 s, the most the recogniser
drifted on the demo take), and each chunk aligns the previous chunk's last word again (placed at a chunk's end with
nothing after it, a word can run late and push the next chunk's first words late; on the demo take "right?" ran 0.6 s
into "So Montreal"; if it fails there it is placed with the words that did not align, never kept where its new
neighbours may now sit). An aligned filler keeps its letters' times in `t0`/`t1` and gets `gap_t0`/`gap_t1`, the
whole gap between the aligned words around it: its letters' spikes are not its sound, the gap is where it must be.
Only `cut`'s word-level trims read the gap (to find a removed filler's sound, and to keep a kept filler's gap out of a
removal next to it); pause tightening, captions and loudness see the letters' times, so a kept filler never hides the
pause around it. `work/trims.json` `aligned_share` (and the cut log line) says what share of words aligned.

`transcribe.verbatim = auto` primes the recogniser only when the words will be aligned: without alignment (no model,
no onnxruntime, a language without a model) the fillers could never be cut and would only show in the captions.
`transcribe.json` `timing` is `aligned` when alignment ran, `sidecar` for a JSON sidecar, `asr` for recogniser or
`.srt`/`.vtt` times.

Cost, measured on a 16-core box: about 5 s of CPU wall time per minute of take when the box is idle, 12 s on a busy
one (5-12 min per hour of take). Peak memory about 1 GB (the model) plus about 30 MB per minute of take (the whole take
is read and its emissions kept), so about 2.8 GB for an hour; streaming the audio is not done yet.

## GPU and hardware

| Engine | Backends (fastest first) |
|---|---|
| whisper.cpp | cuda, vulkan, metal, rocm, cpu |
| faster-whisper | cuda, cpu |

whisper.cpp uses whatever backend the `whisper-cli` binary was built with; Rushes does not choose it. For faster-whisper, `hardware.accel = auto` or `cuda` uses a CUDA device when CTranslate2 can see one (float16), otherwise CPU int8. A GPU start-up failure falls back to CPU. Run `rushes doctor` to see what was detected.

## How to drive it

```
rushes run <take> --profile talking-head --only transcribe
rushes run <take> --profile talking-head --set transcribe.engine=faster-whisper --set transcribe.model=large-v3-turbo --only transcribe
rushes run <take> --profile talking-head --set transcribe.sentence_gap=1.2 --only transcribe
```

To use your own transcript, put `transcript.json` (or `.srt`, `.vtt`) in the take folder. To fix a misheard name everywhere, add it to `lint.proper` in the profile.

## How to update the tool

Registry ids: `whisper-cpp`, `whisperx` (roadmap), `parakeet-tdt-0-6b-v3-via-onnx-asr` (roadmap), `crisperwhisper` (plugin). faster-whisper is pinned through the `asr` extra in `pyproject.toml`.

```
rushes deps check whisper-cpp
rushes deps bump whisper-cpp
```
