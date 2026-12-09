# Your first video

This tutorial takes the CC0 sample take that ships with Rushes from raw footage to a checked master, a vertical short
and thumbnails, then changes one decision and re-runs. It needs no GPU, no model download and no network: the take
comes with its transcript. It takes about ten minutes, most of it reading.

You need Python 3.11 or newer and `ffmpeg` on your `PATH`.

## 1. Install and check the machine

```bash
pip install rushes
rushes doctor
```

`rushes doctor` lists what your machine can use: CPU count, GPUs, the ffmpeg encoders that actually work, optional
tools and Python extras. Nothing in this tutorial needs more than ffmpeg. (Working from a clone instead: `uv sync`
then prefix every command with `uv run`.)

## 2. Look at the take

```bash
ls examples/sample-take
# MANIFEST.md  take.mp4  transcript.json
```

`take.mp4` is a 51-second synthetic talking take with deliberate retakes ("let me say that again"), a filler "um" and
long pauses. A **take** is just a folder with your media; `transcript.json` is optional (without it Rushes
transcribes the audio itself once you install `rushes[asr]`).

## 3. Run it

```bash
rushes run examples/sample-take --profile talking-head
```

Each stage prints one line as it starts and finishes. On a laptop CPU the whole run takes well under a minute. The results
land next to the take:

```text
examples/sample-take/_rushes/talking-head/
  out/master.mp4        the finished video, captions burned in
  out/captions.srt|vtt  caption tracks
  out/meta.json         title, description with chapters, tags, privacy = private
  out/thumbnail_1.jpg   the best thumbnail candidate (thumbnails.json has every scorecard)
  out/short_1.mp4       a vertical clip
  out/qa.json           every gate with its measured value
  work/                 what each stage decided: transcript, retake flags, EDL, audio report ...
```

Open `out/master.mp4`: the retakes, the "um" and the long pauses are gone, the sound is levelled to -16 LUFS and the
captions follow the words. Then open `out/qa.json` and look at `pass` and `failed`: nothing is derived from a master
that fails a gate.

## 4. See why it cut what it cut

```bash
cat examples/sample-take/_rushes/talking-head/work/transcript.txt
rushes review examples/sample-take --profile talking-head
```

`transcript.txt` lists every sentence with its id and source times; `work/edl.json` says which were cut
(`cut_sentences`: here 2, the false start; 4, the "um"; 5, the first try at the pacing sentence; 6, "let me say that
again"). `rushes review` writes `out/review/review.md`: a filmstrip and waveform at every cut, the gate table and the
transcript marked kept or cut with the retake flags, so you can check the edit without scrubbing through the video.

## 5. Change one decision and re-run

Keep a sentence the retake detector cut, or cut one it kept, with an `edits.json` in the take folder (sentence ids from
`transcript.txt`). Say you prefer the first try at the pacing sentence:

```bash
echo '{"keep": [5], "cut": [7]}' > examples/sample-take/edits.json
rushes run examples/sample-take --profile talking-head
```

Only the stages that read the edits and the ones downstream re-run; ingest, analysis, transcription and the retake
analysis come from the cache. The same goes for a profile change:

```bash
rushes run examples/sample-take --profile talking-head --set cut.max_pause=0.5
```

re-runs the cut and everything after it, nothing before. Delete `edits.json` to go back.

## 6. Make it yours

```bash
rushes profile new my-show --extends talking-head
rushes profile explain my-show --keys cut
```

`profiles/my-show.toml` starts empty except for `extends`: add only what differs (`[cut] max_pause`, `[captions]`,
`[audio] target_lufs` ...). Every key is in the [profile reference](../profile-reference.md).

## Where next

- Blur the background behind a speaker: [how-to/background-blur.md](../how-to/background-blur.md).
- Put your camera over a screen recording: [how-to/camera-overlay.md](../how-to/camera-overlay.md).
- Lower thirds, link cards and end cards: [how-to/graphics.md](../how-to/graphics.md).
- What each stage does and why it uses the tool it does: [stages/](../stages/README.md).
