# The review pack (`rushes review`)

`rushes review <take> --profile <name> [--out RUN] [--frames N] [--json]` writes `out/review/` from a finished run.
It reads only what the run wrote and never re-runs a stage, so it is cheap to call after every `rushes run`. It is
meant for agents (and people) who want to check a cut without watching the whole master.

For the list of decisions with stable ids that feedback refers to (cuts, chapters, captions, graphics), see
`rushes review-pack` and its format in [reference/review-pack.md](reference/review-pack.md).

| File | What |
|---|---|
| `review.md` | One page: the master, an EDL summary (pieces, runtime, kept and cut sentences, warnings), the cut table, the gate table and the engines used |
| `review.json` | The same as an index: `cuts` (`n`, `t`, `frame`, `window`, `before_piece`, `after_piece`, `file`), `edl`, `pass`, `engines`, `plugins` |
| `cut_NNN.png` | A filmstrip and waveform of the master from 1.5 s before to 1.5 s after cut `NNN` (`--frames` frames, default 8), with word labels and pauses of 400 ms or more shaded |
| `gates.md`, `gates.json` | Every qa gate: `name`, `status` (`pass`, `fail`, `warn`), `warn_only`, and the measurement behind it; `notes` lists checks that were not run here (for example VMAF without libvmaf) |
| `transcript.md` | Every sentence in source time, kept or cut, with its retake flags |
| `contact.jpg` | The qa contact sheet: one frame every few seconds of the whole master |

A cut is the start of each kept piece after the first, frame-exact in master time (an intro shifts every cut by its
length). A thin red line marks the cut across the frames and the waveform; it sits at the centre of its strip unless it is within 1.5 s of either end of the master;
`review.json` has the exact window.

The strips are drawn by `timeline_view` from [video-use](https://github.com/browser-use/video-use) (MIT), vendored
unmodified under `rushes/vendor/video_use/` with its licence. The same helper is in `skills/video-use/helpers/` for a
close look at any range: `python skills/video-use/helpers/timeline_view.py out/master.mp4 <start> <end>`.

## Reading it as an agent

1. `rushes review <take> --profile <name> --json`: `data.pass` and `data.cuts` say whether and where to look.
2. On a failing run, open `gates.md`: the failing gate's detail column names the measurement; the fix is a profile
   key or `edits.json`, never code.
3. Look at the strips of cuts near anything suspicious: a word cut in half shows as a label at the strip centre with
   no gap in the waveform; a jump in picture shows as two very different frames either side of the centre.
4. `transcript.md` shows which sentences were cut and why (retake flags), to decide what to keep or cut in
   `edits.json`.

Exit codes: 0 written; 2 (`usage`) when the run folder has no `out/master.mp4` or `work/edl.json`.
