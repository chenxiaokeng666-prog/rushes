# Matting benchmark

`rushes bench matte` runs every matte engine and backend on the same stretch of one public-domain clip and reports
speed, peak memory, stability and halo per row. This page shows one real run. Re-run it on your own machine:

```
rushes bench matte --clip nasa-giss-interview_raw_1080p.mp4 --start 8 --seconds 10 --out bench-out \
  --engines matte/mediapipe matte/birefnet matte/birefnet:model=portrait --frame 330 --sheet sheet.jpg
```

The clip, its licence and its sha256 are in `examples/bench/MANIFEST.md` (it ships as a release asset, not in git).
Each engine runs in its own spawned process, so its peak memory is its own and an out-of-memory kill is a row, not a
crash. A backend an engine lists but that cannot run on the machine is reported as "not run", never dropped. When a
remote worker is configured (`RUSHES_REMOTE_URL`, see [remote workers](../remote-workers.md); `--no-remote` or
`hardware.remote = "off"` ignores it), the bench adds one `remote:<backend>` row per backend the worker offers for the
engine, run through the same path as `rushes run`, so the figures are end to end: upload, inference and download.
The row is labelled with the machine the worker reports (never a host name or address), and `--backend remote:cuda`
selects only it. Its peak RSS is the Rushes client's, not the worker's.

## Result

Clip: 1920x1080, 29.97 fps, seconds 8 to 18 of the clip (300 frames, 10.01 s; sha256 `d5abc6f9...913f`). Machine: 24 logical CPUs, 60 GB RAM,
no local GPU execution provider. CPU rows ran under an 8 GB memory cap. The remote row ran on a desktop RTX 5080
reached over the local network (`RUSHES_REMOTE_URL`). That worker was an older build whose health did not yet name its
machine (the bench printed "remote worker"); the GPU name in the table was entered by hand from the worker machine's hardware, and newer workers report it.

| engine | backend | frames | fps | RTF (budget) | peak RSS | stability | halo (lower is better) | note |
|---|---|---|---|---|---|---|---|---|
| matte/mediapipe | cpu | 300 | 5.07 | 5.92 (0.8, **not met**) | 0.5 GB | 0.054 % | 0.288 | |
| matte/birefnet (general-lite, the CPU choice) | cpu | 300 | 0.135 | 222 (15, **not met**) | 6.5 GB | 0.039 % | 0.278 | 37 min for 10 s of video |
| matte/birefnet (portrait) | cpu | - | - | not met | - | - | - | not run on CPU: exceeds the 8 GB cap (about 17 s per frame) |
| matte/birefnet (portrait) | remote:cuda, RTX 5080 | 300 | 2.09 | 14.4 (1.5, **not met**) | 0.06 GB (client) | 0.042 % | 0.270 | remote worker over the LAN, includes upload/download |
| matte/birefnet | gpu | - | - | not met (no class) | - | - | - | this machine: not run, no GPU execution provider; the placeholder stands for no GPU class, so no budget figure |
| matte/birefnet (portrait) | cuda on the RTX 5080 machine itself | 300 | 2.16 | 13.9 (1.5, **not met**) | - (Windows) | 0.042 % | 0.270 | same-machine reference for the next row, run on the GPU machine without the LAN |
| matte/matanyone2 (plugin, max_size 1080) | cuda on the RTX 5080 machine itself | 300 | 1.12 | 26.8 (no budget) | - (Windows) | 0.037 % | 0.283 | non-commercial model (S-Lab License 1.0), opted in; first frame from a user mask (the BiRefNet row's frame 240 at 0.5), not SAM 3 (gated weights); about 15.4 GB of the card's 16 GB in use |

The two "on the RTX 5080 machine itself" rows ran `rushes bench` on that Windows machine, not through the remote
worker: the worker serves only Rushes' own in-process engines, never plugins (DESIGN 8.7), so the plugin row was
measured where the plugin is installed, with a BiRefNet row from the same session beside it. Windows has no
`ru_maxrss`, so their peak RSS is not measured. The plugin row was made with:

```
rushes bench matte --clip nasa-giss-interview_raw_1080p.mp4 --start 8 --seconds 10 --engines matte/matanyone2 \
  --backend cuda --no-remote --seed-mask seed-f240.png
```

MatAnyone 2 has no DESIGN 13 budget: it is a plugin, not a default. It runs at about half BiRefNet portrait's speed
on the same card, with comparable stability (0.037 % against 0.042 % of pixels flipping on still frames; one clip, a
difference this small is within run-to-run noise). It was seeded with BiRefNet's own first-frame mask, so the two
start from the same subject outline. Its halo
score is slightly worse (0.283 against 0.270) while its edges look cleaner in the stills: BiRefNet leaves a soft
pale fringe of the bright window around the head and shoulders and MatAnyone 2 does not, but MatAnyone 2's edge is
harder than the (slightly defocused) source edge, and the halo score charges a hard edge on a soft step as blend
error. Compare them on your own footage before you choose; MatAnyone 2's licence decides first.

![MatAnyone 2 against BiRefNet portrait, frame 330](../assets/bench/matanyone2-vs-birefnet.jpg)

The RTF budgets are the DESIGN 13 figures for 1080p30 per hardware class (mediapipe 0.8 on CPU, 0.5 on an integrated
GPU, 0.3 on a discrete GPU; BiRefNet 15, 4 and 1.5; a `remote:cuda` row is held to the discrete-GPU figure; the
nightly check allows 30 % either way). **Neither CPU engine meets its budget on this machine**: the budget
rows stay in the table as "not met" rather than being dropped. In practice mediapipe is the only engine that is usable
on CPU for a full take (a 10-minute take takes about an hour), and BiRefNet on CPU is for a few frames or a short
clip; full-length BiRefNet belongs on a GPU.

## Definitions

- **fps** = frames / wall time of the engine run (decode, model load, inference, filters, encode). **RTF** = wall
  time / clip seconds.
- **peak RSS** = the engine process's peak resident memory (`ru_maxrss` of the spawned process, so it includes a fresh
  Python interpreter and its imports, about 0.05 GB, but nothing inherited from the parent; ffmpeg children not
  included). For a `remote:` row this
  is the client process, which only moves files and reads the alpha back; the worker's memory is not measured.
- **stability** = mean share of pixels that cross 0.5 between two consecutive frames, over frame pairs where the
  source barely changes. Lower is steadier; it is what the `matte_stability` gate reads.
- **halo** (`rushes.picture.halo.halo_score`) = how much of the source background the matte's edge band lets through.
  The band is the ring within 4 px (at 1920 wide) of the 0.5 contour. At each band pixel the local inside and
  outside luminance (measured beyond twice the band width, so a halo does not contaminate the references) give the
  source's luminance step `s`. A matte that follows the true edge reproduces the source there as
  `Y = a*Yi + (1-a)*Yo`; the score is the mean over band pixels with a visible step of
  `min(1, |Y - (a*Yi + (1-a)*Yo)| / s)`. 0 = the alpha blends the source exactly, 1 = as wrong as a step can be.
  It is measured on every third frame. It compares engines on one clip; it is not an absolute quality grade.

## Stills

Frame 330, subject over flat red so a halo or a hole shows. Rows: source, mediapipe (CPU), BiRefNet general-lite (CPU).

![hair and head edge](../assets/bench/matte-hair.jpg)
![hand](../assets/bench/matte-hand.jpg)
![chair edge](../assets/bench/matte-chair-edge.jpg)

What to see: both engines keep the hand and the shirt cleanly. Both leave a soft pale fringe around the head against
the bright window, and mediapipe's is visibly wider. The halo score agrees in direction but only by a little (0.288
against 0.278): it averages the blend error over the whole edge band, where most of the outline is clean on both, so a
wide fringe on one part of the outline moves it less than the stills suggest. Both drop the chair arm as background;
mediapipe leaves a ragged fringe near the lap. BiRefNet's edge is tighter and steadier, at about 40 times mediapipe's
cost on CPU.

## Blur over the coarse matte: `matte.refine`

Background blur over `matte/mediapipe` failed `bokeh_band_range` on the full 1568-frame clip in the v0.2 release run
(5.2e-3 of the soft band out of range against the 1e-4 limit; BiRefNet portrait passed at 9.1e-5). The gate is not
loosened for coarse mattes. This section records an attempt to refine a coarse engine's alpha before the blur
(`matte.refine`, [stages/matte.md](../stages/matte.md)) and why it ships **experimental and off by default**. The method was chosen by measurement: the real bokeh code
(`stages.bokeh._bokeh_piece`, flat depth, strength 0.8, plate from the window) on 30-frame CPU windows of the same
clip, over the v0.2 runs' own alphas (MediaPipe from the CPU run, BiRefNet portrait from the GPU run; no model re-run).

First round, three windows (frames 100, 760, 1450; 90 frames):

| candidate | band_range | refine time |
|---|---|---|
| MediaPipe raw | 8.8e-3 | - |
| colour guided filter on the full-resolution frame (radius 8, eps 1e-3) | 1.05e-2 (worse) | about 0.4 s a frame |
| local colour statistics, radius 8 px | 4.1e-3 | |
| local colour statistics, radius 16 px | 1.09e-3 | |
| local colour statistics, radius 16 px, stray blobs to background | **9.3e-5** | about 0.2 s a frame |
| the same, radius 24 px | 1.4e-4 | |
| closed-form matting (pymatting, MIT) on the band only | not run on windows | 1.3 s a frame warm (80k unknown pixels), over the budget |
| BiRefNet portrait | 1.65e-4 | - |

The guided filter keeps the coarse band's width (it smooths the alpha along the frame's edges but cannot tell a
background pixel from a subject one); the colour estimate can. What was left after it came from one segmentation
error the edge cannot explain: a soft blob over the globe beside the outstretched hand, far from any sure subject
pixel. Treating band pixels with no sure subject within the widest box as background removed it.

Check, eight windows (frames 100, 300, 520, 760, 1000, 1200, 1450, 1530; 240 frames, about 15 % of the clip):

| alpha | 100 | 300 | 520 | 760 | 1000 | 1200 | 1450 | 1530 | all 240 frames | band px |
|---|---|---|---|---|---|---|---|---|---|---|
| MediaPipe raw | 5.3e-03 | 5.3e-03 | 1.1e-02 | 1.3e-02 | 2.7e-03 | 3.4e-03 | 6.5e-03 | 1.8e-03 | **6.7e-03** | 23.2 M |
| first refinement (local statistics + stray blobs) | 0 | 1.4e-06 | 8.2e-05 | 1.2e-05 | 2.0e-05 | 1.8e-04 | 2.5e-04 | 0 | **7.5e-05** | 13.8 M |
| BiRefNet portrait (v0.2 GPU run alphas) | 6.0e-06 | 8.9e-05 | 9.1e-05 | 0 | 1.2e-04 | 3.1e-05 | 4.4e-04 | 7.9e-05 | **1.2e-04** | 14.0 M |

**The first refinement gamed the metric.** Its number beat BiRefNet's, but the picture got worse than the raw matte:
the crown of the head was cut off in blocky rectangles with a ghost patch above it, the hand and globe had hard
stair-stepped edges and a seam, and the shoulder had jagged notches. Hard per-tile colour estimates had pushed every
band pixel to 0 or 1, which empties the soft band the metric counts instead of placing the edge right.

The second version (`picture.refine`, `matte-refine/2`) removes the tiles (smooth two-scale normalised-convolution
colour models), never lowers alpha where the coarse matte is above 0.9, never moves a pixel across 0.5, and finishes
with an edge-aware guided filter on the change. Two harm checks compare it with the coarse matte on every refined
piece and gate in qa: `matte_refine_area` (subject lost inside the person box, limit 1 %) and `matte_refine_blocks`
(tile-border gradient energy against inside, limit 1.5 over the coarse matte's own); both fail on synthetic blocky and
cropped mattes in the tests, and both passed on the clip (area loss 0, blockiness 1.03 to 1.08). With the clamps in
place the metric gain is gone:

| alpha | 100 | 300 | 520 | 760 | these four windows |
|---|---|---|---|---|---|
| MediaPipe raw | 5.3e-03 | 5.3e-03 | 1.1e-02 | 1.3e-02 | 8.9e-03 |
| second refinement (clamped, guided finish) | 5.3e-03 | 2.8e-03 | 1.6e-02 | 1.5e-02 | **1.1e-02** |

(The other four windows were not finished; with the first four already worse than raw they would not change the
outcome.) Looking at the alpha and the blur at frame 760 (`previews/18-coarse-matte-refine.jpg`, MediaPipe raw,
refined, BiRefNet, with 4x crops of the head, shoulder and hand), the second version is still not better than the raw
matte: a vertical seam at the side of the crown, slivers along the shoulder, a hole carved into the globe beside the
hand and stair-stepped wrist edges. Where the subject's and the background's colours overlap, a colour model cannot
place the edge, and nothing in a single frame tells it which side is right.

Time on CPU (same process, 30-frame windows, box under load): MediaPipe matte 0.28 to 0.43 s a frame, the second
refinement 0.38 to 1.0 s a frame, 1.9 to 3.3 times the matte, over the 2x budget.

**Outcome.** `matte.refine` stays in the code as an experiment, off by default (`off`; `auto` and `colour` are opt-in),
with the harm checks gating whenever it runs. Blur over the MediaPipe matte is still not release quality on this clip,
and `rushes profile validate` / `rushes run` warn about it; for a blurred master that must pass qa, use BiRefNet on a
GPU or a remote worker. A fix that would work needs more than one frame's colours (a better coarse model, temporal
evidence or a trimap from a sharper detector), not a pixel rule tuned to the gate.
