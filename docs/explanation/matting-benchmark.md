# Matting benchmark

`rushes bench matte` runs every matte engine and backend on the same stretch of one public-domain clip and reports
speed, peak memory, stability and halo per row. This page shows one real run. Re-run it on your own machine:

```
rushes bench matte --clip nasa-giss-interview_raw_1080p.mp4 --start 8 --seconds 10 --out bench-out \
  --engines matte/mediapipe matte/birefnet matte/birefnet:model=portrait --frame 330 --sheet sheet.jpg
```

The clip, its licence and its sha256 are in `examples/bench/MANIFEST.md` (it ships as a release asset, not in git).
Each engine runs in its own forked process, so its peak memory is its own and an out-of-memory kill is a row, not a
crash. A backend an engine lists but that cannot run on the machine is reported as "not run", never dropped.

## Result

Clip: 1920x1080, 29.97 fps, seconds 8 to 18 of the clip (300 frames, 10.01 s). Machine: 24 logical CPUs, 60 GB RAM,
no GPU execution provider. CPU rows ran under an 8 GB memory cap.

| engine | backend | frames | fps | RTF (budget) | peak RSS | stability | halo | note |
|---|---|---|---|---|---|---|---|---|
| matte/mediapipe | cpu | 300 | 5.07 | 5.92 (0.8, **not met**) | 0.5 GB | 0.054 % | 0.288 | |
| matte/birefnet (general-lite, the CPU choice) | cpu | 300 | 0.135 | 222 (15, **not met**) | 6.5 GB | 0.039 % | 0.278 | 37 min for 10 s of video |
| matte/birefnet (portrait) | cpu | - | - | not met | - | - | - | not run on CPU: exceeds the 8 GB cap (about 17 s per frame) |
| matte/birefnet (portrait) | cuda, RTX 5080 | - | 1.81 (551 ms/frame, warm) | 16.6 (1.5, **not met**) | - | - | - | measured by the remote-worker integration test, not by `rushes bench`; re-measured after that backend is merged. IoU 0.99999 against the CPU alpha |
| matte/birefnet | gpu | - | - | not met | - | - | - | this machine: not run, no GPU execution provider |

The RTF budgets are the DESIGN 13 figures for 1080p30 (mediapipe 0.8 on CPU, BiRefNet 15 on CPU, 1.5 on a discrete
GPU; the nightly check allows 30 % either way). **Neither CPU engine meets its budget on this machine**: the budget
rows stay in the table as "not met" rather than being dropped. In practice mediapipe is the only engine that is usable
on CPU for a full take (a 10-minute take takes about an hour), and BiRefNet on CPU is for a few frames or a short
clip; full-length BiRefNet belongs on a GPU.

## Definitions

- **fps** = frames / wall time of the engine run (decode, model load, inference, filters, encode). **RTF** = wall
  time / clip seconds.
- **peak RSS** = the engine process's peak resident memory (ffmpeg children not included).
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

What to see: both engines keep the hand and the shirt cleanly. Both leave a soft pale glow around the head against the
bright window; mediapipe's is wider (halo 0.288 against 0.278). Both drop the chair arm as background; mediapipe leaves
a ragged fringe near the lap. BiRefNet's edge is tighter and steadier, at about 40 times mediapipe's cost on CPU.

Footage: NASA Goddard Space Flight Center / Scientific Visualization Studio (public domain). NASA does not endorse
Rushes.
