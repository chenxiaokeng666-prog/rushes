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

Footage: NASA Goddard Space Flight Center / Scientific Visualization Studio (public domain). NASA does not endorse
Rushes.
