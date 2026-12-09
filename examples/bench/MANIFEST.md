# Benchmark clip

The picture engines (matte now, bokeh and skin later) are compared on one public-domain clip: a single person talking
to camera at a desk, bright windows behind, hands moving. The clip is **not in git**; it ships as a release asset
(`rushes-bench-nasa-giss-interview_raw_1080p.mp4`) next to the release notes. Download it, check the hash below and
pass it with `--clip`.

| | |
|---|---|
| File | `nasa-giss-interview_raw_1080p.mp4` |
| sha256 | `d5abc6f92dfb4b491a892dbbcc16ebe5ad2150736c6425c434cec79d7c20913f` |
| Format | 1920x1080, H.264, 29.97 fps, AAC, 52.32 s, 36.9 MB |
| Source | NASA Earth Science Subject Matter Experts Interviews, NASA Scientific Visualization Studio item 14553, https://svs.gsfc.nasa.gov/14553/ (file `Gavin_SVS_Final_Questions_2.mp4`, 3840x2160, released 2024-03-25) |
| Trim | 129.45 s to 181.75 s of the source (one complete, uncut answer between two black question cards), scaled to 1080p; no other edit |
| Licence | Public domain (US federal government work). The SVS states "All of our content is in the public domain (unless otherwise noted)" (https://svs.gsfc.nasa.gov/help/); no exception is noted on the item page |

Credit line (use it wherever the clip or a still from it appears):

> Footage: NASA Goddard Space Flight Center / Scientific Visualization Studio (public domain). NASA does not endorse Rushes.

Conditions kept, from NASA's media guidelines (https://www.nasa.gov/nasa-brand-center/images-and-media/):

- no name or title of the speaker in any Rushes graphic, page or post;
- no NASA logo or insignia (none is visible in the clip; nothing is added);
- no claim or implication that NASA or the speaker uses or endorses Rushes.

Stills in `docs/assets/bench/` are small JPEG crops derived from this clip and carry the same credit line.

Run: `rushes bench matte --clip nasa-giss-interview_raw_1080p.mp4 --start 8 --seconds 10 --out bench-out`
(see `docs/explanation/matting-benchmark.md`).
