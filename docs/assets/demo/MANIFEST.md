# README demo: provenance and licence

| File | What | Licence |
|---|---|---|
| `before-after.webp` | 24 s silent loop as an animated WebP, 800x490, 12 fps (the README hero): a wipe between the raw take and the Rushes edit of the same moment, over a strip of the raw take's cuts | Public domain footage; the frame, labels and strip are Apache-2.0 like the repository |

The script also writes a 1280x784 H.264 MP4 of the same loop. It is not committed: large media stays out of git history
(see `docs/design/demo-plan.md`, section 4); rebuild it with the steps below.

Use: the README hero and the Example section, and the docs. Not the link-preview / social card or `og:image` (that
stays `docs/assets/brand/og-image-1200x630.png`).

## Decision (maintainer, 2026-12-10)

The README hero is this public-domain NASA example. NASA's media guidelines say current employees' likenesses should
not appear on promotional material; after weighing that, the maintainer decided on 2026-12-10 to keep the NASA
interview as the hero, with these mitigations:

- a visible credit line under the hero: "Footage: NASA / Goddard Scientific Visualization Studio (public domain). NASA
  does not endorse this project.";
- no NASA logo or insignia in any frame or caption (none is visible in the trim, and the profile adds no lower third
  or title card);
- neutral wording that shows what the tool did, never that NASA or the speaker uses or endorses it;
- not used as the social card or `og:image`.

The footage is a US government work in the public domain, so it meets the repository's media rule (AGENTS.md rule 7).
It is the one documented exception to the sample-take rule on identifiable people without a written release.

sha256:

```text
f46d68943d900b204a9cfe7960194965f7e5fc00688de84e8d888e5d4b6a172e  before-after.webp
```

## Source footage

| Role | Source | Used | Licence | Credit requested by the source |
|---|---|---|---|---|
| A-roll: interview | NASA SVS 14553, "NASA Earth Science Subject Matter Experts Interviews" (2024-03-25), https://svs.gsfc.nasa.gov/14553/, file `Gavin_SVS_Final_Questions_2.mp4` (3840x2160, 29.97 fps, 631.3 s, sha256 `035a49b9893665a3eb41139e03b67271a0afd2ae1c6116f67abb57d9d41d42db`) | 129.45-181.75 s, one complete answer between two question cards, scaled to 1920x1080 | Public domain (US government work) | NASA's Goddard Space Flight Center |
| B-roll: data map | NASA SVS 5207, "Global Temperature Anomalies from 1880 to 2023" (2024-01-12), https://svs.gsfc.nasa.gov/5207/, file `2023GISTEMP_Map_HD.mp4` (1920x1080, 30 fps, 30 s, no audio, sha256 `888c5d450880de8fd0831a5809ce1c693108347ea0d98a3dde240a7de922a42e`) | whole file, as a B-roll insert | Public domain (US government work) | NASA's Scientific Visualization Studio; data provided by Robert B. Schmunk (NASA/GSFC GISS) |

Licence evidence: the SVS states "All of our content is in the public domain (unless otherwise noted)"
(https://svs.gsfc.nasa.gov/help/); neither item page notes an exception, and neither file carries music. Accessed
2026-12-09.

Short credit line used in the README:

> Footage: NASA / Goddard Scientific Visualization Studio (public domain). NASA does not endorse this project.

The Example section's detailed credit names NASA Goddard Space Flight Center / Scientific Visualization Studio and the
GISTEMP data.

Conditions kept, from NASA's media guidelines (https://www.nasa.gov/nasa-brand-center/images-and-media/): no NASA logo
or insignia is shown or added; the speaker's name and title appear in no Rushes graphic or caption, and in no text
beyond NASA's own source file name (the profile's lower third is off); nothing says or implies that NASA or the
speaker uses or endorses Rushes.

## How the files were made

1. The take folder: the interview trim as `take/cam.mp4` and the map as `take/screen-gistemp.mp4`, with the commands
   in the README's Example section.
2. `rushes run ./take --profile nasa-interview --profile-path examples/profiles`.
3. `python scripts/make_readme_demo.py take/_rushes/nasa-interview take/cam.mp4 docs/assets/demo --font <Inter variable
   font>` (the poster it also writes is not committed). The script reads the run's `work/edl.json` and `out/master.json`, maps every output frame
   to its source frame, and draws the labels with Inter (OFL-1.1; rendered into the pixels, the font file is not
   included).

Numbers in the README come from that run: `work/edl.json` (52.3 s source, 46.1 s output, 11 pieces) and `out/qa.json`
(integrated loudness -14.0 LUFS, true peak -2.8 dBTP); the raw take's -27.6 LUFS is ffmpeg's `ebur128` on `take/cam.mp4`.
