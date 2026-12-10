# Mock fixture: provenance and licence

`root/sample-take/` is built by `ui/mock/make-fixture.mjs` from a run of the CC0 sample take
(`examples/sample-take/`, see its MANIFEST.md) with the `talking-head` profile:

```sh
rushes run examples-copy/sample-take --json --events work/events.ndjson
rushes review-pack examples-copy/sample-take
node ui/mock/make-fixture.mjs examples-copy/sample-take talking-head ui/mock/fixtures/root --frames 4 \
  --media ref:examples/sample-take/take.mp4 --h 240
```

| Files | What | Licence |
|---|---|---|
| `state.json`, `work/*.json`, `work/draft/review.json`, `out/qa.json`, `work/events.ndjson` | the run's own files, absolute paths replaced by relative ones | CC0-1.0 (derived from the CC0 sample take) |
| `mock/sim-events.ndjson` | the recorded events plus device / progress / frame steps for the picture stages (the sample take has no face, so its picture stages skip) | CC0-1.0 |
| `mock/live/*/*.jpg`, `mock/beforeafter/*.png` | 240 px stills of the sample take's master | CC0-1.0 |
| `work/peaks.json` | audio peaks of the master | CC0-1.0 |

| `out/captions.*`, `out/description.txt`, `out/meta.json`, `out/timeline.edl`, `out/shorts.json`, `out/thumbnails.json` | outputs for the Outputs view, written from the run's own words and EDL (a finished run's package stage writes the same files) | CC0-1.0 |
| `_rushes/screen-tutorial/state.json` | an older run of a second profile that a server restart stopped at matte (stage marked `failed`, kind `interrupted`); it replays the talking-head events (`mock.json` `replay`) | CC0-1.0 |

The master video is not copied: `mock.json` points the mock at `examples/sample-take/take.mp4`. Its `outputs` map does the
same for the binary outputs (the Short, thumbnails, contact sheet), so no new media is committed.

`root/obs-take/` is a metadata-only stand-in for a multi-file OBS-style take (camera, screen and program
recordings): `mock.json` lists the sources with roles, sizes and durations; no media is committed. It exists so the
take list and the run view are tested on a take with more than one file.
