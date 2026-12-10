# Reproduce and compare an example

Rushes keeps example media out of the repository. A checked-in `media.toml` pins every public source file by exact
byte count and SHA-256; `SOURCE.md` carries its licence and attribution.

List examples without using the network, then explicitly fetch one:

```bash
rushes examples list
rushes examples fetch <slug>
```

`fetch` is the only examples command that opens a network connection. It tries the official public HTTPS URL, then an
optional mirror, streams to `<name>.part`, verifies both pins, and atomically renames the file into the Rushes user
cache. It never writes media under the repository and never reads credentials. The command prints the cached path.

Run the example with its documented profile. Compare the resulting run folder with the small recorded artifacts:

```bash
rushes examples check <slug> <run>
rushes examples check <slug> <run> --json
```

The table reports `match`, `close`, or `differs`. Cut boundaries may move by two frames, kept-word overlap must be at
least 98%, every QA gate must pass, and integrated loudness may differ by 0.5 LU. Deterministic decision ids must be
equal. Titles and chapter names from an optional model tier are reported but never fail the comparison. When a run
belongs to a known example, `rushes doctor <run>` prints the check command as a hint.

## Build the layer reel

After QA passes, build the deterministic 60-90 second progression:

```bash
rushes showcase <run>
rushes showcase <run> --length 75 --layers raw,cuts,audio,captions,final --out reel.mp4
```

Rushes selects high-change 3-8 second windows from the EDL, captions, moves, overlays, B-roll and sound decisions. It
uses the canonical order—raw, cuts, mastered audio, captions, moves, the combined matte/bokeh/camera-overlay layer,
the combined graphics/B-roll layer, soundscape, final—and omits a layer that the run profile switched off. Combined
labels are intentional: those stages cannot always be demonstrated independently from their shared output.

Each clip is content-addressed in the same user range-cache area used by heavy stages. Repeating the command is a
cache hit. The reel gets small labels and short crossfades, and `showcase.json` beside it records every layer, label,
window and cache result. A missing or failed `out/qa.json` refuses the command before it writes output.

See [the source-record template](../templates/SOURCE.md) when registering another example.
