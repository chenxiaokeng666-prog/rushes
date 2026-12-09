# Review a fast draft before the full render

Goal: see the edit within minutes, before matting, bokeh, skin and the designed graphics run. A draft is a review
proxy: the cut, the captions and where every graphic will sit, at low resolution. It is never published.

## Make a draft

```bash
rushes draft my-take/ --profile my-show            # 480p
rushes draft my-take/ --profile my-show --height 720
rushes run my-take/ --profile my-show --tier draft # the same thing through `run`
```

With `--json` the envelope's `data.draft` is the path of the proxy. It is written to
`<run folder>/work/draft/draft.mp4`, with `draft.json` (what was turned off, the placeholders, timings) and the caption
tracks next to it. Nothing is written to `out/`.

## What the draft changes

| Part | Draft | Full render |
|---|---|---|
| Cut, chapters, audio mix | the same (shared, computed once) | the same |
| Size and encode | 480p or 720p (never larger than the full render), libx264 `veryfast` | the profile's size and encoder |
| Matte, skin, bokeh | off | as the profile says |
| Graphics | flat boxes with their text, at the final position | designed cards (HyperFrames) |
| Captions | burned in at their final positions | the same |
| Camera overlay | rendered at the draft size; the `cutout` style is drawn `rounded` (no matte in a draft) | as the profile says |
| Redaction, intro and outro | as the profile says | the same |

There are no draft settings in the profile (no profile keys): the draft is one tier for every profile.

Two places where a draft can differ a little from the final render:

- The camera overlay's box is computed at the draft size, so its edges can sit a pixel or so apart after scaling; a
  `cutout` camera is drawn `rounded`. Cards and captions that keep clear of it are placed against that box.
- The caption tracks (`captions.srt`, `captions.vtt`) in `work/draft/` are the draft's own copies; the full render
  writes its tracks to `out/`.

## Then render the real thing

```bash
rushes run my-take/ --profile my-show
```

The full run reuses what the draft already computed (ingest, analysis, transcript, cut, scan, audio): those stages
show `cached`. The draft keeps its own cache in `work/draft/`, so it never replaces a file the full render made, and a
second draft after an edit re-runs only what the edit touched. `rushes draft --force` ignores the cache everywhere: it
re-runs the shared stages in the run folder too (the full run then reuses those fresh results).
