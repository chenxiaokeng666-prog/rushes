# chapterstrip

**Layer:** picture, after graphics and before captions. Off by default (`[chapters] strip = false`).

## What it does

Shows the current output chapter as a small label in a selected corner. The label starts three seconds into the first
chapter so the opening hook stays clean, changes at the chapter times already written by `cut` in `work/edl.json`, and
uses a 0.2 s alpha fade on each side of a boundary. Later chapters run until the next chapter or the end of the edit.

The strip is rendered as a transparent still with the bundled font, then registered in
`work/overlays/chapterstrip.json` at z 25. The normal overlay compositor draws it, and caption placement avoids its
box. It needs no graphics engine and makes no network call.

The strip is temporarily absent while a base-layer B-roll insert, a designed card, or another full-frame overlay is
active. Profiles targeting Shorts do not create it, and the derived `shorts` stage does not carry a long-form strip
into a vertical clip.

## Profile keys

```toml
[chapters]
strip = true
strip_corner = "top-left"  # top-left, top-right, bottom-left, bottom-right
strip_style = "pill"       # pill, plain
```

`pill` uses a translucent dark surface. `plain` uses light text with a soft shadow. Both are deliberately small and
use title-safe margins.
