# Make your first profile

A profile records the choices that should stay the same from video to video: font and accent colour, captions, camera
overlay, voice track, room ambience, pacing, and optional intro or outro clips. The guided builder writes only the
settings that differ from a built-in profile, so later Rushes defaults still flow through.

## Answer the questions

Run:

```bash
rushes profile new --ask
```

Each prompt shows its default. The finished profile is saved under `~/.config/rushes/profiles/` with mode `0644`, then
can be used by name:

```bash
rushes run ~/Videos/takes/my-take --profile my-channel
```

The camera corner can be `auto`, `left`, or `right`. `auto` is normally best for a screen tutorial: Rushes scores both
bottom corners between sentences and moves the camera only when the other corner is clearly calmer. A fixed side keeps
the chosen corner, while still hiding the camera when both corners are too busy.

For a repeatable or non-interactive setup, put the answers in a JSON object:

```json
{
  "name": "My Channel",
  "base_profile": "talking-head",
  "brand_font_family": "Inter",
  "brand_font_file": "",
  "accent_colour": "#ff8800",
  "caption_position": "bottom",
  "caption_style": "clean",
  "camoverlay_style": "rounded",
  "camoverlay_corner": "auto",
  "audio_track": "auto",
  "ambience": true,
  "pacing": "natural",
  "intro": "",
  "outro": ""
}
```

Then run:

```bash
rushes profile new --answers answers.json
```

Pass `--dir <folder>` to choose another destination. The original command remains available for a small profile you
want to edit by hand: `rushes profile new my-channel --extends talking-head`.

## Start from a reference video

Rushes can inspect a local video with ffprobe:

```bash
rushes profile suggest reference.mp4
```

The JSON proposes the titled voice track, output frame rate and resolution. If it finds an existing
`analysis.json` beside the video or under a sibling `_rushes/<profile>/work/` folder, it also proposes the camera side
from the median detected face position. Every proposal includes a confidence and a reason.

This command never creates or changes a profile. Copy the proposals you want into `answers.json`, review them, and run
`profile new --answers` to confirm them. It makes no network request and uses no new model.

## Browser API

The local `rushes serve` API exposes the same flow for the studio:

- `GET /api/profile/questions` returns the question schema.
- `POST /api/profile/draft` with `{"answers": {...}}` returns a TOML preview and validation errors without writing.
- `POST /api/profile/save` saves a valid draft. It refuses an existing name unless the body also has
  `"overwrite": true`.

These routes use the same session token, Host and Origin checks as every other serve route. Profile answers never hold
or read credentials.
