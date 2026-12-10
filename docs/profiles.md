# Profiles

A profile is one human-editable TOML file per video type. It holds everything that makes that kind of video look and
feel right: which stages run, how aggressive the cut is, caption style, sound targets, the look, thumbnails, shorts,
packaging and publishing defaults. Creators iterate on one file per format; agents tune a format by editing that file,
never code.

## Layering

```text
built-in base.toml
  <- extends chain (e.g. vlog extends talking-head)
    <- your profile
      <- --hardware preset (cpu, nvidia, amd, intel, apple)
        <- --set key=value overrides (one run only)
brand.toml fills [brand_values]: fonts, colours, logo, links, credits (shared by all of a creator's profiles)
platforms = ["youtube", "shorts"] loads platform specs used by QA, captions safe zones and packaging
```

Only write what differs. `rushes profile explain <name>` prints every effective value and the file it came from.

Prefix an inheritance target with `builtin:` when it must resolve to the profile shipped with Rushes, regardless of
same-named files earlier on the search path. For example, `extends = "builtin:talking-head"` always inherits the
built-in talking-head profile. First-run profile drafts use this qualified form so their minimized settings remain
stable when a project has its own `profiles/talking-head.toml`.

## Built-in profiles

| Profile | Best starting point for |
|---|---|
| `talking-head` | one speaker on camera with tight pacing |
| `screen-tutorial` | a screen recording with narration and an optional camera overlay |
| `vlog` | handheld footage with looser pacing |
| `short-vertical` | vertical short-form video with highlighted captions |
| `podcast-2cam` | a two-camera conversation |
| `gameplay` | commentary over game capture |
| `news-explainer` | a narrated news or analysis explainer led by designed visuals |
| `voiceover-essay` | a narrated essay led by illustrative footage and chapters |

## Where profiles live

First match wins: `--profile-path DIR`, `$RUSHES_PROFILE_PATH` (path-separated list), `./profiles`,
`~/.config/rushes/profiles`, then the built-ins. A private profile may extend a built-in of the same name
(`talking-head.toml` with `extends = "talking-head"`): Rushes skips the file's own folder when resolving it.

## The iteration loop

```bash
rushes run ./take --profile my-show            # first run
# review out/master.mp4, out/qa.json, work/transcript.txt
$EDITOR profiles/my-show.toml                  # e.g. [cut] max_pause = 0.6
rushes run ./take --profile my-show            # only affected stages re-run
```

Add a line to `changelog = [...]` in the profile for each change so the format's evolution stays readable.

## Validation

`rushes profile validate <name>` checks types, ranges, enums and unknown keys against the schema
(`src/rushes/data/schema/profile.schema.json`) and suggests the closest key for typos:

```text
cut.max_paus: unknown key (in profiles/my-show.toml); did you mean 'max_pause'?
```

## A brand file

```toml
# brand.toml
[brand]
name = "Example Show"
font = "Inter"
font_dir = "fonts"            # relative to this file; fonts must allow redistribution if you commit them
text_color = "#FFFFFF"
outline_color = "#101010"
accent_color = "#F2C14E"
credits = "Music: <track> by <artist> (CC BY 4.0)"

[brand.links]
Website = "https://example.org"
```

See [examples/profiles/](../examples/profiles/) for a complete example and [profile-reference.md](profile-reference.md)
for every key.
