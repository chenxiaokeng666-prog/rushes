# Rushes documentation

The docs follow the [Diátaxis](https://diataxis.fr/) layout: a tutorial to learn, how-to guides for tasks, reference
to look things up, explanations for the reasons.

## Tutorial

| Page | What |
|---|---|
| [tutorials/first-video.md](tutorials/first-video.md) | The sample take from raw footage to a checked master, then one change and a re-run |

## How-to guides

| Page | What |
|---|---|
| [how-to/gui.md](how-to/gui.md) | Open the studio in your browser (`rushes serve`), also from another computer on your LAN |
| [how-to/first-run-profile.md](how-to/first-run-profile.md) | Build a first profile by answering questions or inspecting a local reference video |
| [how-to/background-blur.md](how-to/background-blur.md) | Blur the room behind a speaker and even out skin (matte, skin, bokeh) |
| [how-to/camera-overlay.md](how-to/camera-overlay.md) | Put your camera over a screen recording, clear of the action, captions and cards |
| [how-to/graphics.md](how-to/graphics.md) | Lower third, link cards, chapter and end cards, in your brand |
| [how-to/draft.md](how-to/draft.md) | Review a fast 480p/720p draft (placeholder graphics, final captions) before the full render |
| [how-to/write-an-engine.md](how-to/write-an-engine.md) | Add an engine: in process (permissive) or as an opt-in plugin executable |
| [remote-workers.md](remote-workers.md) | Run heavy engines on another machine's GPU over the LAN |
| [agents.md](agents.md) | Drive Rushes from an AI agent |
| [review.md](review.md) | Check an edit with `rushes review` (filmstrip + waveform at each cut, gate table) |
| [how-to/sign-off.md](how-to/sign-off.md) | Sign off cut, look and package before the final render (`rushes signoff`) |
| [how-to/feedback.md](how-to/feedback.md) | Give feedback on a draft by decision id (`feedback.json`, `rushes feedback apply`) |
| [how-to/reproduce-examples.md](how-to/reproduce-examples.md) | Fetch a public example by hash, compare a run by tolerance, and build its layer reel |

## Reference

| Page | What |
|---|---|
| [reference/](reference/README.md) | Index of the generated reference pages |
| [reference/cli.md](reference/cli.md) | Every command and flag, error kinds and exit codes (generated) |
| [reference/events.md](reference/events.md) | The progress event stream of `rushes run`: types, fields, framing |
| [profile-reference.md](profile-reference.md) | Every profile key (generated from the schema) |
| [stages/](stages/README.md) | One page per stage: why this tool, alternatives, keys, inputs/outputs, gates, GPU backends |
| [components/](components/README.md) | Every third-party component (generated from `components/registry.yaml`) |
| [hardware.md](hardware.md) | CPU baseline, GPU acceleration per stage, extras to install |
| [models.md](models.md) | Model weights: listing, fetching, hashes, licences |

## Explanation

| Page | What |
|---|---|
| [architecture.md](architecture.md) | Layers, the stage contract, the files every stage writes |
| [explanation/caching.md](explanation/caching.md) | How Rushes decides what to re-run: stage keys, the range cache, remote workers |
| [explanation/matting.md](explanation/matting.md) | Mattes on video: engines, temporal filtering, how stability and halo are judged |
| [explanation/matting-benchmark.md](explanation/matting-benchmark.md) | A real `rushes bench matte` run: speed, memory, stability and halo per engine |
| [explanation/agent-sessions.md](explanation/agent-sessions.md) | Spike: your own agent CLI driving Rushes through `rushes mcp` and the `agent` port |
| [explanation/comparison.md](explanation/comparison.md) | Rushes next to Descript, CapCut, OpusClip and auto-editor: what each does, and what each does better |
| [profiles.md](profiles.md) | The profile concept: one file per video type, `extends`, brand, platform and hardware layers |

## Project

| Page | What |
|---|---|
| [../ROADMAP.md](../ROADMAP.md) | What ships in each release and what comes next |
| [../CHANGELOG.md](../CHANGELOG.md) | Every change, per release |
| [design/DESIGN.md](design/DESIGN.md) | The design for v0.2 to v1.0: principles, architecture, every stage, budgets, risks |
| [design/PLAN.md](design/PLAN.md) | The phased implementation plan with tasks and acceptance tests |
| [design/GLOSSARY.md](design/GLOSSARY.md) | The project's vocabulary |
| [design/adr/](design/adr/README.md) | Architecture decision records |
