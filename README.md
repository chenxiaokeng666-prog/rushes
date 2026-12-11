<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/rushes-lockup-horizontal-white.svg">
    <img src="docs/assets/brand/rushes-lockup-horizontal.svg" alt="Rushes" width="300">
  </picture>
</h1>

<p align="center"><b>Raw footage in, finished video out.</b><br>
One profile file per video type. Driven from the command line or by your AI agent.<br>
You steer every decision alongside the agent, or hand it the whole run.</p>

<p align="center">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <img alt="Status: alpha" src="https://img.shields.io/badge/status-alpha-orange">
  <img alt="Runs on CPU, faster on any GPU" src="https://img.shields.io/badge/runs%20on-CPU%20%7C%20NVIDIA%20%7C%20AMD%20%7C%20Intel%20%7C%20Apple-555">
</p>

<p align="center">
  <a href="#example">Example</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#profiles">Profiles</a> ·
  <a href="#tools-per-stage">Tools</a> ·
  <a href="#for-ai-agents">Agents</a> ·
  <a href="docs/README.md">Docs</a>
</p>

> [!NOTE]
> **Example videos coming soon:** see [Example](#example). Until then, `examples/sample-take/`
> is a 51-second CC0 take with deliberate retakes, filler and long pauses; Rushes turns it into a 29-second captioned
> master, a vertical short and thumbnails in about a minute on a laptop CPU.

```bash
pip install rushes                                  # Python 3.11+, needs ffmpeg on PATH
rushes doctor                                       # what your machine can accelerate
rushes run examples/sample-take --profile talking-head
```

## Example

One full video edited by Rushes from a raw public-domain interview (about ten minutes of footage with a data-map
B-roll), linked to its unedited source and licence. Re-make it with the profile in `examples/profiles/`.

<!-- Placeholder: an embedded video (thumbnail linked to the video), its build-up reel, the profile used,
     raw minutes in vs. minutes out, and the attribution line copied from the footage's SOURCE.md. -->

| Format | Profile | Video | Build-up reel | Source footage and licence |
|---|---|---|---|---|
| interview with screen B-roll | _coming soon_ | | | _attribution goes here_ |

When the first example lands, reproduce it without putting footage in the checkout:

```bash
rushes examples fetch <slug>   # public source files -> verified user cache
rushes showcase <run>          # deterministic 60-90 s layer-by-layer reel
```

Then compare the run's decisions and QA measurements with the recorded result: `rushes examples check <slug> <run>`.
See the [example reproduction guide](docs/how-to/reproduce-examples.md).

## What it is

Making a video from raw takes means a dozen separate jobs: sync, transcribe, cut silences and retakes, fix the sound,
caption, grade, render, check, title, thumbnail, cut shorts, upload. Each kind of video wants different choices.
Rushes runs a mature open-source tool at every stage, in a fixed, cached order, and reads all the choices from one
**profile** file per video type. It is a Python CLI first and agent-drivable by design: every command is
non-interactive, every result is a file, and every model output is checked by code before it is used.

## Why Rushes

- **One profile per video type.** Talking head, screen tutorial, podcast, vlog, gameplay, vertical short: one TOML file
  holds the pacing, captions, sound, look and outputs. Polish that one file; re-run only what changed.
- **Deterministic first.** Cuts, retake detection, captions, loudness, QA gates and metadata rules are code. A local or
  hosted LLM is optional and only proposes; validators decide.
- **The best open-source tool per stage**, swappable, with an **update tracker** (`rushes deps check`) and a nightly job
  that bumps pins, re-runs the sample take through the QA gates and opens a PR.
- **Quality gates before anything ships.** Loudness, true peak, A/V sync, black frames, leftover pauses, caption reading
  speed, platform limits, secrets on screen. Nothing is derived from a master that fails.
- **Safe publishing.** Uploads are private by default, privacy is always sent explicitly and read back, and public needs
  an explicit flag.
- **Runs on CPU, faster on any GPU.** NVIDIA (CUDA, NVENC), AMD (ROCm, Vulkan, VAAPI, AMF), Intel (QSV, VAAPI, OpenVINO)
  and Apple (Metal, CoreML, VideoToolbox) are picked automatically per stage, with CPU fallback. See
  [docs/hardware.md](docs/hardware.md).
- **Inspectable.** Every stage writes its artifacts (transcript, flags, EDL, audio report, QA report) and an editable
  timeline (`.otio` or `.edl`) you can open in Resolve, Premiere or Kdenlive.

## Install

Rushes needs Python 3.11 or newer (Debian 12, Ubuntu 24.04 and later ship it) and FFmpeg on your `PATH`. Install
FFmpeg and pipx first, then open a new terminal:

```bash
sudo apt install ffmpeg pipx && pipx ensurepath   # Debian, Ubuntu
```

On macOS, Homebrew's plain `ffmpeg` has no subtitle renderer (libass) for burned-in captions; `ffmpeg-full` has it
but is not on your `PATH` by itself:

```bash
brew install ffmpeg-full pipx && pipx ensurepath
echo 'export PATH="$(brew --prefix ffmpeg-full)/bin:$PATH"' >> ~/.zprofile
```

```powershell
winget install Gyan.FFmpeg
winget install Python.Python.3.13
# open a new PowerShell, then:
py -m pip install --user pipx
py -m pipx ensurepath
```

Then any one of:

```bash
pipx install rushes                                     # its own environment, `rushes` on your PATH
uvx rushes --help                                       # run it without installing (needs uv)
docker run --rm ghcr.io/jordanallenlewis/rushes --help  # CPU image: FFmpeg and transcription included
```

> [!NOTE]
> PyPI (`pipx install rushes`, `uvx rushes`) and the container image are published from the first release on. Until
> then, install from a clone (needs git: `sudo apt install git` on Debian and Ubuntu):
>
> ```bash
> git clone https://github.com/jordanallenlewis/rushes && cd rushes
> pipx install --editable ".[asr,align]"
> ```

Optional engines are extras: `pipx install "rushes[asr,align]"` (the Quickstart's set), or `matte`, `face`, `graphics`,
`ocr`, `publish`, `serve`, `all` ([docs/hardware.md](docs/hardware.md)); with uv, `uvx --from "rushes[asr,align]" rushes`.
The container keeps your footage under `/work` and downloaded models in `/cache`:

```bash
docker run --rm -v "$PWD/my-take:/work/my-take" -v rushes-cache:/cache \
  ghcr.io/jordanallenlewis/rushes run my-take --profile talking-head
```

It runs as uid 1000; add `--user "$(id -u):$(id -g)"` if your files belong to another user.

## Quickstart

```bash
pipx install "rushes[asr,align]"   # faster-whisper (or whisper.cpp, docs/stages/transcribe.md) + the filler aligner
                                   # extras: matte, face, graphics, ocr, publish, or all (docs/hardware.md)
rushes models fetch --core         # the core models (about 400 MB): face finding, the filler-cut aligner
rushes doctor                      # ffmpeg, encoders that actually work, GPUs, optional tools
rushes run ./my-take --profile talking-head
```

Prefer a window? `pipx install "rushes[asr,align,serve]"`, then `rushes serve --open` opens the studio in your browser: follow the
run, steer every decision with the agent, and sign off ([docs/how-to/gui.md](docs/how-to/gui.md), including the
trusted-LAN option).

A take is a folder with your media (one video, optionally a camera file and a separate audio recorder). Output:

```text
my-take/_rushes/talking-head/
  out/master.mp4        the finished video (captions burned in)
  out/captions.srt|vtt  caption tracks for the platform
  out/meta.json         title, description with chapters, tags, privacy = private
  out/thumbnail_*.jpg   thumbnail candidates + thumbnails.json scorecard
  out/short_*.mp4       vertical clips
  out/qa.json           every gate, pass/fail, measured values
  work/                 transcript, flags, EDL, audio report (what each stage decided)
```

Change something and re-run: `rushes run ./my-take --set cut.max_pause=0.5` re-runs only the stages that read
`cut.max_pause` and the ones downstream of them. Override a single decision without touching the profile by dropping an
`edits.json` (`{"cut": [12], "keep": [7]}`, sentence ids from `work/transcript.txt`) into the take folder.

## How it works

```mermaid
flowchart LR
  P[[profile.toml]] -.-> W & S & PIC & Q & D
  subgraph W[words]
    T[transcribe] --> R[retakes] --> PL[plan] --> C[cut / EDL]
  end
  I[ingest] --> W --> S[safety scan] --> PIC
  subgraph PIC[picture]
    PX[picture] --> A[audio] --> CA[captions] --> RE[render]
  end
  PIC --> Q{QA gates} --> D
  subgraph D[derived]
    PK[package] --> TH[thumbnails] --> SH[shorts]
  end
  D -.-> PUB[publish: explicit, private by default]
```

Stages run in layers, most fundamental first. Each stage's cache key is its code, the files it reads and exactly the
profile keys it reads. Details: [docs/architecture.md](docs/architecture.md), one page per stage in
[docs/stages/](docs/stages/README.md).

## Profiles

```toml
# profiles/my-tutorials.toml
description = "My screen tutorials"
extends = "screen-tutorial"          # inherit everything, change only what differs
brand = "brand.toml"                 # fonts, colours, links shared by all my profiles

[cut]
max_pause = 0.8                      # viewers need a beat to read the screen

[captions]
max_chars = 28
position = 0.93

[audio]
target_lufs = -14.0
```

| Built-in profile | For |
|---|---|
| `talking-head` | one person talking to camera; removes fillers and false starts inside sentences |
| `screen-tutorial` | screen recording with voice-over, optional webcam picture-in-picture; removes fillers and false starts |
| `vlog` | handheld footage with speech, looser pacing |
| `short-vertical` | 9:16 short-form, punchy pacing, word-highlight captions; removes fillers and false starts |
| `podcast-2cam` | two-person podcast (v0.1: wide shot only, camera switching on the roadmap) |
| `gameplay` | commentary over game capture (v0.1: silence tightening and captions) |
| `news-explainer` | narrated news or analysis with designed visuals and periodic presenter beats |
| `voiceover-essay` | narration over illustrative footage with a chapter strip |

```bash
rushes profile new my-tutorials --extends screen-tutorial   # start your own
rushes profile explain my-tutorials --keys cut              # every effective value and the file it came from
rushes profile diff talking-head vlog                       # what differs
rushes profile validate my-tutorials                        # schema check with did-you-mean for typos
```

Platform profiles (`youtube`, `shorts`, `tiktok`, `reels`, `vimeo`) and hardware presets (`cpu`, `nvidia`, `amd`,
`intel`, `apple`) layer on top. Every key is documented in [docs/profile-reference.md](docs/profile-reference.md);
the concept is in [docs/profiles.md](docs/profiles.md).

## Tools per stage

| Stage | Default | Alternatives / plugins | v0.2 |
|---|---|---|---|
| Transcribe | whisper.cpp, faster-whisper (MIT) | sidecar transcript; WhisperX, Parakeet (roadmap); CrisperWhisper (plugin, non-commercial weights) | full |
| Retakes and filler | Rushes retake detector (deterministic) + optional LLM | | full |
| Cut | word-boundary EDL; ffmpeg silencedetect; auto-editor (Unlicense) | | full |
| Safety scan | built-in patterns, gitleaks (MIT), RapidOCR (Apache-2.0); on-screen secrets blurred | Presidio (roadmap) | full |
| Audio | ffmpeg voice chain (de-plosive, expander, de-esser, compression, loudness), DeepFilterNet (MIT/Apache), ffmpeg-normalize (MIT) | LSP plugins (plugin) | full |
| Matte | BiRefNet (MIT, ONNX Runtime; model picked for your hardware), MediaPipe selfie (Apache-2.0) | MatAnyone 2 (opt-in plugin in `plugins/rushes-matanyone2`, non-commercial) | full |
| Skin | Rushes frequency separation on a MediaPipe face mesh (no generative model) | | full |
| Background blur | Rushes bokeh: clean plate, disc blur in linear light, edge-aware composite; Video Depth Anything Small (Apache-2.0) for depth | | full |
| Camera overlay | Rushes corner scorer + ffmpeg composite (rounded, circle, cut-out) | | full |
| Motion graphics | HyperFrames (Apache-2.0, pinned): lower thirds, link, chapter and end cards | Remotion (plugin, source-available) | full |
| Captions | pysubs2 (MIT) + libass (ISC), placed clear of faces and overlays | HyperFrames caption blocks (roadmap) | full |
| Picture | ffmpeg (fit, denoise, LUT, grade) | auto-zoom (roadmap) | simple |
| Render | ffmpeg, GPU encoder auto-pick with CPU fallback, lossless mezzanine for pixel stages | | full |
| QA | ffmpeg ebur128 / blackdetect / freezedetect, Rushes gates (matte, skin, bokeh, overlays) | VMAF (informational), lip-sync check (roadmap) | full |
| Thumbnails | real frames, matte cut-out, HTML templates, 320 px scorecard with RapidOCR | | full |
| Package / shorts | Rushes packager, window finder | subject reframing with RF-DETR / MediaPipe (roadmap) | simple |
| Publish | google-api-python-client (Apache-2.0), private by default | other platforms via the Publisher interface (roadmap) | full (YouTube) |

Heavy engines can run on another machine's GPU over the LAN ([remote workers](docs/remote-workers.md)); `rushes bench
matte` measures speed, memory, stability and halo per engine and backend
([benchmark](docs/explanation/matting-benchmark.md)).

The full registry (88 components with licence tier, hardware backends and update source) is
[components/registry.yaml](components/registry.yaml), rendered as [docs/components/](docs/components/README.md).
`rushes deps check` reports pinned vs latest for every one of them.

## For AI agents

Agents drive Rushes the same way people do: run a command, read the JSON, edit a profile or `edits.json`, re-run.

- [`skills/rushes/SKILL.md`](skills/rushes/SKILL.md): how an agent drives Rushes end to end.
- Vendored skills with their licences and pins: [auto-editor](skills/auto-editor/), [HyperFrames](skills/hyperframes/),
  [video-use rules + cut-review filmstrip](skills/video-use/), [packaging doctrine](skills/packaging/).
- [`AGENTS.md`](AGENTS.md) for agents working on this repository; [docs/agents.md](docs/agents.md) for agents using it.

Setup prompt to paste into your agent:

```text
Install Rushes (pip install "rushes[asr]"), run `rushes doctor --json`, then read skills/rushes/SKILL.md from the
Rushes package or repository. Edit my take in ./footage with the talking-head profile. Change profiles or edits.json,
never code, and stop when out/qa.json passes. Do not publish.
```

## Status

Alpha, version 0.2. The CLI, the JSON contract (`rushes contract --json`), the profile format and the stage contract
are usable today. 0.2 adds the picture stages: subject matte, skin evening, background blur, camera overlay, motion
graphics, thumbnail cut-outs and on-screen redaction, each with its own qa gates. Some stages are still simple working
versions with the stronger tool on the roadmap (marked above and in each stage page). Next is 0.3: more formats
(podcast, gameplay, vertical-first, screen zoom) and a fast review loop. See [ROADMAP.md](ROADMAP.md) and
[CHANGELOG.md](CHANGELOG.md).

## Contributing

Good first contributions: a profile for a video type you make, a tool adapter behind an existing stage, a QA gate.
Read [CONTRIBUTING.md](CONTRIBUTING.md). Please report security issues privately, see [SECURITY.md](SECURITY.md).

## Acknowledgements

Rushes is glue and judgement on top of other people's excellent work: FFmpeg, whisper.cpp, faster-whisper,
auto-editor, pysubs2 and libass, DeepFilterNet, ffmpeg-normalize, gitleaks, RapidOCR, OpenTimelineIO, HyperFrames,
video-use and many more listed in the registry.

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Third-party tools keep their own licences; GPL, AGPL,
source-available and non-commercial components are only ever opt-in plugins, run as separate programs, and are
flagged in [components/registry.yaml](components/registry.yaml).
