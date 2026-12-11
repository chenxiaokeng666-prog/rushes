<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/rushes-lockup-horizontal-white.svg">
    <img src="docs/assets/brand/rushes-lockup-horizontal.svg" alt="Rushes" width="300">
  </picture>
</h1>

<p align="center"><b>Raw footage in, finished video out.</b><br>
One profile file per video type. Driven from the command line or by your AI agent.<br>
You steer every decision alongside the agent, or hand it the whole run.</p>

> [!WARNING]
> Rushes is in early development (v0.x, pre-alpha) and changes quickly. Expect rough edges and breaking changes between
> releases, including to the CLI, profiles and output layout; it is not yet ready for production work. Bug reports and
> feedback are very welcome in [Issues](https://github.com/jordanallenlewis/rushes/issues) and
> [Discussions](https://github.com/jordanallenlewis/rushes/discussions).

<p align="center">
  <a href="#example"><img src="docs/assets/demo/before-after.webp" width="800"
    alt="Before and after: a wipe moves between a raw interview take and the same moment edited by Rushes, with the pauses and fillers cut, captions, a blurred background and a temperature-map B-roll with the speaker in a corner card. A strip below marks the 10 cuts across the 52-second raw take."></a><br>
  <sub>Raw take on the left, the same moment after <code>rushes run</code> on the right: 52 s in, 46 s out, one profile.
  <a href="#example">How it was made</a><br>
  Footage: NASA / Goddard Scientific Visualization Studio (public domain). NASA does not endorse this project.</sub>
</p>

<p align="center">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <img alt="Status: pre-alpha" src="https://img.shields.io/badge/status-pre--alpha-orange">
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

```bash
pipx install rushes                  # or run it without installing: uvx rushes --help (see Install)
rushes doctor                        # ffmpeg, the encoders that work, GPUs
rushes run ./my-take --profile talking-head
```

> [!TIP]
> **Try it in a minute:** in a clone of this repository, `examples/sample-take/` is a 51-second CC0 take with
> deliberate retakes, filler and long pauses; `rushes run examples/sample-take --profile talking-head` turns it into a
> 29-second captioned master, a vertical short and thumbnails in about a minute on a laptop CPU.

## Example

The loop at the top is a reproducible example: one complete, unscripted answer from a public-domain NASA science
interview, 52 seconds with fillers, false starts, pauses and quiet audio, plus a 30-second temperature-map animation
as B-roll. Rushes edited it in one run with one profile,
[`examples/profiles/nasa-interview.toml`](examples/profiles/nasa-interview.toml). The loop wipes between the raw take
and the same moment of the edit, and its strip marks the cuts across the raw take.

| | Raw take | Rushes |
|---|---|---|
| Length | 52.3 s | 46.1 s (10 cuts: pauses, fillers and a false start) |
| Loudness | -27.6 LUFS integrated | -14.0 LUFS, true peak -2.8 dBTP |
| Picture | as shot | background blur from a subject matte, slow push-ins, burned-in captions |
| B-roll | separate file | the map cut in when the speaker says "temperature anomalies", speaker in a corner card, a link card for the data source |

Footage: [NASA SVS 14553](https://svs.gsfc.nasa.gov/14553/) (the interview, 129.45-181.75 s) and
[NASA SVS 5207](https://svs.gsfc.nasa.gov/5207/) (the map), NASA Goddard Space Flight Center / Scientific
Visualization Studio, public domain (US government work); map data: NASA GISS GISTEMP. No NASA logo is shown or
added, and NASA does not endorse Rushes. Full provenance, hashes and credits: [docs/assets/demo/MANIFEST.md](docs/assets/demo/MANIFEST.md).

Re-make it from a checkout of this repository. `ffmpeg` range-seeks into NASA's file, so you download about the 52
seconds you need rather than the whole 5.9 GB interview. The profile uses word-level cuts, the filler aligner, the subject
matte and a link card, so install those extras, their models and the card renderer (Node 22.19+) first:

```bash
pipx install "rushes[asr,align,matte,face,graphics]"
rushes models fetch --core
rushes tools install hyperframes
SVS=https://svs.gsfc.nasa.gov/vis
mkdir -p take
ffmpeg -y -ss 129.45 -to 181.75 -i "$SVS/a010000/a014500/a014553/Gavin_SVS_Final_Questions_2.mp4" \
  -vf scale=1920:1080 -c:v libx264 -crf 16 -c:a aac -b:a 256k take/cam.mp4
curl --fail --location -o take/screen-gistemp.mp4 "$SVS/a000000/a005200/a005207/2023GISTEMP_Map_HD.mp4"
rushes run ./take --profile nasa-interview --profile-path examples/profiles
rushes showcase ./take/_rushes/nasa-interview      # 60-90 s layer-by-layer reel of what each stage did
```

The before/after clip is built from that run by [`scripts/make_readme_demo.py`](scripts/make_readme_demo.py). For
examples registered with pinned hashes, `rushes examples fetch <slug>` and `rushes examples check <slug> <run>` fetch
the footage into your user cache and compare your run with the recorded result; see the
[example reproduction guide](docs/how-to/reproduce-examples.md).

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

Platform profiles (`youtube`, `shorts`, `tiktok`, `reels`, `vimeo`, `linkedin`) and hardware presets (`cpu`, `nvidia`, `amd`,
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

Pre-alpha, under heavy development (v0.x). The CLI, the JSON contract (`rushes contract --json`), the profile format,
the stage contract and the output layout work today, and any 0.x minor release may change them in breaking ways; the
changelog says what changed and how to migrate. 1.0 comes only once the pipeline is stable and proven on real videos,
not on a date. The picture stages (subject matte, skin evening, background blur, camera overlay, motion graphics,
thumbnail cut-outs, on-screen redaction) each have their own QA gates. Some stages are still simple working versions
with the stronger tool on the roadmap (marked above and in each stage page). What each release added is in
[CHANGELOG.md](CHANGELOG.md); what comes next is in [ROADMAP.md](ROADMAP.md).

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
