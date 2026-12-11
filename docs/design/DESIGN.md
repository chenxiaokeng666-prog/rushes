# Rushes design

## North Star

> Putting the user in the driver seat of this agentic automated AI video production studio tool and let them fully interact and shape and mold the video alongside the agent to produce exactly what they want; if they want to be totally hands off that should also be supported.

Every feature is checked against this: the creator can steer any decision the agent makes, and can also hand the
whole run to the agent with the same quality gates.

> It should also display what it's working on but also working on next, preparing, thinking about, deciding between,
> etc. It needs to give full transparent visibility into the AI agent.

**Agent mind.** Transparency comes from structured events, never scraped logs. D1 events gain these types:

- `now`: the current action.
- `next`: queued actions, each with a reason.
- `preparing`: prefetch, model loading, proxies.
- `considering`: options under evaluation, with the candidates, the criteria, and scores or evidence.
- `decided`: the chosen option, why, the rejected alternatives, confidence, and its R2 decision id (reversible).
- `waiting`: on the user, the GPU or a gate.
- `assumption` / `uncertain`: things it is unsure about, flagged for the user.

Deterministic stages emit them too. For example, cut: "considering 3 cut points around 0:05: filler 'um' / breath /
sentence end; chose the filler cut, 0.92".

The agent adapter (D1b) translates the agent CLI's structured stream (tool calls, text) into these events. It shows the
agent's stated plans and reasoning summaries, never hidden chain-of-thought or raw model internals, and never secrets.
The credential and allowlist rules apply unchanged.

Hands-off runs keep the same record (`events.ndjson` plus the decision log), so a run can be audited afterwards, and
`rushes explain <decision-id>` prints a decision's options, evidence and reason.

Status: proposed for review, 2026-12-09. Covers v0.2 to v1.0. Implementation plan: [PLAN.md](PLAN.md). Vocabulary:
[GLOSSARY.md](GLOSSARY.md). Decisions and their reasons: [adr/](adr/README.md).

This document is written for a capable engineer who has not seen the project. It says what Rushes is for, what it will
and will not do, how it is built, and which choices are still open. Where a section applies a method from an installed
agent skill, the skill is named in brackets, for example *(codebase-design)*, so a reader can look up the method.

## Contents

1. [Vision](#1-vision)
2. [Goals, non-goals, anti-goals](#2-goals-non-goals-anti-goals)
3. [Users and formats](#3-users-and-formats)
4. [Principles](#4-principles)
5. [Approaches considered](#5-approaches-considered)
6. [Stress test: the design tree](#6-stress-test-the-design-tree)
7. [Glossary](#7-glossary)
8. [Architecture](#8-architecture)
9. [Profile system](#9-profile-system)
10. [Stages](#10-stages)
11. [Licence tiers](#11-licence-tiers)
12. [Security and privacy](#12-security-and-privacy)
13. [Performance budgets](#13-performance-budgets)
14. [Testing and QA strategy](#14-testing-and-qa-strategy)
15. [Documentation strategy](#15-documentation-strategy)
16. [Release and update process](#16-release-and-update-process)
17. [Risks](#17-risks)
18. [Open decisions for the maintainer](#18-open-decisions-for-the-maintainer)
19. [What is left to the builder](#19-what-is-left-to-the-builder)

---

## 1. Vision

**Raw footage in, finished video out.** A creator (or their agent) drops the recordings of one video into a folder,
names the kind of video it is, and gets a gated, captioned master with sound finished to broadcast norms, a cleaner
picture, branded graphics, thumbnails that read at feed size, vertical shorts and upload metadata. Each kind of video a
creator makes is one **Profile** file they polish over time. Every stage uses the best mature open-source tool for the
job, swapped and updated without touching the rest. Every decision is a file a person or agent can read and override.

The bet: the agent editors of 2026 (video-use, OpenMontage, HyperFrames, Scarlet) all converge on transcript -> cut list
-> ffmpeg render -> browser-rendered overlays, but leave the editing judgement to a large model at run time, ship
unpinned dependencies, and none is both full and mature. Rushes keeps the converged architecture, moves judgement into
tested rules and **Gates**, and treats models as replaceable proposers. The result should be reproducible, cheap to
run on a laptop, safe to publish from, and good enough to replace manual editing for repeatable formats.

## 2. Goals, non-goals, anti-goals

*(brainstorming: goals, non-goals and anti-goals are part of every written design.)*

**Goals**

| # | Goal | Measured by |
|---|---|---|
| G1 | Any repeatable format, not one channel's style | 8 built-in profiles; podcast multicam, gameplay, vertical-first and screen tutorials with zoom by v0.3 |
| G2 | One file per format, layered | `profile explain` shows the source of every value; agents change formats by editing profiles only |
| G3 | Best mature tool per stage, build only true gaps | every stage has a registry entry with a licence tier; home-built components are listed as gaps with a reason |
| G4 | Visibly professional picture | matte stability and halo gates; a published benchmark clip comparing engines; skin pass never generative |
| G5 | Quality gated | nothing derived from a failed **Master**; every gate measured, with thresholds in profiles |
| G6 | Agent-drivable | non-interactive, versioned JSON contract, validated model output, local model first, an agent skill |
| G7 | Runs anywhere, faster on any GPU | CPU baseline in CI; CUDA, ROCm, Vulkan, Metal, VAAPI, NVENC, QSV, VideoToolbox picked per stage with fallback |
| G8 | Safe publishing | private by default, explicit privacy, read-back, idempotent uploads |
| G9 | Stays current | nightly bump PRs gated on golden takes, licence re-check, cooldown |
| G10 | Open source with traction | Apache-2.0, PyPI package, docs site, demo clip, Show HN launch at v1.0 |

**Non-goals**

- An interactive editor or timeline UI. Rushes exports an editable **Timeline** (OTIO, CMX EDL, FCPXML via
  auto-editor) for finishing by hand.
- Generating footage, voices, faces or music. Rushes edits what was recorded.
- Hosting or a cloud service. Rushes is a local tool; nothing runs on a server Rushes operates.
- Recording. Rushes reads what any recorder produced; an optional cursor logger is the only capture helper (v0.3).
- Beating Resolve or Premiere at manual colour, VFX or multitrack music editing.

**Anti-goals** (would make it a failure even if it technically works)

- A run that depends on a hosted model, an account or a network to produce a **Master**.
- A default that puts a non-commercial model or a copyleft library inside a commercial creator's output without their
  explicit opt-in.
- An upload that ends up public without the creator saying so on the command line.
- A face changed by a generative model, anywhere, ever.
- Telemetry of any kind.
- Anything in the repository that identifies an individual creator.

## 3. Users and formats

**Users**

| User | Wants | Drives Rushes through |
|---|---|---|
| Solo creator, technical | Repeatable formats without manual editing, local, free | CLI, profile files |
| AI coding agent working for a creator | Edit footage end to end, then stop for human approval to publish | `--json` CLI, `skills/rushes/SKILL.md`, profiles, edits file |
| Small team / agency | Consistent output across editors and machines | shared profile packs and brand files in git |
| Contributor | Add a tool, a profile or a gate | engine ports, registry, profile schema |

**Formats** (built-in profiles; each is one file)

| Profile | Primary rush | Distinctive stages | Milestone |
|---|---|---|---|
| `talking-head` | camera | retakes, bokeh, skin, graphics | v0.1 basic, v0.2 visual quality |
| `screen-tutorial` | screen recording | cam overlay, zoom to cursor/OCR target, secrets redaction | v0.2 cam overlay, v0.3 zoom |
| `vlog` | handheld camera | looser pacing, stabilisation plugin, b-roll | v0.1 basic, v0.3 stabilise |
| `short-vertical` | any, 9:16 | word-highlight captions, subject reframe | v0.1 basic, v0.3 vertical-first |
| `podcast-2cam` | 2+ cameras + recorders | diarisation, speaker-driven switching | v0.3 |
| `gameplay` | game capture + facecam | game/voice separation, highlight scorer, facecam cut-out | v0.3 |
| `news-explainer` | narration + designed visuals | B-roll, graphics, presenter beats | v0.3 profile |
| `voiceover-essay` | narration + illustrative footage | B-roll, chapter strip, sparse emphasis | v0.3 profile |
| `interview`, `music-video` | community or later | | after v1.0 |

## 4. Principles

Each principle names the skill it comes from. Where two skills disagree, the resolution is stated.

1. **Deterministic first; models propose, code decides** (project rule; *verification-before-completion* applied to
   runtime: evidence before claims). Every stage works without a model. A model only picks among offered ids; code
   supplies times and numbers; a **Validator** decides. ADR 0002.
2. **Measure, don't judge** (*ffmpeg-skill*: "It executes an edit; it does not decide one... same input + same explicit
   parameters -> same verifiable output"). Stages report measured values; taste lives in profiles, not code paths.
3. **Probe first, verify last** (*ffmpeg-skill* workflow). Every stage probes its inputs and checks what it wrote
   (frame counts, durations, loudness) before marking itself done.
4. **Production-correctness rules are non-negotiable** (*video-use-rules*): captions last; per-segment extract then
   lossless concat; 30 ms fades at every cut; PTS-shifted overlays; caption times on the output timeline; never cut inside
   a word; pad cut edges; word-level ASR; transcripts cached per source. ADR 0006 encodes each.
5. **Prefer lossless; one delivery encode** (*ffmpeg-skill*, *video-use-rules*). Mezzanine lossless, one encode per
   delivery.
6. **Deep modules at real seams** (*codebase-design*: depth as leverage, "one adapter means a hypothetical seam, two
   adapters means a real one", the deletion test). Seams exist only where two adapters exist today: engine ports (in
   process, subprocess, fake), publishers (YouTube, dry run), LLM providers (none, local, hosted). Stages without
   variation stay plain functions.
7. **Design it twice** (*codebase-design*). The engine interface was designed three ways in parallel (minimal,
   flexible, ports-and-adapters) and a hybrid chosen (ADR 0004, section 8.6).
8. **Contract first, additive change, Hyrum's law** (*api-and-interface-design*). The CLI JSON envelope, profile
   schema and engine protocol are versioned contracts; keys are added, never repurposed; deprecations last one minor
   release. ADR 0012.
9. **Validate at boundaries; third-party output is untrusted** (*api-and-interface-design*). Profiles, edits files,
   sidecars, engine results, model replies and platform responses are validated on entry; internal code trusts types.
10. **Idempotency keys come from the intent** (*api-and-interface-design*). Publishing keys derive from the master hash
    and destination, recorded before the call. ADR 0013.
11. **A precise shared language** (*domain-modeling*). One glossary; overloaded words ("layer", "segment", "preset",
    "master audio") were resolved (GLOSSARY.md, flagged ambiguities).
12. **Record hard-to-reverse, surprising, real trade-offs as ADRs; append-only** (*domain-modeling* + *documentation-and-
    adrs*; the two disagreed on deleting superseded ADRs, resolved as append-only). Location `docs/design/adr/` because
    the maintainer asked for it, over both skills' default folders.
13. **Red, green, refactor** (*test-driven-development*). Every plan task starts with a failing test.
14. **Assert the strongest property the code supports** (*property-based-testing*). Timeline maths, caption offsets,
    profile merging, cache keys and the alpha filter get Hypothesis properties, not only examples (section 14).
15. **No completion claim without fresh evidence** (*verification-before-completion*). Every task's definition of done
    pastes the command and its output.
16. **Bite-sized tasks for an engineer with no context** (*writing-plans*). PLAN.md tasks carry files, interfaces,
    failing tests, commands and expected output.
17. **Modern Python, respecting working tooling** (*modern-python* vs *open-sourcing*: modern-python prefers `uv_build`,
    open-sourcing says not to replace a working backend; resolved: keep hatchling, add dependency groups, ty, prek).
    ADR 0014.
18. **Four kinds of documentation, never mixed** (*diataxis*). Section 15.
19. **Secrets audit first, outsider-readiness last** (*open-sourcing*). Section 16 and the v1.0 milestone.
20. **Cut at peak velocity, match direction, partial travel** (*cut-the-curve*): seams between graphics use mirrored
    power4 eases, about 12 % travel, 10 px blur on text and 18-20 px on full-frame surfaces; arrivals are staggered with
    binary opacity; group slides follow the 10/65/25 three-phase curve. Graphics templates follow these; a template lint
    checks durations and eases it can parse.
21. **Pace with margins, speed up instead of cutting when unsure** (*auto-editor*): asymmetric margins (more after
    speech than before), minimum clip and cut lengths, optional speed-up of inactive stretches. These are profile keys
    of the cut stage.
22. **Reuse mature, proven tools; build only the true gap** (project rule). Section 10 lists each stage's tool and the
    home-built gaps with the reason no mature tool fits.

## 5. Approaches considered

*(brainstorming: every design records the ways considered, what each trades off, and which was picked.)*

| | Approach | Trade-off | Verdict |
|---|---|---|---|
| A | **Port the private predecessor pipeline's modules nearly verbatim** as new stages | Fastest path to visible quality; but carries person-tuned constants, a GPL matte (RVM), hard-coded paths, and shallow stage modules with if/else engine choice | Rejected as a whole; its algorithms are ported, generalised |
| B | **Adopt an existing agent framework** (HyperFrames, OpenMontage, Scarlet, video-use) and contribute profiles to it | Less code; but none is both full and mature (adversarial review): OpenMontage is AGPL with typosquat malware and 150 advisories, video-use is a 23-commit skill tied to a paid ASR, HyperFrames is a renderer not an editor, Scarlet is weeks old | Rejected; HyperFrames adopted as a renderer only, video-use rules adopted |
| C | **Foundation first, then ports**: add engine ports, engine-aware cache keys, a mezzanine render path and a versioned JSON contract; then port the proven algorithms behind the ports, generalised and tested | Slower first week; afterwards every new engine, plugin and format is cheap and licence-safe | **Chosen** |

The v0.2 milestone therefore starts with four foundation tasks before any visual feature (PLAN.md, v0.2 track F).

## 6. Stress test: the design tree

*(grilling: map the design as a tree of decisions, ask the frontier in rounds, look up facts rather than ask, keep
decisions for the human.)* The maintainer asked for the questions to be answered from the evidence rather than put to
him. Each question below was answered from the code, the research notes or the predecessor pipeline; the ones only he
can answer are in section 18.

**Round 1: scope and shape**

1. *Is Rushes a library, a CLI or an agent?* A CLI first, a Python library second (stages are importable for tests),
   never an agent. Agents drive the CLI. Evidence: every surveyed agent framework that embedded the agent became
   unreproducible and token-heavy (video-use self-eval reads PNGs at every cut).
2. *Does the edit get decided before or after picture work?* Before (ADR 0006). Picture work on cut material is waste;
   the predecessor bgblur ran only on kept ranges and saved about two thirds of the compute.
3. *Can a model ever decide a cut time?* No. It picks sentence ids; code computes times from word timestamps. v0.1
   already does this; keep it.
4. *One profile file, or profile plus per-take overrides?* Both, with a strict split: the **Profile** is the format; the
   **Edits file** is one video. Anything an agent edits twice across takes belongs in the profile.

**Round 2: picture**

5. *Which matte is the default?* BiRefNet plus a Rushes temporal filter. No permissively licensed video matting model
   was found that beats it; MatAnyone 2 is better but non-commercial (ADR 0009).
6. *Does hardware pick the matte engine?* No; hardware picks the backend only, so output does not depend on the machine
   (ADR 0011). A CPU-only user who finds BiRefNet slow switches the profile to `mediapipe` or accepts an overnight run;
   `doctor` warns. One exception: the default `matte.params.model = "auto"` picks which BiRefNet model by GPU memory
   (ADR 0009 addendum 2026-12-09); naming a model makes the output machine-independent again.
7. *Where does skin retouching sit relative to the matte, and who writes the mezzanine?* The matte is computed on the
   original rush (stable input) and writes alpha only. Rule: if any pixel-changing stage (skin, bokeh) is enabled, the
   render takes the mezzanine path, and the **last** enabled pixel-changing stage in layer order writes the mezzanine
   per piece (skin alone -> skin writes it; skin + bokeh -> bokeh composites the retouched subject over the blurred
   plate and writes it). Camoverlay and graphics write alpha overlay clips, never the mezzanine.
8. *Do we render the camera picture through the browser?* No. Measured 4x slower than real time at 4K on CPU; ffmpeg
   composites; the browser renders alpha graphics only (ADR 0008).
9. *How do captions avoid the cam overlay and graphics?* Every overlay registers its box and time window in
   `work/overlays/<stage>.json`; the captions stage reads it plus the face track and picks the first clear baseline (ported
   placement). Lesson from OpenMontage: captions collided with picture-in-picture.

**Round 3: correctness edges found in the code**

10. *v0.1 drops caption words that straddle a piece edge* (`captions.output_words` keeps only words fully inside a
    piece, within 10 ms). With Whisper's back-to-back word times a kept word can straddle the edge and vanish from the
    captions while still audible. Decision: a word belongs to a piece if at least half of it lies inside (matches the
    fix proposed in the video-use review), and audio and captions use the same rule. Property-tested.
11. *v0.1 cache keys miss imported code and tool versions* (`pipeline._code_hash` hashes the stage module and
    `util.py` only). Decision: ADR 0005.
12. *v0.1 writes outputs in place* (a crash mid-write leaves a file that passes the "outputs exist" check). Decision:
    temp file then rename; run lock.
13. *The v0.1 nightly bump re-installs Python packages only*, so bumped binaries and npm pins are not exercised.
    Decision: ADR 0015 installs every bumped kind in the CI image.
14. *Frame drift when pieces render separately* (predecessor: up to 0.5 s). Decision: cumulative frame rounding and
    explicit concat durations (ADR 0006), property-tested.
15. *A profile list merge*: arrays replace, tables merge per key (v0.1 behaviour, now documented in ADR 0001).

**Round 4: operations**

16. *What if two runs start on one take?* The second exits with `kind: locked` (exit 5).
17. *What if the platform changes its upload default?* It did (YouTube, Nov 2026: omitted privacy now means public).
    Privacy is always sent and read back; tests assert the request body.
18. *What if a component's licence changes on update?* The nightly job re-reads the licence file and refuses the bump.
19. *How does a user get model weights?* `rushes models fetch <id>` downloads from the registry URL, verifies the
    sha256, stores under `~/.cache/rushes/models`; `run` never downloads. Plugins fetch their own weights after the user
    accepts their terms.
20. *How do we know a change made the picture better?* A benchmark clip and a comparison report per engine (matte
    stability, halo gate, SSIM against reference stills), plus a human look at the before/after contact sheet; the
    report is part of the definition of done for v0.2 picture work.

## 7. Glossary

The full glossary is [GLOSSARY.md](GLOSSARY.md) *(domain-modeling)*. The terms this document leans on most:

| Term | One line |
|---|---|
| **Take** | the folder of everything recorded for one video |
| **Rush** | one raw media file in a take |
| **Voice track** | the audio the edit is decided on; its clock is **Take time** |
| **Profile** | one file per **Format**; effective values come from the **Profile stack** |
| **Brand** | shared identity values (fonts, colours, logo, links) |
| **Preset** | a partial profile applied on top; hardware only |
| **Platform spec** | a destination's limits, read by gates |
| **Stage** / **Layer** | a cached step / an ordered group of steps |
| **Engine** / **Backend** | the tool behind a stage / the hardware it runs on |
| **Component** / **Plugin** | any third-party part / an engine installed separately, out of process |
| **Piece** / **Edit decision list** | a kept range / the ordered pieces plus decisions |
| **Matte**, **Clean plate**, **Bokeh** | soft subject alpha, background without subject, synthetic depth blur |
| **Mezzanine** | near-lossless processed picture for kept pieces |
| **Overlay**, **Graphic**, **Template** | anything composited, a designed animated element, its reusable design |
| **Master** / **Gate** / **Derivative** | the gated finished video / one measured check / anything made from a passed master |
| **Decision** / **Deliverable** | an artifact explaining a choice / an artifact meant to leave Rushes |
| **Proposal** / **Validator** | a model suggestion / the code that accepts or rejects it |

## 8. Architecture

### 8.1 Context

```text
              +--------------------------- one machine ----------------------------+
 person or -> | rushes CLI  --reads-->  Take folder (rushes, sidecars, edits.json)   |
 agent        |    |                     Profile stack (profiles, brand, presets)   |
              |    v                                                                |
              | stage runner --calls--> engines (in process | subprocess plugins)   |
              |    |                         |-> ffmpeg, whisper.cpp, HyperFrames,   |
              |    v                         |   ONNX Runtime, optional local LLM    |
              | Run folder (work/ decisions, out/ deliverables, state, locks)       |
              +---------------------------------------------------------------------+
                   | explicit `rushes publish` only
                   v
              platform API (private by default, read back)
```

No network is used by `rushes run` except an LLM endpoint the profile names (usually `127.0.0.1`) and, when the user
configures one, a **remote worker** (8.7). Model downloads, update checks and publishing are separate commands.

The remote worker is the second, opt-in exception: with `RUSHES_REMOTE_URL` set in the environment (never in a
profile; `hardware.remote = "off"` overrides it), engines with a GPU backend send their inputs (whole rush files,
except matting, which sends a lossless proxy of each range at the model's input size: protocol 3), to `python -m rushes.worker serve` on another machine and fetch the results. The token travels in an
`Authorization` header over plain HTTP unless a TLS proxy sits in front of the worker, so the worker belongs on a
trusted local network (ADR 0011 addendum, docs/remote-workers.md).

### 8.2 Layers and stages

The runner executes **Stages** in **Layers**; within a layer, stages run in the listed order (a DAG is not needed yet:
dependencies are linear within the layer and the order is fixed). A failed stage stops the run. New stages in bold.

| Layer | Stages | Why here |
|---|---|---|
| source | ingest, **analyze** | everything else runs in **Take time**; the face track and screen activity are cheap low-resolution passes that later stages share |
| words | transcribe, retakes, plan, cut | the edit is decided on words before any pixel work |
| safety | scan (+ **redact** boxes) | secrets and personal data on what is kept are caught or blurred before render |
| picture | audio, **matte**, **skin**, **bokeh**, **camoverlay**, **zoom** (v0.3), **multicam** (v0.3), picture, **graphics**, **chapterstrip**, captions, render | expensive work runs on kept pieces only; captions after every other overlay is placed; one render |
| gate | qa | nothing derives from a failing master |
| derived | package, thumbnails, shorts | only from a passed master |

`publish` and `learn` (v0.4 analytics) are separate commands. Stages that a profile does not use are skipped by
configuration (`stages.skip`, or the stage's own `enabled = false`), and a skipped stage passes its input through.

### 8.3 Data model and artifacts

Every JSON artifact carries `"schema": "rushes.<name>/<n>"` and has a JSON Schema in
`src/rushes/data/schema/artifacts/`. Tests validate every artifact the golden takes produce.

| Artifact | Schema | Written by | Content |
|---|---|---|---|
| `work/ingest.json` | `rushes.ingest/2` | ingest | rushes with role, hash, fps, duration, offset to the voice track, drift ppm, audio track |
| `work/voice.wav` | | ingest | the **Voice track**, 48 kHz mono float |
| `work/analysis.json` | `rushes.analysis/1` | analyze | per rush: face boxes at 5 fps (median-filtered), frontal score, screen activity per second, scene changes |
| `work/words.json`, `work/sentences.json` | `rushes.words/1`, `rushes.sentences/1` | transcribe | words `{w, t0, t1, p}` in take time; sentences `{id, t0, t1, text, words:[i..j]}` |
| `work/flags.json` | `rushes.flags/1` | retakes | `{sentence id: [flag, reason]}` with the rule or proposal that set it |
| `work/plan.json` | `rushes.plan/1` | plan | chapters by sentence id, layout hints, proposals and their validation result |
| `work/edl.json` | `rushes.edl/2` | cut (+ scan) | pieces `{rush, src0, src1, out0, out1, f0, f1}`, kept and cut sentence ids with reasons, chapters in output time, fps, runtime |
| `work/scan.json`, `work/redact.json` | `rushes.scan/1`, `rushes.redact/1` | scan | hits with source and action; blur boxes `{rush, t0, t1, x, y, w, h}` |
| `work/matte/<range>.mkv` | | matte | FFV1 gray16 alpha per consumer-scoped piece range (also in the range cache) |
| `work/mezz/<piece>.mkv` | | last enabled pixel stage (skin, bokeh) | processed picture per piece, FFV1, exactly `f1 - f0` frames |
| `work/overlays/<stage>.json` | `rushes.overlays/1` | camoverlay, graphics, chapterstrip, zoom | overlay manifest: `{id, kind, out0, out1, box (normalised), clip, z}` |
| `work/audio.json`, `work/mix.wav` | `rushes.audio/2` | audio | every chain step's measurements and the audio gates |
| `work/captions.json`, `out/captions.srt`, `.vtt`, `work/captions.ass` | `rushes.captions/1` | captions | cues in output time with chosen baseline and the boxes avoided |
| `out/master.mp4` | | render | the **Master** |
| `out/timeline.otio` / `.edl` | | cut | editable **Timeline** |
| `out/qa.json`, `out/contact.jpg`, `out/review/` | `rushes.qa/2` | qa | every gate `{name, value, threshold, pass, warn_only}`; engines and plugins used with licences; filmstrips at cuts |
| `out/meta.json` | `rushes.meta/1` | package | title variants with scores, description, chapters, tags, privacy (always present) |
| `out/thumbnail_*.jpg`, `out/thumbnails.json` | `rushes.thumbnails/2` | thumbnails | candidates and **Scorecards** |
| `out/short_*.mp4`, `out/shorts.json` | `rushes.shorts/2` | shorts | windows, layout, gates |
| `publish.json` | `rushes.publish/1` | publish | idempotency ledger (ADR 0013) |
| `state.json`, `.lock` | `rushes.state/2` | runner | per stage: status, key, timings, backend, engine, fallbacks; history |

The **Edits file** (`<take>/edits.json`, `rushes.edits/2`) keeps v0.1's `cut`, `keep`, `chapters` and adds
`redact` (manual blur boxes), `overlays` (manual graphic cues by sentence id), `thumbnail` (`text`, `frame` time) and
`shorts` (sentence-id ranges). Every field is optional and validated.

### 8.4 Run folder and caching

```text
<take>/_rushes/<profile>/
  state.json  .lock
  work/  (decisions and intermediates)      out/ (deliverables)
~/.cache/rushes/
  models/<id>/<sha>   range/<engine>/<key>.mkv   node/hyperframes@<pin>/   encoder_probe.json
```

Cache rules (ADR 0005): a stage key covers its code and imported `rushes.*` modules, the resolved engine fingerprint,
the external tool version, the declared profile keys and input fingerprints; full BLAKE2b hashes for rushes (memoised
by path, size, mtime, inode); writes are atomic; range engines cache per piece. `rushes cache gc --max-gb` prunes.

### 8.5 The stage contract

Unchanged in spirit from v0.1, extended:

```python
@stage("matte", layer="picture", reads=["matte", "plugins.allow"], inputs=edl_and_rushes, outputs=["work/matte/"],
       version=1)
def matte(ctx: Ctx) -> None:
    eng = ctx.engines.select("matte")          # profile picks engine; hardware picks backend; licence gate applied
    for piece in ctx.edl.pieces_for(role="camera"):
        res = eng.run_cached(MatteReq(rush=piece.rush, f0=piece.f0, f1=piece.f1, seed_mask=ctx.take_file("mask.png")))
        ctx.check(res.frames == piece.f1 - piece.f0, "matte frame count")      # probe first, verify last
```

A stage never prompts, never reads global state, writes only through `ctx`, and raises `StageFailed(kind, message,
fix)`; `fix` is shown to people and agents.

### 8.6 Engine ports and the plugin API

Designed three ways in parallel *(codebase-design, design it twice)*:

| Design | Interface | Strength | Weakness |
|---|---|---|---|
| Minimal | one `Engine` protocol (`probe`, `fingerprint`, `run(Job) -> Result`), named files in and out | one contract for everything; tiny | untyped inputs; engines lose domain types |
| Flexible | registries of capabilities, artifact types, stages and engines, all data | third parties add anything without core changes | stringly typed; open-ended stitching and ordering; depth drops |
| Ports and adapters | one typed port per stage family, decorator-built in-process engines, subprocess and fake adapters | the common case (add an engine) is one function; strong types; fakes for free | a new family costs a port |

**Chosen: ports and adapters with the minimal design's single manifest and wire format** (ADR 0004). Deletion test:
removing the port layer would push licence gating, backend fallback, caching and docs generation into every stage.

```python
# rushes/engines/ports.py (sketch; exact signatures in PLAN.md task F2)
@dataclass(frozen=True)
class Manifest:
    id: str                    # "matte/birefnet"
    family: str                # "matte"
    version: str
    licence: str               # SPDX id; non-permissive forces isolation="subprocess" and an opt-in
    isolation: Literal["inproc", "subprocess"]
    backends: tuple[str, ...]  # preference order, "cpu" last
    params_schema: dict        # JSON Schema; merged into the profile schema as <family>.params.*
    weights: tuple[str, ...] = ()
    unit: Literal["whole", "range"] = "whole"
    overlap_s: float = 0.0     # temporal context a range engine needs on each side
    mem_gb: float = 1.0        # per worker, used by the memory-aware scheduler

class Engine(Protocol[Req, Res]):
    manifest: Manifest
    def probe(self, backend: str) -> bool: ...            # cheap, never raises
    def run(self, req: Req, ctx: EngineCtx) -> Res: ...   # raises EngineError(kind=...)

# an in-process engine, the common case
@matte.engine("matte/birefnet", licence="MIT", backends=("cuda", "rocm", "coreml", "directml", "cpu"),
              unit="range", overlap_s=0.5, params={"model": {"enum": ["hr-matting", "portrait"]}, ...})
def birefnet(req: MatteReq, ctx: EngineCtx) -> MatteRes: ...
```

**Subprocess protocol** (plugins, any language): an executable `rushes-engine-<name>` reading and writing one JSON
object per line on stdio:

```text
-> {"rushes_engine": 1, "op": "manifest"}
<- {"ok": true, "manifest": {...}}
-> {"op": "probe", "backend": "cuda"}
<- {"ok": true, "available": true}
-> {"op": "run", "req": {"rush": "/abs/a.mkv", "f0": 120, "f1": 900, "out_dir": "/abs/scratch/k", ...}}
<- {"progress": 0.42}
<- {"ok": true, "res": {"alpha": "/abs/scratch/k/alpha.mkv", "frames": 780}}
   or {"ok": false, "error": {"kind": "oom", "message": "..."}}
```

Bulk data travels as files in a scratch folder Rushes creates per job; the plugin gets a scrubbed environment (only
`PATH`, `HOME`, locale, GPU variables and variables the profile lists). Error kinds: `unavailable`, `oom`, `bad_input`,
`failed`, `protocol`. Discovery: entry points `rushes.engines`, `rushes-engine-*` on PATH, `~/.config/rushes/engines/*.json`.
Every family ships a fake engine and `rushes.testing.engine_contract(engine, sample_req)`.

**Stage families and their ports**

| Family | Request -> result | Engines (core / plugin) |
|---|---|---|
| `transcribe` | audio -> words | whisper.cpp, faster-whisper, onnx-asr Parakeet, sidecar / CrisperWhisper |
| `align` | audio + words -> words | WhisperX-style CTC (core when added) |
| `diarize` | audio -> speaker turns | pyannote community-1 (gated weights: user fetch), NeMo Sortformer |
| `matte` | rush range (+ seed mask) -> alpha | birefnet, mediapipe / matanyone2 |
| `depth` | frames -> relative depth | Video Depth Anything Small / VDA Base, Large |
| `face` | frames -> boxes, landmarks, blendshapes | MediaPipe, YuNet |
| `ocr` | frames -> text boxes | RapidOCR, Tesseract |
| `graphics` | template + params + window -> alpha clip | HyperFrames / Remotion 4.x |
| `thumbnail_render` | template + params -> PNG + word boxes | HyperFrames still, Playwright, Pillow |
| `llm` | prompt + schema -> proposal | none, openai-compatible (local first), openai, anthropic |

### 8.7 Hardware abstraction

ADR 0011. `hardware.detect()` (v0.1) reports GPUs, ffmpeg hwaccels, working encoders (probed) and Python extras. v0.2
adds per-engine backend probes and a scheduler:

- Backend resolution per stage: engine preference list ∩ detected ∩ probe-passed; `hardware.accel` (a single value)
  restricts the list; CPU is always last.
- Encoders: NVENC (`cuda`), VideoToolbox, QSV, VAAPI, AMF, then libx264/libx265/SVT-AV1; AV1 hardware where the probe
  passes (RTX 40+, RDNA3+ VAAPI including the Radeon 890M class).
- Model runtimes: ONNX Runtime execution providers (CUDA, ROCm/MIGraphX, DirectML, CoreML, OpenVINO, CPU) for core
  models; PyTorch devices (CUDA, ROCm/HIP, MPS, CPU) for plugins; whisper.cpp builds (CUDA, Vulkan, HIP, Metal, CPU).
- Memory-aware workers: `workers = clamp(floor(max_memory_gb / manifest.mem_gb), 1, cpu_count)`; ONNX sessions are
  created with the CPU memory arena disabled (predecessor lesson: about 0.4 GB saved per worker).
- `rushes doctor --json` prints the per-stage plan, including warnings such as "matte on CPU: about 10-15x real time".
- Remote workers (opt-in, environment-configured, ADR 0011 addendum): `RUSHES_REMOTE_URL` puts a `remote:<backend>`
  backend (for example `remote:cuda`) in front of an in-process engine's local backends; the worker is another machine
  running the same Rushes version, and the usual fallback moves to local backends when it is unreachable, busy or
  fails. The client resolves `"auto"` parameters against the device memory the worker's health reports, so cache keys
  and records name the concrete model. A run probes (and wakes) each worker at most once. This is a network exception
  to 8.1: inputs (whole rush files; for matting a proxy of each range) are uploaded to the worker, and the bearer token crosses the network in
  plain HTTP unless a TLS proxy is in front (docs/remote-workers.md).

### 8.8 LLM provider

v0.1's `rushes.llm` stays the only path to a model. Additions:

- Prompts live in `src/rushes/data/prompts/<id>.md` with a version; the prompt id and version are part of the stage key.
- Replies are cached by (prompt id, version, model, input hash) in the run folder, so re-runs replay the same
  **Proposal** without a call and stay reproducible; `--refresh-llm` asks again.
- `temperature = 0`, `seed` where the server supports it, `max_calls` per run (default 20), and a time budget.
- Untrusted text is fenced and labelled as data; validators accept only ids from offered sets (ADR 0002).
- Order of recommendation in docs: llama.cpp server (or Ollama, vLLM, LM Studio) on `127.0.0.1`; hosted providers are
  opt-in and `doctor` warns that transcripts leave the machine.

### 8.9 Agent interface

- Non-interactive everywhere; `--json` envelope with `rushes_json: 1`, closed error kinds (ADR 0012, including `interrupted` for Ctrl-C), fixed exit codes, and a
  `fix` sentence (ADR 0012). `rushes contract --json` describes every command.
- `rushes review <take>` writes a review pack an agent can read cheaply: transcript with flags, EDL summary, contact
  sheet, a filmstrip and waveform at each cut (vendored video-use `timeline_view`), gate table.
- `skills/rushes/SKILL.md` is the procedure; it tells agents to edit profiles and edits files, never code, and to stop
  before publishing.
- A thin MCP server may be generated from the contract after v1.0 (not a goal before).

### 8.10 Web UI look and components

The studio (`rushes serve`, ADR 0019) is black and white. `ui/src/lib/tokens.ts` is the single source; a unit test
checks every contrast pair (WCAG AA) and that every colour token is a neutral grey except the two status hues.

| Token | Dark (default) | Light | Use |
|---|---|---|---|
| `bg` / `surface` / `raised` / `hover` | `#0a0a0a` / `#111111` / `#1a1a1a` / `#242424` | `#ffffff` / `#fafafa` / `#f2f2f2` / `#e8e8e8` | page, panels, controls, hover |
| `line` | `#2a2a2a` | `#dcdcdc` | borders |
| `text` / `muted` / `faint` | `#f5f5f5` / `#a3a3a3` / `#8c8c8c` | `#0a0a0a` / `#4d4d4d` / `#666666` | text by importance |
| `accent` / `accentText` | `#fafafa` / `#0a0a0a` | `#0a0a0a` / `#fafafa` | primary actions, the current item |
| `ok` | `#e5e5e5` | `#262626` | done (with an icon and a word, never colour alone) |
| `warn` | `#d4b06a` | `#7a5a00` | needs attention (muted amber) |
| `bad` | `#f2726f` | `#c0262d` | errors and destructive actions (restrained red) |
| pipeline layers | grey ramp `#767676` to `#f5f5f5` | grey ramp `#262626` to `#757575` | stepper and timeline lanes, always labelled |

Hierarchy comes from contrast, weight, size and spacing, never from hue. Focus is a 2 px ring in the text colour
(white on dark, black on light). The video area stays black in both themes. Motion is 150 to 200 ms and off under
`prefers-reduced-motion`. App chrome is not selectable text (no stray caret or selection when clicking around); paths,
commands and transcripts stay selectable.

Generic controls come from maintained open-source libraries, not hand-rolled code: shadcn-svelte components (MIT,
copied into `ui/src/lib/components/ui`) on bits-ui primitives (MIT: dialog, tabs, radio group, select, dropdown menu,
tooltip, slider, with their keyboard and focus behaviour), Tailwind CSS v4 (MIT, build time), Lucide icons (ISC) and
svelte-sonner toasts (MIT). The shadcn colour variables are written from the same palette (`shadcnVars`). Domain views
(timeline, before / after, live scrub, the preview box) stay custom.

The home page lists projects (take folders) with a state and one next action each (not started, running with a
percentage, needs review, done, stopped), and leads with **New project**: name a folder, add footage (upload, or copy
files into the folder shown; files are picked up as they arrive), pick or make a profile, start. The run view's preview
box is a state machine with something useful in every state: where to add footage, the take itself before a run (with
its facts and Start run), the stage checklist while a run starts, the live frame, the cause and fix of a failure with
Retry, and the finished video.

## 9. Profile system

ADR 0001. v0.1 already implements most of this; additions are marked **new**.

**File.** TOML. Top-level keys: `name`, `description`, `extends`, `brand`, `platforms`, `changelog`,
**`profile_version`** (planned, not in v0.2: see "Versioning and migration"), **`plugins`** (new, `{allow = ["matte/matanyone2"]}`). Sections per stage
(`[cut]`, `[audio]`, `[matte]` ...), each with an `enabled` key where the stage is optional, an `engine` key where
the stage has a port, and `[<stage>.params]` for engine parameters (validated against the engine's schema).

**Profile stack and merge.** Base profile -> extends chain (cycle detection; a profile may extend a same-named built-in)
-> the profile -> brand (`brand_values.*` only) -> hardware preset -> `--set` overrides. Tables merge per key; arrays
and scalars replace. Every effective value remembers its source (`profile explain`).

**Search path.** `--profile-path`, `$RUSHES_PROFILE_PATH`, `./profiles`, `~/.config/rushes/profiles`, built-ins.

**Brand file.** `[brand]` name, font, font_dir, text/outline/accent colours, logo, links, credits; **new**:
`templates_dir` (the creator's own graphics and thumbnail templates, which shadow built-ins by name), `palette`
(named colours templates may use), `logo_mark` (small corner mark, optional). A brand never changes pacing, sound or
gates.

**Platform specs.** Data files with source URL and `verified` date (v0.1). **New:** a nightly check flags specs older
than 180 days; QA reads safe zones, limits and loudness references from them; package reads title/description limits.

**Schema.** `schema.py` is the single source; engine `params_schema` are merged in at load time under
`<family>.params`; the JSON Schema and `docs/profile-reference.md` are generated; validation gives did-you-mean
suggestions (v0.1). **New:** schema entries carry `since` (version added) and optional `deprecated` (replacement key),
which drive warnings and the reference docs.

**Versioning and migration (planned; not implemented in v0.2).** v0.2 renames no key, so there is nothing to migrate
yet and the loader does not accept a `profile_version` key (an unknown top-level key is a profile error). The first
release that renames a key or changes its meaning adds `profile_version` (absent = 1) together with its first
migration. Then: `profile_version` increments when a key is renamed or changes meaning. Migrations
are pure functions `migrate_vN_to_vN1(dict) -> dict`, run in order in memory with a warning; `rushes profile migrate`
rewrites the file and appends a changelog line. Property tests: migrations are idempotent and their output validates.

**Commands.** `profile list | show | explain | diff | validate | new | schema` (v0.1) plus **`migrate`**, and
**`profile pack`** (v1.0: export a folder of profiles, a brand and templates as a shareable pack; `--profile-path`
consumes it).

**Example (v0.2 talking head with bokeh and graphics)**

```toml
name = "my-explainers"
description = "Explainers to camera, desk setup"
extends = "talking-head"
brand = "brand.toml"
changelog = ["2026-12-20: softer blur", "2027-01-04: lower third on first mention of a link"]

[matte]
enabled = true            # bokeh needs the matte
engine = "birefnet"
[matte.params]
model = "hr-matting"
temporal = 0.6            # 0 = per-frame, 1 = maximum smoothing on static shots

[bokeh]
enabled = true
strength = 0.8            # share of the maximum circle of confusion (2.5 % of frame width)
keep_sharp = 0.1          # objects this much nearer than the subject stay sharp

[skin]
enabled = true
strength = 0.5            # 0.4 very faint .. 1.0 light; never generative

[graphics]
enabled = true
lower_third = { template = "lower-third/clean", at = "first_sentence" }
link_cards = true
```

## 10. Stages

Each stage: what it does, tool (default engine / alternatives / plugins), interface, quality bar (gates), tests, and
whether it is reused or a home-built true gap. "Port" means an algorithm from the predecessor pipeline, generalised
(person-tuned constants become profile keys or are computed relative to the take; ADR 0016).

### 10.1 ingest (source)

- **Does:** finds rushes by role (globs in the profile), probes them, hashes them, syncs every rush to the voice track
  by audio cross-correlation (v0.1); **new in v0.2** conforms variable-frame-rate sources to constant frame rate with a
  warning; **new in v0.3** measures drift by correlating at start and end (ppm) and corrects drift over
  `ingest.max_drift_ppm` (default 20) with `atempo` on the secondary audio.
- **Tools:** ffprobe, numpy xcorr; audalign (MIT) as an optional engine for many devices.
- **Gates:** sync confidence (peak ratio) above threshold; drift under `ingest.max_drift_ppm`; VFR sources conformed to
  CFR (flagged).
- **Tests:** synthetic two-device take with a known offset and 50 ppm drift; property: offset recovered within 1 ms for
  random offsets in ±10 s.

### 10.2 analyze (source) — new

- **Does:** per rush with picture: face boxes, frontal score and landmarks summary at 5 fps on a 960 px proxy (YuNet or
  MediaPipe through the `face` port); screen activity (mean absolute frame difference at 480 px) and scene changes.
  Shared by plan (face share), captions (placement), camoverlay (framing, corner choice), thumbnails, shorts (reframe).
- **Tools:** MediaPipe (Apache-2.0), YuNet (MIT), ffmpeg decode.
- **Gates:** none (informational); writes coverage stats.
- **Tests:** synthetic frames with a drawn face-like box via a fake `face` engine; real-engine test on the CC0 sample
  marked `slow`.
- **Gap?** Port (predecessor `analyze.py`).

### 10.3 transcribe, retakes, plan, cut (words)

Kept from v0.1 with these changes:

- **transcribe:** engines behind the `transcribe` port; **new** Parakeet via onnx-asr for fast CPU word timestamps;
  sidecar engine; WhisperX alignment as an `align` engine (v0.3). Words keep probability. Transcript cached per rush
  hash (video-use rule 9). CrisperWhisper (verbatim fillers, NC weights) as a plugin.
- **retakes:** v0.1 rules (last take wins on 3+ shared opening words; editor talk regexes; pure filler; fragments)
  plus optional LLM proposals (false start, tangent). True gap (no mature tool detects retakes); home-built.
- **plan:** chapters (rule-based, optional LLM titles by sentence id); **new** layout hints for two-view formats (face
  share target, minimum view length) ported from the predecessor `validate.py`, as profile keys, off by default.
- **cut:** word-boundary pieces with pre/post roll (v0.1); **new** auto-editor's asymmetric margin semantics and
  minimum clip/cut (`cut.margin_before`, `cut.margin_after`, `cut.min_clip`, `cut.min_cut`), and in v0.3 optional
  speed-up of long inactive stretches instead of cutting (`cut.inactive = "cut" | "speed"`, `cut.inactive_speed`),
  following the auto-editor skill; frame indices `f0/f1` on every piece; the at-least-half word-inclusion rule (share >= 0.5).
- **Time model:** in v0.2 every piece plays at 1:1 speed; `f0/f1` are frame indices at the **output** frame rate
  (`render.fps`, or the primary rush's rate when 0); secondary rushes are conformed to that rate at ingest. The
  `cut.inactive = "speed"` option arrives in v0.3 with a per-piece `speed` field, `atempo` audio (pitch preserved),
  caption times divided by the speed, and the piece properties generalised; until then the key is rejected.
- **Gates (in qa):** no cut inside a word (edge more than 20 ms inside a kept word fails), no partly kept sentence, no
  pause over `qa.max_pause`, cuts per minute under `cut.max_cuts_per_min`, chapter rules.
- **Tests:** properties for piece maths (section 14); retake rule examples; EDL -> OTIO -> EDL roundtrip.

### 10.4 scan (safety)

- **Does:** v0.1 transcript scan (secret patterns, Luhn-checked cards, gitleaks, profile word lists) and optional OCR of
  kept screen seconds; **new**: OCR hits become blur boxes in `work/redact.json` (padded, held from 1.0 s before to 1.6 s
  after the hit, ported) applied by render, so the scan fixes instead of only failing; hits in the transcript still cut
  the sentence or fail per `scan.on_hit`; **new** optional Presidio (MIT) PII analyzer on transcript and OCR text
  (v0.3).
- **Gates:** unresolved hits (`on_hit = "fail"`) stop the run; every applied blur is listed in qa.json.
- **Tests:** synthetic frame with a fake key drawn in it (fake OCR engine) -> box in redact.json -> blurred region in a
  rendered frame (pixel variance drop).

### 10.5 audio (picture layer)

- **Does:** splice the voice track with equal-power 30 ms fades at every cut; then the **voice finish chain** ported
  from the predecessor (measured, absolute thresholds): pre-gain to -23 LUFS; high-pass (default 70 Hz, 3rd order,
  optional auto from a measured F0); de-plosive (sub-150 Hz band dip above its own 95th percentile + 6 dB); conditional
  denoise (DeepFilterNet only if the pause floor exceeds -62 dBFS, capped 4-12 dB; else ffmpeg `afftdn` or none);
  downward expander (2:1, max -8 dB, threshold from the measured floor); static EQ (profile list, flat by default);
  band-limited de-esser (5-9 kHz, relative to speech RMS); optional AIR shelf above 10 kHz (never presence at 2-5
  kHz); slow VAD-gated gain riding over 3 s speech windows toward about 4 LU LRA (pauses ignored, +-6 dB, no room-tone
  lift); compressor (`acompressor` 2:1); peak catcher (`alimiter` 4x oversampled); linear gain to the target; optional
  music bed ducked with a VAD-driven envelope (-12 to -18 dB, about
  50 ms attack, 300-800 ms release); SFX bus placed relative to the voice's 95th-percentile momentary loudness; master
  limiter after the gain solve, re-solved until integrated loudness is within 0.3 LU.
- **Tools:** ffmpeg filters, numpy/scipy, DeepFilterNet (MIT/Apache), pyloudnorm (MIT), silero-vad (MIT) for ducking;
  ffmpeg-normalize (MIT) remains the simple engine (`audio.chain = "simple"`).
- **Gates:** integrated loudness within `qa.loudness_tolerance` of target (default -16 LUFS speech; -14 for music
  formats); true peak <= -1.0 dBTP on the *delivered AAC*; voice crest >= 9 dB (sample peak and 400 ms window median);
  master limiter active < 5 % of the time; pause floor <= -55 dBFS; zero clipped samples.
- **Information:** qa reports the voice's VAD-gated 3 s LRA and the spread of speech-p90 levels between 30 s windows;
  these describe consistency but never fail a run.
- **Tests:** synthetic speech-like signals (modulated noise bursts at varied levels, with pauses) through the chain;
  slow levelling moves speech LRA toward target without lifting pauses and with bounded gain slope; AIR rises above
  10 kHz while 2-5 kHz stays flat; oracle: pyloudnorm on the output within 0.3 LU of target; gate unit tests with
  failing inputs.
- **Gap?** The chain is home-built from mature filters (no mature open spoken-word finishing tool exists with these
  gates); port.

### 10.6 matte (picture) — new

- **Does:** a soft alpha for the subject on camera pieces only, cached per piece range.
- **Engines:** `birefnet` (default; MIT; HR-matting or portrait named explicitly; about 1024 px inference) and
  `mediapipe` (fast) with the Rushes temporal alpha filter; `matanyone2` plugin (SAM 3 seed + MatAnyone 2; NC).
- **Temporal alpha filter** (home-built true gap; no permissive temporal matting exists): motion-adaptive EMA (weight
  rises with local frame difference, so motion never lags; static regions smooth), guided-filter upsample against the
  full-resolution luma, clamped between the 3x3-eroded and dilated low-resolution matte (prevents dark-hair smear),
  optional 1 px grow, 0.8 px feather scaled to width.
- **Interface:** `MatteReq(rush, f0, f1, seed_mask?) -> MatteRes(alpha_path, frames)`; alpha FFV1 gray16.
- **Gates:** frame count exact; matte stability on static-camera ranges (share of pixels crossing 0.5 per frame, default
  max 1.0 %; the GPL baseline measured 0.76 % and the u2net cut-outs 1.07-1.32 %); empty-matte detector (subject area
  under 2 % on a camera piece with a face track fails).
- **Tests:** filter properties (idempotent on constant input, output in [0,1], bounded per-frame change on static
  input); fake engine for stage tests; slow test on the benchmark clip compares stability against recorded numbers.

### 10.7 skin (picture) — new, off by default

- **Does:** very faint complexion evening on the subject's face; never generative. Ported: MediaPipe face landmarks
  (EMA that resets on fast motion) -> skin mask (face oval grown 6 %, eyes, brows, lips, nostrils removed; segmenter
  skin/hair classes every 5th frame; fine-texture guard so stubble, brows and hairline are untouched; feather) ->
  frequency separation (high frequencies, pores, never modified) -> guided-filter tone evening plus a Lab a* redness
  pull toward the local skin mean -> `out = I + strength x (masked deltas)`. The predecessor's beard prior becomes an
  optional generic `skin.protect_beard` heuristic, off by default.
- **Tools:** MediaPipe (Apache-2.0), OpenCV, numpy. Accurate colour conversion flags for ffmpeg (`accurate_rnd`,
  `full_chroma_int`, `full_chroma_inp`) to avoid the 1.3-level darkening found in the predecessor.
- **Gates:** mean change inside skin <= 1.0/255 at the default strength; texture preserved (Laplacian variance in skin
  >= 98 % of the source); frame-to-frame change of the retouch layer <= 0.25/255 (no shimmer); zero change outside the
  mask.
- **Tests:** synthetic face-like patch with high-frequency texture: texture energy preserved, low-frequency blotch
  reduced; property: strength 0 is identity.
- **Gap?** True gap: every open retouch model is generative (GFPGAN, CodeFormer).

### 10.8 bokeh (picture) — new, off by default

ADR 0009. Clean plate per shot (temporal median where the subject moved, else push-pull fill of the dilated subject
hole, or a `plate.*` rush in the take); optional depth from Video Depth Anything Small every N frames (EMA), else a
flat plate; 2-3 depth layers blurred once in linear light with anti-aliased disc kernels (7 radii, interpolated by
circle of confusion), soft highlight bloom; subject composited with edge decontamination in the soft band; camera
grain measured on flat background and re-added; optional face sharpen (unsharp, clipped, strength 0.35 default 0).

- **Gates:** halo gate (luminance step across the edge band against the source, normalised); flicker on the plate
  (mean absolute frame difference of the blurred plate on static shots <= source); frame count exact.
- **Tests:** synthetic scene: textured background, flat-coloured moving disc as the subject with a known alpha ->
  background blurred (high-frequency energy drop), subject pixels unchanged inside alpha 1, no subject colour inside
  the plate (decontamination property).
- Writes the **Mezzanine** for camera pieces.

### 10.9 camoverlay (picture) — new

- **Does:** places the camera over the primary rush in screen formats. Styles: `rounded` (default; analytic
  anti-aliased rounded rectangle, inset ring, two-layer soft shadow), `circle`, `cutout` (uses the matte). Ported
  framing: one static crop around the median face box over visible spans (no tracker wobble). By default the scored
  corners choose one take-wide placement; only at least 20 seconds of sustained obstruction permits a recorded cubic
  move. Cut-outs union a cached stationary attached-foreground mask into their temporally clamped alpha. Morphs
  (0.35 s, cubic) between full-frame face and corner when a face piece is adjacent; appearances ease otherwise.
- **Output:** alpha overlay clips per run of screen pieces, boxes registered in `work/overlays/camoverlay.json` for caption avoidance.
- **Gates:** overlay never overlaps a registered caption box or graphic; geometry is fixed except recorded eased
  changes; static foreground alpha does not flicker; border <= 2 px at 1080p equivalent.
- **Tests:** corner chooser property tests (hysteresis: no move within `min_dwell`; deterministic), synthetic render
  of one frame per style compared with a golden still (SSIM >= 0.99).

### 10.10 zoom (picture, v0.3) — new

- **Does:** screen-recording zoom to what is being talked about or clicked. Targets from a cursor/click log sidecar
  (`cursor.jsonl`, `{t, x, y, button}`) or, without one, from speech + OCR (the sentence's key term found on screen;
  skipped in browser chrome; expanded to the whole visual line; zoom limited to 1.5x). Camera path from a spring-mass-
  damper model with a dead zone (0.5 x 0.7 of the frame) and about 175 ms click anticipation (constants from the MIT
  Screen-Studio-Effects project; Cap's AGPL implementation is reference only). Applied as a per-frame `crop` from the
  full-resolution source and one `scale` (never `zoompan`, which judders).
- **Optional logger:** `rushes record-cursor` (v0.3): pynput on Windows/macOS, evdev/libinput on Linux X11; documents
  the Wayland limitation.
- **Gates:** text height after zoom within readable bounds; zoom velocity and acceleration limits (no whip).
- **Tests:** spring properties (converges, no overshoot past target with the default damping ratio, dead zone holds
  still for small moves).
- **Gap?** True gap (cursor-driven zoom exists only in AGPL/GPL recorders).

### 10.10b moves (picture, v0.3) — new

- **Does:** the camera moves talking-head channels use, on the base picture only. Overlays (camoverlay, graphics,
  captions) are composited after it and never zoom.
  - **Slow push-in:** 3-8 % scale over 4-12 s, eased (ease-in-out, or a gentle ease-out). It moves toward the face or
    subject centre from the analyze face track and is never off-frame. It resets at cuts, or alternates in/out across
    cuts.
  - **Punch-in:** an instant 8-15 % reframe at a cut, which hides a jump cut and lands emphasis. It is placed from the
    transcript: emphasis words, or a sentence start after a filler cut. Two punch-ins in a row never share a scale.
  - **Ken Burns:** on stills and screen B-roll, guarded by text legibility. It never zooms past the scale where
    on-screen text (OCR line height) goes soft.
- **Shape:** the stage writes a per-output-frame transform track, `work/moves.json` (`rushes.moves/1`: per move
  `{id, kind, out0, out1, scale0, scale1, centre path, ease, reason}`). Render applies it to the base layer after
  picture/matte/skin/bokeh and before overlays. It uses the same crop-then-one-scale renderer as zoom (10.10), with
  sub-pixel accurate expressions and high-quality resampling (never `zoompan`, which judders). Motion is evaluated
  at the output frame rate.
- **Quality:**
  - **Headroom:** source pixels per output pixel is tracked per range. A 4K source on a 1080p master zooms
    losslessly up to 2x. Above the headroom, the move's scale is capped (default) or kept with a qa warning
    (`moves.over_headroom = "cap" | "warn"`).
  - **Gates:** a qa gate for jitter (frame-to-frame centre and scale must be monotonic and smooth within a tolerance)
    and for softness (effective upscale above 1.0 is flagged).
- **Restraint:** `moves.style = "subtle" | "energetic" | "off"`, default `subtle`. Each style is a preset of scale
  ranges, durations and `moves.max_per_min` (a per-video cap).
- **Review:** every move is an R2 decision (`move:<id>`) with a reason, for example "push-in during the key claim at
  0:14". It shows up in the agent mind events (`considering` candidates, `decided`). In the GUI it can be vetoed or
  adjusted (drag start/end, change the scale), and the autonomy dial applies.
- **Gap?** Partial. Editors do this by hand, and auto-editors offer fixed zooms. There is no open tool that plans
  transcript- and face-aware moves with a headroom guard.

### 10.11 multicam (picture, v0.3) — new

- **Does:** podcast and interview switching. Diarisation (pyannote community-1, gated weights fetched by the user;
  NeMo Sortformer alternative) -> speaker turns -> shot list: current speaker's camera after `switch_delay`, wide
  shot on overlap, laughter or turns shorter than `min_shot`, cut-away limit, reaction shots optional. Output is EDL
  per camera; render selects the camera per piece.
- **Gates:** minimum shot length; no switch inside a word; each speaker on screen when speaking at least X % of their
  time.
- **Tests:** property: every shot >= `min_shot`; with one speaker the camera never switches.
- **Gap?** True gap (open switchers are AGPL or paid).

### 10.12 picture (picture)

v0.1 filter plan: layout, fit, denoise, LUT, eq. **New:** white balance and grade from a measured grey or skin patch
written as a `.cube` with colour-science (BSD-3) and applied with `lut3d`; profile `picture.grade` replaces the
predecessor's hard-coded grade string; corner vignette option; reframe for vertical (v0.3) through the face track
(One-Euro smoothing, dead zone).

### 10.13 graphics (picture) — new

ADR 0008. Templates (`lower-third/*`, `link-card/*`, `chapter-card/*`, `end-card/*`, `title-card/*`) are HTML files with
a parameter schema, rendered once per cue as alpha clips by the `graphics` port (HyperFrames pinned, telemetry off; or
Remotion 4.x plugin). Cues come from rules (lower third at the first sentence; link card when a registered link phrase
is spoken, at most once per link, at least 20 s apart; chapter card at each chapter) or the edits file. Placement
avoids faces (face track) and the cam overlay; boxes go to `work/overlays/graphics.json`. Motion follows cut-the-curve: arrivals reveal
the surface and text together (all content starts within two frames, binary opacity, power4.out), exits are mirrored power4.in, travel about 12 %
of the frame; SFX for card in/out are optional CC0 sounds placed by the audio stage's SFX bus.

- **Gates:** template lint (no remote URLs, fonts loaded, eases parsed, durations within bounds); rendered clip has an
  alpha channel and the exact frame count; text contrast against the frame region behind it >= 4.5.
- **Tests:** template lint unit tests; render one template with the fake engine (golden PNG) and, in the `node` test
  marker, with HyperFrames (SSIM against a golden still >= 0.98).

### 10.13b chapterstrip (picture) — new, off by default

The cut stage's chapter list is already in output time. When `[chapters] strip = true`, a small chapter-start label
uses the plan's specific title for `strip_duration` seconds as either a translucent pill or plain shadowed text
(`strip_style`). Consecutive duplicate titles merge; screen layouts use `strip_screen_corner` in the lower third above
captions and away from camera overlays, avoiding top chrome. It eases in/out and is suppressed under designed cards
and full-frame base overlays. Each visible span is a transparent still registered in
`work/overlays/chapterstrip.json`, so captions avoid it and the normal render composites it. Profiles targeting Shorts
and derived Shorts omit it. The implementation uses the core image renderer and bundled font, with no graphics engine.

### 10.14 captions (picture)

v0.1 chunking (phrase breaks, never ending on a function word, max characters, lines) and styles (`clean`,
`highlight`). **New:** placement that avoids faces, registered overlays and busy UI by walking candidate baselines
(ported); a soft halo instead of a box when the background is bright; per-word highlight in brand colours for vertical
formats; at-least-half word-inclusion rule; output-time offsets property-tested. Burned last inside each composite window.

- **Gates (qa):** reading speed <= `captions.max_cps`; line length; cue gaps; no caption word that is not in kept audio;
  no caption box overlapping an overlay box.

### 10.15 render (picture)

ADR 0006. Fast path (no mezzanine stage enabled and no overlay registered): the v0.1 single ffmpeg pass, cutting by
frame index like the full path. Full path: per-piece mezzanine reads
with the picture filter plan, frame-exact piece lengths, composite windows split where the overlay set changes, captions
last per window, one encode per window, stream-copy concat with explicit durations, audio muxed, intro/outro joined.
Encoder picked per ADR 0011 with CPU fallback.

- **Gates:** frame count equals `round(runtime x fps)`; A/V duration difference <= `qa.av_sync_ms`; every window's
  first and last frame times match the plan.

**Failure semantics.** A failed **Gate** ends the **Run** with exit 1 and `error.kind = "gate_failed"`;
`out/master.mp4` stays on disk for inspection but `qa.json` says `"pass": false` and `publish` refuses it. No stage
retries itself to pass a gate, and a gate failure never switches engine: the only automatic retries are engine
fallbacks on `unavailable` or `oom` (ADR 0004) and solver iterations inside a stage (the loudness re-solve). Built-in
profiles ship with `qa.warn_only = []`. Warn-only
results are listed by `publish` before it uploads.

### 10.16 qa (gate)

v0.1 gates (loudness, true peak, A/V, black, freeze, pauses, platform limits, scan, captions, lint) plus the new audio
dynamics gates (10.5), matte stability and halo (10.6, 10.8), skin limits (10.7), overlay/caption collisions, frame
count, and the frozen-picture gate scoped to camera pieces. **VMAF** against the mezzanine is recorded as information,
not a gate, when an ffmpeg with libvmaf is available and the fit keeps the mezzanine's shape (Debian's build lacks it;
skipped with a note otherwise). Writes `out/review/` (filmstrip + waveform at each
cut, ±1.5 s) and the contact sheet. Records every engine, backend and plugin with its licence.

### 10.17 package, thumbnails, shorts (derived)

- **package:** v0.1 (title scoring, description template, chapters, tags, lint, optional LLM variants validated by
  code). **New:** link list from the brand with UTM-free plain URLs by default; platform field limits from specs.
- **thumbnails:** ADR 0010. Ported frame picker (blendshapes, eye contact relative to the take's median pose, blink,
  sharpness), cut-out (matte port on a still, choke, translucent-edge decontamination, optional rim), HTML templates
  with text-behind-subject occlusion rules, scorecard at 320x180 and 168x94 (OCR every word, contrast >= 4.5 behind
  glyphs, words <= 4, face 20-55 % height, bottom-right clear, greyscale check, clutter), three candidates from
  different templates.
- **shorts:** v0.1 window finder; **new** layouts: face-centred 9:16 crop from the face track (One-Euro smoothed),
  stacked screen-over-face for screen formats (neither cropped blind), word-highlight captions within platform safe
  zones; audio sliced from the finished master so loudness matches; gates on duration, safe zones and loudness.
  OpenShorts and AutoClip are evaluated as alternative engines in v0.3 (bake-off), not adopted blind.

### 10.18 publish (separate command)

ADR 0013. YouTube (v0.1) gains the idempotency ledger, thumbnail upload (`thumbnails.set`), caption track upload and
playlist add, each quota-aware (insert 100/day bucket; captions.insert 400 units). v0.4 adds TikTok, Instagram, LinkedIn,
Vimeo publishers behind the same interface, draft or private by default, and documents platform limits (Instagram
needs a public URL, so Rushes refuses and explains).

### 10.19 learn (v0.4, separate command) — new

Retention-to-edit feedback: pull audience retention (`audienceWatchRatio`, `relativeRetentionPerformance` by
`elapsedVideoTimeRatio`) and impressions CTR via the YouTube Analytics and Reporting APIs into SQLite; map each drop to
output-time words and the edit decisions at that point (cut type, view, overlay, pause, zoom) through the EDL; report
per profile which decisions coincide with drops; propose profile changes as a diff the creator accepts with
`rushes profile apply-suggestion`. Never changes a profile by itself. True gap.

## 11. Licence tiers

ADR 0003. Summary:

| Tier | Allowed licences | Rules | Examples |
|---|---|---|---|
| core | MIT, BSD, Apache-2.0, ISC, Unlicense, CC0, HPND, OFL fonts; LGPL/GPL **executables** called as programs | may be a default; installed by extras or the system | FFmpeg (program), whisper.cpp, faster-whisper, auto-editor, BiRefNet, MediaPipe, YuNet, ONNX Runtime, pysubs2, libass, DeepFilterNet, pyloudnorm, HyperFrames, Playwright, RapidOCR, gitleaks, Presidio, VDA Small |
| plugin | GPL/AGPL libraries, source-available, custom model licences, NC code or weights, no licence | out of process, user-installed, never vendored or default, opt-in via `plugins.allow`, flagged in qa.json | MatAnyone 2, SAM 3, CrisperWhisper, VDA Base/Large, DeepGaze, Remotion, Gyroflow, RVM, OpenShorts |
| reference | read, never copy | ideas only | Cap zoom spring (AGPL), OpenMontage (AGPL), Remotion skills (no licence) |
| exclude | not used | | rembg default model (BRIA RMBG-2.0, NC), TruffleHog (AGPL, network verification), madmom |

Content in the repository: own code and text, CC0 media and SFX, OFL fonts with their licence files. Music and stock
are pointers with per-take licence manifests. Vendored skills keep their LICENSE and UPSTREAM.md; CC-BY-SA skill text is
cited, never copied.

## 12. Security and privacy

**Threat model** (what can go wrong, and the control):

| Threat | Control |
|---|---|
| Malformed media exploits a decoder | FFmpeg called as a separate process with the current pinned build; plugins in their own processes; optional container mode for plugins (`plugins.container = true`) |
| Prompt injection through transcripts, OCR or file names | text fenced as data; validators accept only offered ids; models never choose paths, commands or times (ADR 0002) |
| A plugin is malicious or buggy | user-installed only; scrubbed environment; scratch folder per job; outputs validated; licence and source shown by `rushes plugins list` |
| Secrets or personal data on screen or in speech | scan stage: cut or blur before render; gates fail on unresolved hits; publishing refuses a failed run |
| Credential leakage | tokens in files with 0600 permissions or environment variables named in the profile; never printed, logged or written to run folders; gitleaks in CI |
| Accidental public upload | private default, explicit privacy, read-back, `--confirm-public`, idempotent ledger (ADR 0013) |
| Supply chain (hijacked release, unpinned npx) | pins everywhere; 7-day cooldown; licence re-check; sha256 for model weights; no `@latest`; CI actions pinned to SHAs with least privilege; zizmor and actionlint |
| Data leaving the machine | `run` makes no network calls except a configured LLM endpoint and, when `RUSHES_REMOTE_URL` is set, a remote worker; `doctor` warns for hosted providers; `--offline` makes any network attempt an error; no telemetry; HyperFrames telemetry disabled on every call |
| A remote worker exposes rushes or its token | opt-in by environment only (`hardware.remote = "off"` wins); it receives whole rush files, so it is the user's own machine on a trusted LAN: bind a LAN address, `--allow-ip`, a firewall rule scoped to the client, never port-forwarded; the token goes in a 0600 file and is compared in constant time, but crosses the network in plain HTTP unless a TLS proxy is in front; the worker runs only Rushes' own in-process engines, checks params against the engine schema, caps request sizes and imports types only from `rushes.*` (docs/remote-workers.md) |
| Personal data in the repository | scrub check in CI and pre-commit, CC0 media with manifests, metadata tag check (ADR 0016) |

`SECURITY.md` (exists) gains the plugin trust statement and a private reporting path (GitHub private vulnerability
reporting).

## 13. Performance budgets

Budgets are real-time factors (RTF = processing time / footage duration; lower is faster) for a 10-minute 1080p30
talking-head take, on three reference machines: **CPU** (8-core current x86 or Apple M-class, 32 GB), **iGPU**
(Radeon 890M class with VAAPI and Vulkan), **dGPU** (NVIDIA RTX 40-class, 12-16 GB). CI (4 vCPU) only checks the sample
take end to end. Budgets are checked by `rushes bench` in a nightly job with ±30 % tolerance and listed in release
notes; a regression past budget opens an issue.

| Stage | CPU | iGPU | dGPU | Notes |
|---|---|---|---|---|
| ingest + hashing | 0.02 | 0.02 | 0.02 | disk bound |
| analyze (5 fps, 960 px) | 0.10 | 0.08 | 0.05 | |
| transcribe | 0.10 (Parakeet) / 0.25 (whisper.cpp small) | 0.08 (Vulkan) | 0.03 | cached per rush |
| retakes + plan + cut | < 5 s total | | | no LLM; with a local LLM < 60 s |
| scan (transcript; OCR at 1 fps sampled) | 0.15 | 0.10 | 0.05 | OCR optional |
| audio finish | 0.10 | 0.10 | 0.10 | CPU only |
| matte `mediapipe` | 0.8 | 0.5 | 0.3 | |
| matte `birefnet` (1024) | 15 (doctor warns) | 4 | 1.5 | the expensive stage; per piece, cached |
| skin | 1.5 | 1.5 | 1.0 | mostly CPU |
| bokeh (excluding matte) | 1.5 | 1.2 | 0.8 | |
| graphics | <= 4x each clip's duration | | | browser on CPU; small clips |
| render 1080p | 1.0 (x264 medium) | 0.3 (VAAPI) | 0.2 (NVENC) | |
| qa | 0.3 | 0.3 | 0.3 | VMAF adds 0.5 when enabled |
| thumbnails (3 candidates) | 60 s | 40 s | 20 s | |
| shorts (each) | 1.0x its length | 0.4x | 0.3x | |

**Memory:** every stage <= `hardware.max_memory_gb` (default 60 % of RAM); the design point is <= 8 GB peak per stage
at 4K through memory-aware worker counts, uint8 4K arrays, decimated blurs and streamed ffmpeg pipes (predecessor
measurements: 4K skin pass 22 fps with 4 workers at 6.7 GB; bokeh 3 workers at 6.4 GB). **Disk:** mezzanine and range
cache bounded by `cache gc` (default 20 GB) and deleted after a passed master unless kept.

**Sample take end to end on CI CPU: <= 120 s** (today the whole test suite takes about 35 s).

## 14. Testing and QA strategy

*(test-driven-development, property-based-testing, verification-before-completion, codebase-design "the interface is
the test surface")*

**Discipline.** Every task in PLAN.md starts with a failing test, watched failing for the right reason, then the
minimal code, then refactor. No completion claim without the command output pasted into the task's PR description.

**Layers of tests**

| Layer | What | Where it runs | Dependency category *(codebase-design, DEEPENING)* |
|---|---|---|---|
| Unit | pure functions: chunking, piece maths, gates, scorers, migrations, corner chooser, spring | every PR | in-process |
| Property | Hypothesis properties below | every PR (default 100 examples; 1000 nightly) | in-process |
| Stage | one stage through its `@stage` interface with fake engines and synthetic media from ffmpeg `lavfi` | every PR | local-substitutable (real ffmpeg) |
| Contract | `engine_contract` for every engine (fakes on PR; real ones in slow jobs); CLI JSON contract against schemas; artifact schemas | every PR | |
| Golden take | CC0 sample take end to end on CPU: gates pass, artifacts validate, key numbers within tolerance (runtime, cut count, LUFS) | every PR | |
| Visual / audio regression | SSIM of frames at fixed output times vs recorded goldens (>= 0.98); LUFS/TP/crest within tolerance | nightly and on component bumps | |
| Engine quality | benchmark clip per engine: matte stability, halo, speed, memory | nightly with `slow`, manual with `gpu` | true external models |
| Publish | request bodies (privacy always present, private default), read-back mismatch, idempotency ledger, all with a fake client | every PR | true external: mocked at the Publisher port |

**Properties** (strongest property the code supports, per the property catalog):

1. *Invariant*: for any ordered, non-overlapping pieces and fps, the sum of per-piece frame counts equals
   `round(runtime * fps)` and every piece starts on `round(out0 * fps)`.
2. *Roundtrip*: for any time inside a kept piece, take time -> output time -> take time is the identity (within
   1e-5 s).
3. *Invariant*: caption cues are monotonic, non-overlapping, within `[0, runtime]`, and every caption word is a kept
   word under the at-least-half rule (share >= 0.5).
4. *Roundtrip*: chunking then joining the chunk words gives the input words in order.
5. *Roundtrip*: EDL -> OTIO -> EDL preserves pieces at frame precision.
6. *Identity and override*: merging an empty child profile gives the parent; for every key, `explain` reports the last
   layer that set it.
7. *Determinism and sensitivity*: the cache key is stable under dict reordering; changes when any declared profile key
   or input changes; does not change when an undeclared key changes.
8. *Idempotence*: profile migrations applied twice equal once, and their output validates.
9. *Idempotence / bounds*: the temporal alpha filter on a constant matte returns it; output always in [0, 1]; on static
   input the per-frame change is bounded.
10. *Oracle*: the loudness solve reaches the target within 0.3 LU measured by pyloudnorm.
11. *Stability*: publish idempotency keys are equal across retries of one intent and differ across intents.
12. *Hysteresis*: the cam overlay corner never moves within `min_dwell` and never mid-sentence.

**Fixtures.** Synthetic media generated by `scripts/make_sample_take.py` and ffmpeg `lavfi` sources (cheap,
licence-free); the CC0 sample take; a public-domain benchmark clip for picture engines (stored as a release asset, not in
git, with a manifest and hash). No mocks of ffmpeg.

**Review aids.** `rushes review` filmstrips and the contact sheet are attached to PRs that change picture or cut
behaviour (CI uploads them as artifacts).

**Definition of done (every task).** Failing test seen; tests green (`uv run pytest -q`); `uv run ruff check` and
`ruff format --check` clean; `scripts/scrub_check.sh` passes; generated files in sync (schema, reference docs,
contract); docs page updated in the right Diataxis quadrant; CHANGELOG line appended; command outputs pasted.

## 15. Documentation strategy

*(diataxis: four kinds, never mixed; documentation-and-adrs: ADRs, drift detection, prose review.)*

Target layout of `docs/` (built with MkDocs Material, MIT, to GitHub Pages; the README stays the landing page):

| Kind | Purpose | Pages (initial) |
|---|---|---|
| Tutorials (learning by doing) | first success, guaranteed to work | "Your first video" (sample take), "Make a profile for your format", "Let an agent edit a take" |
| How-to guides (a goal, for the competent) | one task each | install on NVIDIA / AMD / Intel / Apple; cut or keep a sentence; use a local LLM; add background blur; add a camera overlay; add a lower third; make shorts; publish privately to YouTube; write an engine plugin; update components; tune the voice finish |
| Reference (consulted, austere, generated where possible) | machinery | CLI (from the contract), profile keys (from the schema), stages (inputs, outputs, keys, gates), components (from the registry), artifact schemas, gates, engine protocol |
| Explanation (understanding) | why | architecture and layers, deterministic first, licence tiers, caching, how mattes and clean-plate bokeh work, why thumbnails are never generated, glossary, ADRs |

Migration of v0.1 docs: `docs/stages/*.md` mix reference with "why this tool"; split each into a reference page and a
short explanation section in `explanation/tools.md`. `docs/profiles.md` mixes explanation and how-to; split. `docs/agents.md`
becomes a tutorial plus a how-to.

**Drift control.** Generated references have sync tests (v0.1 has this for the schema). A CI script applies the
documentation-and-adrs drift check (last commit touching a stage module vs its doc page) and warns, listing "stale" and
"can't tell" separately. The prose review pass (keep every number, command and caveat) is part of each docs PR.

## 16. Release and update process

*(open-sourcing; modern-python; api-and-interface-design one-version rule)*

- **Versioning:** SemVer, tags `vX.Y.Z`, `-rc.N` for candidates. Before 1.0 a minor release may break, but only with a
  migration (profiles) or one release of deprecation warnings (CLI, JSON). From 1.0 the stability tiers of ADR 0012
  bind.
- **Changelog:** Keep a Changelog, appended per change, never rewritten.
- **Release workflow:** pushing a tag builds sdist and wheel, runs the full test suite and the golden take on CPU,
  publishes to PyPI with **trusted publishing** (OIDC, no long-lived token), attaches build provenance, creates a GitHub
  Release from the changelog section. Cadence: every two weeks after v1.0, bundling component bumps ("this release's
  tool updates").
- **Component updates:** nightly bump PRs (ADR 0015); a maintainer merges after reading the comparison summary.
- **Supported platforms:** Linux x86_64 and arm64, macOS arm64, Windows x86_64; CPython from 3.11 to the newest
  stable release (CI tests the oldest and newest on Linux, newest on macOS and Windows).
- **Release readiness (v1.0)** from the open-sourcing skill: secrets audit of the full history first (gitleaks over all
  commits, Actions logs, releases); README a newcomer can follow verbatim from a clean clone; LICENSE, NOTICE, SPDX
  metadata agree; CONTRIBUTING, CODE_OF_CONDUCT, SECURITY present (they are); `.editorconfig`; Dependabot with
  cooldown; branch protection with required checks; secret scanning and push protection on; semver tags; docs site.
  The readiness script currently reports three gaps: `.editorconfig`, automated dependency updates, semver tags.

## 17. Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Permissive matte quality disappoints on hair | medium | high (visible) | temporal filter + guided upsample + clamp; moderate blur strength hides matte errors; plain rounded camera frame as a never-fails style; NC plugin for those who accept it; benchmark report decides defaults |
| BiRefNet on CPU too slow for users without a GPU | high | medium | `mediapipe` engine; doctor warning; range cache; matte only kept camera pieces |
| HyperFrames churn (3.5 releases/day, 0.x) or licence/behaviour change | high | medium | exact pin, cooldown, golden graphics renders, Playwright fallback, port isolation |
| Name collision: an MIT npm package `rushes` (an agent video review desk) and two small GitHub projects share the name | certain | medium (search, confusion) | open decision (18.1); PyPI name is free |
| ROCm on new consumer GPUs flaky | medium | low | ONNX Runtime and Vulkan paths; CPU fallback recorded per stage |
| Platform API changes (privacy default, quotas) | high over time | high for publishing | explicit fields, read-back, quota-aware, platform specs with verified dates and a staleness check |
| Scope creep across formats | high | medium | milestones ship format by format; built-in profiles beyond six are community-contributed |
| Single maintainer bus factor | high | high | ADRs, generated references, plan with bite-sized tasks, agent-drivable maintenance |
| Agent-written code quality drift | medium | medium | TDD, properties, contract tests, golden takes, review checklist |
| Copyleft contamination by a contributor | low | high | registry licence test, CONTRIBUTING rules, PR template checkbox, no vendored plugin code |

## 18. Open decisions for the maintainer

Only decisions that change what gets built and that the evidence cannot settle. Each has a recommendation.

1. **Name collision.** *Resolved 2026-12-09: keep the name **Rushes**; the GitHub description includes "video
   pipeline"; a basic trademark search happens before the v1.0 launch, not before the quiet public flip.* An actively maintained MIT npm package named `rushes` (a local review desk for agent-made video,
   with an MCP server) and two small GitHub projects named Rushes do agent video editing; PyPI `rushes` is free; no
   trademark search was done. *Recommendation:* keep **Rushes** for the project and the PyPI package (different
   ecosystem, different job: editing vs reviewing), add "video pipeline" to the GitHub description for search, and
   run a basic trademark search before the public launch. Alternative: rename now, before any public link exists.
2. **When to flip the repository public, and when to launch.** *Resolved 2026-12-09: flip public quietly at v0.2,
   once v0.2 is tagged and the demo clip is in the README; no announcement; Show HN at v1.0. A final scrub of the tree
   and the whole history (no author references, no secrets) runs before the flip.* *Recommendation was:* flip public quietly when v0.2 is
   done (issues and early users start), announce with Show HN at v1.0 on a weekday between 12:00 and 17:00 UTC, with
   one secondary channel. Alternative: stay private until v1.0.
3. **Demo footage with a person.** *Resolved 2026-12-09: public-domain/CC footage, never the author.* The demo uses a
   raw, uncut answer from a NASA public-domain interview plus a NASA visualization as screen b-roll; no name, title or
   logo of the speaker in Rushes graphics, and a "NASA does not endorse Rushes" credit line. Sources, licence evidence,
   rejected candidates and the storyboard: `docs/design/demo-plan.md`.
4. **Ship the non-commercial matting plugin wrapper from this repository?** *Resolved 2026-12-09: yes, as
   recommended: a separate opt-in package in `plugins/rushes-matanyone2/`, never a dependency of `rushes`, with the
   licence terms printed on install and in every qa.json that used it (PLAN.md Task V13).* The wrapper code would be Apache-2.0; the
   model it drives is not. *Recommendation:* yes, as a separately installed package in `plugins/rushes-matanyone2/`,
   never a dependency of `rushes`, with the licence terms printed on install and in every qa.json that used it.
   Alternative: document the protocol and leave plugins to third parties.
5. **PyPI ownership.** *Open: needs the maintainer (account creation).* Trusted publishing needs a PyPI account that owns the `rushes` project (with 2FA), created and
   held by the maintainer. *Recommendation:* the maintainer's own PyPI account, project created at the first release,
   trusted publisher bound to the repository's release workflow.
6. **A test channel for publishing integration tests.** *Open: needs the maintainer (account creation).* Safe-zone checks and an end-to-end private upload need a
   throwaway YouTube channel and OAuth client owned by the maintainer. *Recommendation:* create one dedicated test
   channel; uploads stay private and are deleted by the test.

Decided by evidence (recorded so they are not re-asked): Apache-2.0; hosting under the maintainer's account; HyperFrames
as the graphics renderer; BiRefNet + temporal filter as the default matte; no telemetry; GitHub Discussions instead of
a chat server; no self-hosted CI runners on a public repository (fork PRs would execute on the maintainer's machine);
docs on GitHub Pages without a custom domain.

## 19. What is left to the builder

**Calls made after the builder check** *(brainstorming: a fresh reviewer read this document as a builder; minor
questions were settled here as the designer's call)*:

- *Porting source.* The predecessor pipeline is private and is not copied into this repository. The algorithms and the
  constants that matter are written into this document and PLAN.md; an implementer with access to the private
  original (the maintainer's own agents) may read it for reference but writes fresh, generalised code that passes the
  scrub check.
- *Mezzanine ownership.* Section 6, question 7.
- *Speed-up and frame rates.* Section 10.3, time model: 1:1 pieces in v0.2, output-rate frame indices.
- *Gate failure.* Section 10.15, failure semantics.
- *Model weights.* Rushes never hosts weights; the registry points at upstream release files (BiRefNet and rembg
  publish ONNX exports; MediaPipe, YuNet, Parakeet and Video Depth Anything publish theirs) with sha256 pins. If an
  upstream file disappears, the registry entry is marked unavailable and the engine reports `unavailable`. A budget row
  whose backend does not work on a model is reported as "not met" in the benchmark report, never silently dropped.
- *Hardware verification.* Acceptance needs measured numbers on CPU (CI) and on at least one GPU family available to
  the maintainer; other backends ship as "implemented, untested" and say so in `doctor` and the hardware docs until a
  user report or a runner confirms them.
- *Old run folders.* A run folder is a cache: a `state` schema bump re-runs every stage with a note. User-authored
  files are migrated forever: `edits.json` v1 and profiles without `profile_version` keep loading.
- *Joining windows.* Windows are composited into lossless FFV1 parts, stream-copied together, then encoded once for
  delivery with the chosen encoder (ADR 0006). This costs disk, not quality, and works with every hardware encoder.
- *Benchmark footage.* v0.2 picture work is verified on a synthetic scene and on the public-domain interview trim from
  `docs/design/demo-plan.md` (open decision 3, resolved).

**Left to the builder:** Exact internal helper names; the order of tasks inside a milestone
where PLAN.md marks them independent; numeric defaults not given here (set from the benchmark clip and recorded in the
profile reference with the measurement); the docs site theme; how many built-in templates ship at first (at least one
per graphic kind and three thumbnail templates).
