# Rushes

Rushes turns the raw recordings of one video into a finished, checked video and the things made from it (shorts,
thumbnails, upload metadata). This glossary fixes the words used for that domain in code, docs, profiles, issues and
agent prompts. It defines what things *are*; how they are built lives in [DESIGN.md](DESIGN.md) and the
[ADRs](adr/).

## Material

**Take**:
One folder holding everything recorded for one video: one or more **Rushes**, plus optional **Sidecars** and an
**Edits file**. The unit Rushes runs on.
_Avoid_: project, session, job, input folder

**Rush**:
One raw media file inside a **Take**: a camera file, a screen recording, a separate audio recorder file, a game capture.
_Avoid_: clip, source, input, footage file

**Primary rush**:
The **Rush** whose picture the **Master** is built on (in a screen tutorial, the screen recording; in a talking head,
the camera).
_Avoid_: main file

**Voice track**:
The single audio signal the edit is decided on and whose clock every other **Rush** is synced to.
_Avoid_: master audio (collides with **Master**), main audio

**Take time**:
Time measured on the **Voice track** clock, before any cut. Every **Rush** is placed on it during ingest.
_Avoid_: source time, raw time

**Output time**:
Time measured on the **Master**, after the cut.
_Avoid_: edit time, final time

**Sidecar**:
A file placed next to the **Rushes** that replaces a step's own work, for example a corrected transcript or a cursor
log.

**Edits file**:
A small per-**Take** file of human or agent decisions that override the rules for that one video (sentences to cut or
keep, chapter titles). Never used to change a whole **Format**; that is what a **Profile** is for.
_Avoid_: overrides, patch

**Sample take**:
A public-domain **Take** shipped with Rushes for tutorials and tests.

**Golden take**:
A **Sample take** with recorded expected results that tests compare against.

## Format and configuration

**Format**:
A kind of video a creator makes repeatedly (talking head, screen tutorial, two-camera podcast, gameplay, vertical
short). A creator usually has several.
_Avoid_: video type, genre, template

**Profile**:
The one file that describes everything that makes a **Format** look and feel right. One **Profile** per **Format**.
_Avoid_: config, preset, recipe, template

**Built-in profile**:
A **Profile** shipped with Rushes, meant to be extended rather than edited.

**Base profile**:
The **Built-in profile** every other **Profile** ultimately extends; it holds every default.

**Extends**:
The relation from a **Profile** to the one **Profile** it builds on; a **Profile** states only what differs.
_Avoid_: inherits from, parent

**Brand**:
A creator's shared identity values (fonts, colours, logo, links, credits) used by all of their **Profiles**. A **Brand**
never changes pacing, sound or any other **Format** choice.
_Avoid_: theme, style, look

**Preset**:
A small partial **Profile** applied on top for one concern that is independent of the **Format**, chosen at run time.
Rushes has hardware **Presets** only.
_Avoid_: hardware profile

**Platform spec**:
The published limits and conventions of a delivery destination (aspect, duration, loudness reference, title length,
safe areas). Read by **Gates** and derived steps; never changes a **Format** choice by itself.
_Avoid_: platform profile, platform preset

**Override**:
One profile value set for a single run from the command line, never saved.

**Profile stack**:
The ordered sources that produce a profile's effective values: **Base profile**, the **Extends** chain, the **Profile**
itself, **Brand**, **Preset**, **Overrides**. Every effective value knows which layer of the stack it came from.
_Avoid_: inheritance chain, cascade

**Profile key**:
One named setting in a **Profile**, written `section.key`.
_Avoid_: option, parameter, field

## Pipeline

**Run**:
One execution of the pipeline on one **Take** with one **Profile**.

**Run folder**:
The folder a **Run** writes, one per **Take** and **Profile**, holding **Decisions**, **Deliverables** and the run state.
_Avoid_: output dir, workspace

**Stage**:
One named, cached step of the pipeline that reads declared **Profile keys** and **Artifacts** and writes **Artifacts**.
_Avoid_: step, task, phase, node

**Layer**:
An ordered group of **Stages** with one purpose (source, words, safety, picture, gate, derived). Earlier **Layers** are
more fundamental; a later **Layer** never changes what an earlier one decided.
_Avoid_: tier, phase (a compositing element is an **Overlay** or a **Plate**, never a layer)

**Engine**:
One concrete tool or model that does a **Stage**'s work, chosen in the **Profile** (for example two speech recognisers
behind the transcribe **Stage**).
_Avoid_: backend (that is **Backend**), provider, driver, implementation

**Backend**:
The kind of hardware an **Engine** runs on for one **Run** (CPU, or a GPU API such as CUDA, ROCm, Vulkan, Metal, or a
video encoder block such as NVENC or VAAPI).
_Avoid_: device, accelerator, engine

**Component**:
Any third-party tool, library, model or agent skill Rushes uses, recommends or has rejected, with its licence and
**Pin**. Every **Engine** is built on one or more **Components**.
_Avoid_: dependency (too narrow), package

**Pin**:
The exact version of a **Component** Rushes is tested with.

**Licence tier**:
Where a **Component** may live given its licence: core (permissive, may be a default), plugin (copyleft, source-available
or non-commercial: opt-in only), reference (ideas only), excluded.

**Plugin**:
An **Engine** or **Stage** installed separately from Rushes and run as its own program, usually because of its
**Licence tier**. Never a default.
_Avoid_: extension, add-on, module

**Artifact**:
Any file a **Stage** writes. Either a **Decision** or a **Deliverable**, or an intermediate picture or sound file.

**Decision**:
An **Artifact** that records what a **Stage** chose and why (transcript, flags, edit decision list, audio report, gate
report), readable by a person or an agent.
_Avoid_: log, metadata, intermediate

**Deliverable**:
An **Artifact** meant to leave Rushes: the **Master**, **Derivatives**, caption files, upload metadata, an editable
**Timeline**.
_Avoid_: output, export

**Cache key**:
The fingerprint of everything a **Stage** depends on; when it is unchanged the **Stage** is not run again.

**Proposal**:
A suggestion from a language model (sentences to cut, chapter titles, title variants) that code checks before anything
uses it. A rejected **Proposal** leaves the rule-based result in place.
_Avoid_: AI decision, suggestion, completion

**Validator**:
Code that accepts or rejects a **Proposal** and says why.

## Words and the edit

**Transcript**:
Every spoken word of the **Voice track** with its start and end in **Take time**, grouped into **Sentences**.

**Sentence**:
A numbered group of consecutive words, the unit people and agents use to say what to cut or keep.
_Avoid_: segment, utterance, line

**Retake**:
A **Sentence** the speaker abandoned and said again; the earlier attempt is cut.
_Avoid_: duplicate, false start (a false start is a kind of **Retake**)

**Filler**:
A **Sentence** or word that carries no content ("um", "you know").

**Editor talk**:
Speech aimed at whoever edits the video ("let me say that again"), always cut.

**Piece**:
One continuous range of **Take time** kept in the edit.
_Avoid_: segment, clip, keep range

**Edit decision list**:
The ordered **Pieces** plus everything decided about them (cut **Sentences**, **Chapters**, runtime). The single source
of truth for the edit. Abbreviated EDL.
_Avoid_: cut list, timeline (that is **Timeline**)

**Chapter**:
A titled starting point in **Output time**.

**Timeline**:
The **Edit decision list** exported in a format a desktop editor opens, so the edit can be finished by hand.

## Picture and sound

**Matte**:
A per-frame transparency map that separates a subject (usually a person) from the background.
_Avoid_: mask (a **Matte** is soft; a mask is binary), alpha, segmentation

**Clean plate**:
A picture of the background with the subject removed, built once per shot.
_Avoid_: background image, empty frame

**Bokeh**:
Synthetic background blur that imitates a shallow-focus lens, built from a **Clean plate** and depth rather than by
blurring the whole frame.
_Avoid_: background blur, portrait mode

**Cam overlay**:
A camera picture placed over the **Primary rush** (a corner frame, or a cut-out person) in screen-recording formats.
_Avoid_: picture-in-picture box, webcam bubble, facecam

**Graphic**:
A designed, animated element rendered from a **Template** and composited over the picture: lower third, link card, end
card, title card.
_Avoid_: motion graphic, overlay (an **Overlay** is any composited element), effect

**Overlay**:
Any element composited over the main picture: a **Cam overlay**, a **Graphic**, the **Captions**.

**Template**:
A reusable, parameterised design for a **Graphic** or a **Thumbnail**, filled with values from the **Brand** and the
**Take**.

**Captions**:
The on-screen words of the speech in **Output time**, burned into the picture, delivered as a separate track, or both.
_Avoid_: subtitles (reserved for translated text), CC

**Mezzanine**:
A near-lossless intermediate of the processed picture for the kept **Pieces**, made once so heavy picture work is not
repeated and the **Master** is encoded only once.
_Avoid_: proxy (a proxy is a low-quality preview), intermediate

**Master**:
The finished long-form video of a **Run**, with picture, sound and burned **Captions**, that passed every **Gate**.
_Avoid_: final, export, render

**Gate**:
One measured, pass-or-fail check on the **Master** or a **Derivative** with a threshold from the **Profile** or a
**Platform spec**.
_Avoid_: test, check (too generic), lint

**Derivative**:
Anything made from a **Master** that passed its **Gates**: **Shorts**, **Thumbnails**, upload metadata.
_Avoid_: asset, by-product

**Short**:
A vertical **Derivative** cut from a stretch of the **Master** for short-form platforms.
_Avoid_: clip, reel (a platform name)

**Thumbnail**:
A still image that represents a video in a feed, composed from real frames of the **Take** and a **Template**. Never
contains a generated face.
_Avoid_: cover, poster

**Scorecard**:
The measured legibility and composition checks of a **Thumbnail** at feed sizes.

## Publishing

**Package**:
The upload metadata of a **Master**: title, description, **Chapters**, tags, category, privacy.
_Avoid_: SEO, metadata (too generic)

**Publish**:
Uploading a **Deliverable** to a platform, always as a separate, explicit act after a **Run**, never part of it.
_Avoid_: upload (the transport), post, release

**Publisher**:
The part of Rushes that knows one platform's upload interface.

**Read-back**:
Fetching what the platform actually stored after a **Publish** (privacy above all) and comparing it with what was sent.

## Relationships

- A **Take** holds one or more **Rushes**; exactly one is the **Primary rush** and one signal is the **Voice track**.
- A **Run** is one **Take** with one **Profile**; it writes one **Run folder**.
- A **Profile** **Extends** at most one other **Profile**, names at most one **Brand** and any number of
  **Platform specs**; its effective values come from the **Profile stack**.
- A **Stage** belongs to exactly one **Layer** and is done by one **Engine** per **Run**; an **Engine** runs on one
  **Backend** per **Run** and is built on **Components**.
- The **Edit decision list** is made of **Pieces**; **Captions** and **Chapters** are placed in **Output time** derived
  from it.
- A **Derivative** exists only for a **Master** whose **Gates** all passed.

## Example dialogue

> **Dev:** "The matte flickers on take 12. Should I add smoothing to the profile?"
> **Maintainer:** "Is it every **Take** of that **Format**, or this one? If it is the **Format**, raise
> `matte.temporal` in its **Profile**. If it is one bad **Rush**, that is not an **Edits file** matter either:
> file a bug with the **Engine** name and **Backend** from the gate report."
> **Dev:** "And the **Short** that was already made?"
> **Maintainer:** "It is a **Derivative**, so it is rebuilt automatically once the new **Master** passes."

## Flagged ambiguities

- "Layer" was used for three things in early notes: groups of **Stages**, the files that build a profile, and
  compositing elements. Resolved: **Layer** is only a group of **Stages**; files that build a profile form the
  **Profile stack**; compositing elements are **Overlays** and **Plates**.
- "Preset" and "platform profile" were both used for the platform files. Resolved: those are **Platform specs**
  (limits, read by gates); a **Preset** is a partial **Profile** applied on top (hardware only).
- "Profile" was used for hardware files ("hardware profile"). Resolved: those are **Presets**.
- "Segment" meant a kept range, a transcript sentence and a matting chunk. Resolved: **Piece** (kept range),
  **Sentence** (words); chunks of work inside an **Engine** are an implementation detail and have no domain name.
- "Master audio" collided with **Master**. Resolved: **Voice track**.
