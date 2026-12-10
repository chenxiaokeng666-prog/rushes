# Architecture

## The stage contract

A stage is a Python function registered with `@stage(name, reads=[...], inputs=[...], outputs=[...], needs=[...],
writes=[...])` (`src/rushes/pipeline.py`). It reads files from the run folder and the profile keys it declared, and
writes files. It never reads global state, never prompts, and raises `StageFailed` with an actionable message when it
cannot go on. `needs` are the run-folder artefacts it reads and `writes` the files it may write besides its outputs:
the stage graph is derived from them (below), and two tests check them against what each stage really reads and
writes (ADR 0020).

```text
<take>/                      your media (+ optional edits.json, transcript.json)
<take>/_rushes/<profile>/
  state.json                 per-stage status, cache key, timing, history
  work/                      intermediate artifacts (what each stage decided)
  out/                       deliverables
```

## Layers

| Layer | Stages | Why this order |
|---|---|---|
| source | ingest, analyze | everything else is in master-audio time |
| words | transcribe, retakes, plan, cut | the edit is decided on words, before any pixel work |
| safety | scan | secrets and personal data are caught before render (scan may rewrite the EDL) |
| picture | picture, audio, matte, skin, bokeh, camoverlay, graphics, captions, render | one render pass makes the master |
| gate | qa | deterministic gates; a failing master fails the run and cannot be published |
| derived | package, thumbnails, shorts | prepared beside the master; released only by the gate |

The layers are the display order and the order of `rushes run --serial`. They are not the run order.

## The stage graph and the scheduler

The run order is a graph derived from the declarations: stage B depends on stage A when one of B's `needs` matches a
file A writes (`rushes.pipeline.stage_graph`). `rushes run` executes it (`rushes.sched`): every stage starts as soon
as its dependencies have finished, so analyze and transcribe run together right after ingest, package and thumbnails
are made while the picture layers work, captions run beside matte, skin and bokeh. Shorts reframe from the mezzanine qa keeps, so they follow qa.

Each stage gets a **lane**: `cpu` (this machine), `gpu:<backend>` (a local GPU encoder or model backend, such as
`gpu:vaapi`) or `remote:<machine>` (a [remote worker](remote-workers.md)). An engine stage takes the lane its engine
selection picks; render and shorts the lane of their encoder (`hardware.encode`). The CPU lane runs
`hardware.parallel` stages at once (0 = a quarter of the cores, 1 to 4), a local GPU and each worker one; every local
stage claims its memory estimate against `hardware.max_memory_gb`, and a stage bigger than the budget runs alone. A
failed stage cancels only the stages that depend on it; the others finish and stay cached, and the run fails.
`rushes run --serial` (or `hardware.schedule = "serial"`, or `RUSHES_SERIAL=1`) runs one stage at a time in the
layer order. Lanes, waits and the graph are in the event stream (`waiting`, `lane`, `run_start.deps`), in
`work/schedule.json` and in `rushes status --json` (`lane`, `waits_on` per stage).

`rushes publish` is a separate, explicit command, never part of `run`.

## Caching

A stage's cache key is a hash of: its source code, the files listed in `inputs`, the profile values of the keys in
`reads`, and the take's `edits.json` for the stages that declare it (`TAKE_EDITS`: plan, cut, scan, render,
thumbnails, shorts). A rush is hashed in full; a file a stage wrote is keyed by its producer's stage key, recorded in
`state.json` `files` (a file changed since, by hand, falls back to size + first/last MiB). A stage re-runs when its key
changes or an output is missing. Changing `captions.max_chars` therefore re-runs captions, render, qa and the derived
stages, but not transcription, cut or audio. `--force` ignores the cache; `--only`, `--from` and `--to` select stages.
Ingest, analyze and transcribe also keep their results in the take (`<take>/_rushes/.stages/`), so another profile of
the same take reuses them when their key is the same (see [caching](explanation/caching.md)).

## Determinism and models

Every decision that code can make is code. An LLM (optional, `[llm]` in the profile) may propose retake flags,
chapter titles and packaging copy; `rushes.llm.ask_json` validates each reply against a JSON Schema and a code check,
asks once more with the reasons, and otherwise the stage uses its deterministic fallback. Models pick sentence ids;
code supplies timestamps.

## Interchange

The EDL (`work/edl.json`) is the internal source of truth: frame-accurate source ranges, output times, kept and cut
sentence ids, chapters. It is exported as OpenTimelineIO (`out/timeline.otio`, when `opentimelineio` is installed) or a
CMX 3600 EDL (`out/timeline.edl`) so any edit can be finished by hand in an NLE.

## Extending

- A new tool behind an existing stage: add an engine to that stage, a profile enum value, a registry entry, a test.
- A new stage: a module in `src/rushes/stages/`, its name in `STAGE_NAMES`/`LAYERS`/`MODULES`, schema keys, docs page.
- A plugin (GPL, AGPL, non-commercial): never imported; call it as a separate program, behind an opt-in profile key,
  with a loud licence note in the registry and the docs.
