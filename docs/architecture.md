# Architecture

## The stage contract

A stage is a Python function registered with `@stage(name, reads=[...], inputs=[...], outputs=[...])`
(`src/rushes/pipeline.py`). It reads files from the run folder and the profile keys it declared, and writes files.
It never reads global state, never prompts, and raises `StageFailed` with an actionable message when it cannot go on.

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
| source | ingest | everything else is in master-audio time |
| words | transcribe, retakes, plan, cut | the edit is decided on words, before any pixel work |
| safety | scan | secrets and personal data are caught before render |
| picture | picture, audio, captions, render | one render pass makes the master |
| gate | qa | deterministic gates; a failing master stops the run |
| derived | package, thumbnails, shorts | only derived from a master that passed |

`rushes publish` is a separate, explicit command, never part of `run`.

## Caching

A stage's cache key is a hash of: its source code, the files listed in `inputs`, the profile values of the keys in
`reads`, and the take's `edits.json` for the stages that declare it (`TAKE_EDITS`: plan, cut, scan, render,
thumbnails, shorts). A rush is hashed in full; a file a stage wrote is keyed by its producer's stage key, recorded in
`state.json` `files` (a file changed since, by hand, falls back to size + first/last MiB). A stage re-runs when its key
changes or an output is missing. Changing `captions.max_chars` therefore re-runs captions, render, qa and the derived
stages, but not transcription, cut or audio. `--force` ignores the cache; `--only`, `--from` and `--to` select stages.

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
