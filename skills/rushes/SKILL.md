---
name: rushes
description: Turn raw video/audio takes into a finished, quality-gated video with the Rushes CLI. Use when asked to edit, cut, caption, master, package or make shorts from raw footage, to tune a video-type profile, or to prepare an upload. Publishing stays private unless a person explicitly asks otherwise.
---

# Editing video with Rushes

Rushes is a CLI. You drive it by running commands, reading JSON and files, and editing **profiles** (one TOML per
video type) or a take's **edits.json**. Never edit Rushes source code to fix one video.

## 1. Check the machine

```bash
rushes doctor --json
```

Note `suggested_hardware_profile` and missing tools. CPU always works. If transcription tools are missing, install
`pip install "rushes[asr]"`, or provide a `transcript.json` sidecar in the take folder.

## 2. Pick or create the profile

```bash
rushes profile list --json
rushes profile explain talking-head --keys cut captions
rushes profile new my-show --extends talking-head     # writes profiles/my-show.toml
```

Pick the closest built-in (talking-head, screen-tutorial, vlog, short-vertical, podcast-2cam, gameplay,
news-explainer, voiceover-essay). Only write keys that differ. Validate after every edit:
`rushes profile validate my-show`.

## 3. Run

```bash
rushes run ./take --profile my-show --json
```

The take folder holds the media. Output goes to `./take/_rushes/my-show/` (`work/` = decisions, `out/` = deliverables).
Exit code 0 means every stage passed, including the QA gate. Every `--json` output is one envelope on stdout
(`rushes_json`, `command`, `ok`, `data`, `error`, `warnings`); on failure `error` has `kind`, `message`, `stage`, `fix`
(do the `fix`). Exit codes: 1 stage/gate failed, 2 usage or profile error, 4 publish refused, 127 missing tool.
`rushes contract --json` lists all commands, flags, error kinds and exit codes.

## 4. Review cheaply (text first, images second)

| Look at | For |
|---|---|
| every `work/*.json`, `out/*.json` | Every JSON artifact carries `schema`; list artifacts are `{schema, <key>: [...]}`. |
| `work/transcript.txt` | sentence ids, what was said |
| `work/flags.json` | which sentences were flagged as retake / filler / editor talk, and why |
| `work/edl.json` | kept pieces, `cut_sentences`, runtime |
| `work/audio.json` | loudness before/after, gates |
| `out/qa.json` | every gate with measured value and threshold |
| `out/contact.jpg` | one image showing the whole master |
| `out/meta.json` | title, description, chapters, tags, privacy |

For every cut at once: `rushes review ./take --profile <name> --json` writes `out/review/` (a filmstrip + waveform
PNG per cut, `gates.md`, `transcript.md` with flags). For any other range:
`python skills/video-use/helpers/timeline_view.py out/master.mp4 <start> <end>`.

## 5. Fix by editing data, then re-run

- Wrong sentence kept or cut: write `./take/edits.json` → `{"cut": [12], "keep": [7]}` (ids from transcript.txt).
- Chapter titles: `{"chapters": [{"id": 0, "title": "Intro"}, {"id": 9, "title": "Setup"}]}`.
- Transcript wrong (names, terms): add them to `[lint] proper` in the profile, or fix `transcript.json`.
- Pacing for the whole format: profile `[cut] max_pause`, `pre_roll`, `post_roll`.
- Caption look: `[captions]`. Sound: `[audio]`. Picture: `[picture]`. Packaging: `[package]`.
- A one-off experiment: `--set cut.max_pause=0.5` (not saved).

Re-run the same command; only affected stages run again. Add a short line to the profile's `changelog` for each
format-level change.

## 6. Stop conditions

Done when `out/qa.json` has `"pass": true` and the review shows nothing wrong. If a gate keeps failing after two
targeted fixes, stop and report the gate, its measured value and what you tried.

## 7. Publishing

Only when a person asks. Always dry-run first and show them the metadata:

```bash
rushes publish ./take --profile my-show --dry-run
rushes publish ./take --profile my-show                # uploads PRIVATE and reads the privacy back
```

Never pass `--privacy public --confirm-public` unless the person explicitly asked for a public upload in this task.

## Rules

- Deterministic first: prefer profile rules and edits.json over asking a model. If `[llm]` is enabled, its output is
  validated by code; do not bypass validation.
- Do not delete the take's original media. Everything Rushes writes is under `_rushes/`.
- Scan failures (secrets or personal data on screen or in speech) are fixed by cutting the sentence, never by
  disabling the scan.
