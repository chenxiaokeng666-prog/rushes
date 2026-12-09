# Driving Rushes from an AI agent

Rushes is built so an agent can take raw footage to a finished, gated video without writing code and without a model
in the loop at run time.

## The loop

1. `rushes doctor --json`: know what the machine can do.
2. `rushes profile list --json`, pick the closest profile; `rushes profile new <name> --extends <closest>` for a new format.
3. `rushes run <take> --profile <name> --json`: returns the envelope below with the stage table in `data`. Add
   `--events -` to get progress events as JSON lines first, with the envelope as the last line ([reference/events.md](reference/events.md)).
4. On failure, read `error`: it names the kind, the stage and the `fix`. Typical fixes:
   - scan found a secret in sentence 14 -> add `14` to `edits.json` `cut`, re-run;
   - QA `pauses` failed -> lower `cut.max_pause` in the profile, re-run;
   - audio gates failed -> check `work/audio.json`, adjust `[audio]`.
5. Review cheaply: `rushes review <take> --profile <name> --json` writes `out/review/` (a filmstrip + waveform PNG at
   every cut, the gate table, the transcript with flags, the contact sheet; see [review.md](review.md)). For any other
   range: `skills/video-use/helpers/timeline_view.py`. `out/qa.json` also lists every engine and plugin with its licence.
   Every JSON artifact carries `schema`; list artifacts are `{schema, <key>: [...]}`.
6. Iterate on the profile or `edits.json`, never on code. Each re-run only redoes affected stages.
7. Stop when `out/qa.json` has `"pass": true`. Publishing is a human decision: `rushes publish` uploads private by
   default and refuses public without `--confirm-public`.

## The JSON contract

Every `--json` output is one object on stdout (logs go to stderr; nothing ever prompts):

```json
{"rushes_json": 1, "command": "run", "ok": false, "data": {...},
 "error": {"kind": "stage_failed", "message": "...", "stage": "scan", "file": null, "fix": "add 14 to edits.json cut"},
 "warnings": []}
```

`error.kind` is one of `usage`, `profile_invalid`, `missing_tool`, `stage_failed`, `gate_failed`, `engine_unavailable`,
`licence_blocked`, `publish_refused`, `locked`, `internal`, `interrupted` (Ctrl-C). Exit codes, the same with and without
`--json`: 0 ok, 1 a stage or gate failed, 2 usage or
profile error, 3 outdated components (`deps check --fail-outdated`: `ok` stays true, the outdated ids are in `warnings`), 4 publish refused, 5 locked, 127 missing external
tool, 130 interrupted. `rushes run` reports only the stage that failed in that run (`error.stage`), never an
older failure still in `state.json`. `rushes contract --json` prints the commands, flags, error kinds and exit codes, generated from
the code.

## Files an agent may edit

| File | Purpose |
|---|---|
| `profiles/<name>.toml` | the format: pacing, captions, sound, look, outputs |
| `<take>/edits.json` | one-video overrides (`rushes.edits/2`; every field optional, v1 files still load): `{"cut": [ids], "keep": [ids], "chapters": [{"id": n, "title": "..."}], "redact": [{"rush": "a.mp4", "t0": 1.0, "t1": 2.5, "x": 0.1, "y": 0.2, "w": 0.3, "h": 0.1}], "overlays": [{"sid": 4, "kind": "lower-third"}], "thumbnail": {"text": "...", "frame": 12.5}, "shorts": [{"from": 2, "to": 6}]}`. `redact` boxes are normalised blur boxes in source seconds, `overlays` are graphic cues by sentence id, `shorts` are sentence-id ranges. In a v2 file (with `"schema": "rushes.edits/2"`) an unknown field is a usage error with a "did you mean" fix; in a v1 file (no `schema`) it is ignored with a warning. |
| `<take>/transcript.json` | a corrected transcript (`{"words": [{"w", "t0", "t1"}]}`), used instead of ASR |

## Using a model inside the pipeline

Optional. Set `[llm] provider` to `openai-compatible` (llama.cpp server, Ollama, vLLM, LM Studio) with `base_url`, or
`openai` / `anthropic` with `model` and `api_key_env`. Then enable `retakes.llm`, `plan.llm` or `package.llm`. Every
reply is validated by code; on a bad reply the stage asks once with the reasons, then falls back to its rules.

## Skills

`skills/rushes/SKILL.md` is the procedure. The vendored skills (auto-editor, HyperFrames, video-use rules, packaging
doctrine) carry their own licences and upstream pins in each folder's `UPSTREAM.md`.
