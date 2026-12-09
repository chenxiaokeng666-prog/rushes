# Sign off cut, look and package before the final render

The final render is the expensive pass. With sign-off turned on, Rushes holds it until you have approved three things
in order: the **cut**, the **look** (look and sound) and the **package**. Each approval is recorded with the stage keys it covered, so
a later change re-opens only the approvals it touched.

## Turn it on

Sign-off is off in every built-in profile: `rushes run` goes straight through, as before. Turn it on in your profile:

```toml
[review]
signoff = true
```

or for one run with `--set review.signoff=true`. Switching it does not re-render anything (no stage reads the key).

## The loop

```sh
rushes run my-take --profile talking-head --to scan        # pieces and chapters exist
rushes signoff cut my-take --profile talking-head --note "pieces and chapters ok"
rushes run my-take --profile talking-head --to camoverlay  # the picture layer
rushes signoff look my-take --profile talking-head --sample "pieces 2, 7 and 11 at full quality"
rushes run my-take --profile talking-head --to captions    # graphics and captions
rushes signoff package my-take --profile talking-head
rushes run my-take --profile talking-head                  # the render starts
```

Run `rushes run` straight away instead and it stops at the render with `gate_failed` (exit 1); the message names
each sign-off that is missing or stale and the fix names the next command. The render is then `held` in
`rushes status`: it keeps the stage key of the master already on disk (if any), so nothing about that master is
forgotten, but `rushes publish` refuses while the render is held, because the current inputs no longer match it.
`rushes run --no-signoff` renders anyway and writes a note in `state.json` saying whether the gate would have held the
render, and why.

`rushes signoff status my-take --profile talking-head` shows where you are:

```text
sign-offs in my-take/_rushes/talking-head/signoff.json
  cut      signed    2026-12-09T10:02:11Z
  look     stale     2026-12-09T10:20:40Z  changed: matte
  package  signed    2026-12-09T10:31:05Z
render gate: on (review.signoff)
```

Every command takes `--json` and answers with the v1 envelope; `data` holds `path`, `enforced`, `signed` (the
group just signed, or null) and `groups`, one entry per sign-off with `state` (`unsigned`, `signed`, `stale`),
`changed`, `missing`, `drafts_changed`, `can_sign`, `at`, `note` and `sample`.

## What each sign-off covers

| Sign-off | Stages | You are approving |
|---|---|---|
| `cut` | ingest, analyze, transcribe, retakes, plan, cut, scan | the kept pieces, their order and the chapters (scan is included because its redactions rewrite the EDL) |
| `look` | picture, audio, matte, skin, bokeh, camoverlay | look and sound: grade, the mix, matte, skin, bokeh and the camera overlay, judged on a sample |
| `package` | graphics, captions | graphics and captions as they will be burned in |

A stage that is skipped (`stages.skip`) is approved as skipped. A stage that has not finished cannot be signed: the
error tells you how far to run.

Title and description drafts (the `package` stage) and thumbnails are made after the master, because they read the
QA report and each other. They cannot hold the render that makes them, so the package sign-off records their keys
when they exist and `status` lists them under `drafts_changed` when they change, without blocking anything. Render
settings, QA and shorts are not part of any sign-off.

The audio stage checks the mix against the QA loudness thresholds, so its key holds `qa.loudness_tolerance`,
`qa.max_true_peak`, `qa.min_crest`, `qa.max_limiter_share`, `qa.max_pause_floor` and `qa.warn_only`: changing one of
those re-opens `look`.

Planned: title and description drafts made before the final render (so the package sign-off can hold them) are a
later follow-up, and whether any built-in profile turns sign-off on is decided at the v0.3 release.

## Rules

- **In order.** `look` needs `cut` signed for the current keys, and `package` needs both. Signing out of order is a
  usage error (exit 2). Re-signing a stale group is always allowed once the groups before it are signed.
- **Only what changed re-opens.** A sign-off is valid while every stage key it recorded equals that stage's current
  key in `state.json`. Changing a caption style re-keys captions, so only `package` goes stale. Stage keys cascade
  through the files stages read, so a changed cut also re-keys the picture and caption stages that read the EDL, and
  all three re-open: the pieces themselves changed.
- **The gate checks a render that would run.** A cached master is not re-checked; a render whose inputs changed is.
- **You approve the last run, not pending edits.** Signing records the keys in `state.json`: the stages as they last
  ran. A profile change (`--set`, an edited profile file) or an edited `edits.json` that has not been run yet is not
  part of what you sign; the next run re-keys the stages it touches and those sign-offs go stale then.

## The record

`<run>/signoff.json`, schema `rushes.signoff/1` (`src/rushes/data/schema/artifacts/signoff.json`):

```json
{
 "schema": "rushes.signoff/1",
 "signoffs": {
  "cut": {"at": "2026-12-09T10:02:11Z", "stages": {"ingest": "<key>", "cut": "<key>", "scan": "<key>"},
          "drafts": {}, "note": "pieces and chapters ok", "sample": "", "rushes": "0.1.0"}
 },
 "history": [{"at": "2026-12-09T10:02:11Z", "group": "cut", "action": "sign"}]
}
```

When the run has a review pack (`work/draft/review.json`), the sign-off also records its hash as `review_pack`, so
you can tell which pack was looked at. Deleting `signoff.json` clears every sign-off.
