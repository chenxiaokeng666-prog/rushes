# Review loop: fast drafts and sign-off (design note, backlog)

Status: backlog, planned for v0.3 (PLAN.md, "v0.3 track: review loop"). Not built in v0.2.

## Problem

A creator records raw footage and audio and hands the take to Rushes, often through an agent. Today the first thing
they see is the finished master, after the full picture layer (matting, bokeh, skin, graphics) has run, which can take
hours on a CPU. Obvious problems (a wrong cut, a missing chapter, a caption over a slide, a graphic at the wrong
moment) show up only then, and every correction pays for another full render.

## Goal

After the deterministic first pass, the creator sees a quick, low-effort draft within minutes, reacts to it ("keep
this", "drop that", "the card is too early"), and signs off stage by stage. The expensive final render runs only once
the cut, the look and the packaging are approved.

## Design points

1. **Draft tier.** `rushes draft <take>` (or `rushes run --tier draft`) renders a proxy (480p or 720p, fast
   encoder preset) with fast engines only: no heavy matting, no bokeh, no skin, graphics as flat placeholder boxes with
   their text, captions burned in at final positions. Target: minutes, not hours, on CPU. The draft never writes into
   `out/`; it goes to `work/draft/` and is never uploaded.
2. **Review artifact.** Next to the draft video, a review pack (`work/draft/review.json` plus a readable summary): the
   EDL (pieces with source and output times), chapters, caption cues, overlays and graphics cues, each with a stable
   decision id (`cut:12`, `chapter:3`, `caption:41`, `graphic:link-card:2`). Ids survive re-runs when the decision is
   unchanged, so feedback can reference them.
3. **Structured feedback.** A feedback file (`<take>/feedback.json`, versioned schema) holds per-decision
   `approve` / `reject` / `change` entries, notes at output timestamps, and free text. Rushes maps the structured parts
   to edits-file and profile changes deterministically; free text goes to the agent driving Rushes (or the LLM port,
   which only proposes ids and changes; validators decide, ADR 0002). Every applied change is listed back with the id it
   came from.
4. **Deterministic, partial re-runs.** Applying feedback re-runs only the affected stages through the existing cache
   (stage fingerprints, the per-piece range cache): a changed cut re-runs cut and downstream; a moved card re-runs
   graphics and compose only.
5. **Staged sign-off gates.** Three sign-offs in order: **cut** (pieces, chapters), **look** (picture layer on a short
   sample of real pieces at full quality: matte, bokeh, skin, grade), **package** (captions, graphics, thumbnails,
   title/description drafts). Each sign-off is recorded with the fingerprint it approved; the final render refuses to
   start until all three are signed for the current fingerprints (or `--no-signoff`). A later change invalidates only
   the sign-offs it touches.
6. **CLI and agents first.** Every step works from the CLI with `--json` envelopes (`rushes draft`, `rushes feedback
   apply`, `rushes signoff <cut|look|package>`), so an agent can run the loop. An optional local web review page
   (`rushes review --serve`, bound to 127.0.0.1, no network calls) plays the draft with the decision list beside it and
   writes `feedback.json`.

## Open questions (settle when the v0.3 task plan is written)

- Draft resolution and engine set per profile, or one global draft tier.
- Whether the "look" sign-off uses a fixed sample (first N seconds of each camera) or pieces the creator picks.
- How the web review page records timestamped notes without a heavy frontend dependency (licence rules apply).
