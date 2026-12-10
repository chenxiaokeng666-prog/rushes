# 0007: Gate the master before any derivative; gates are code with thresholds in the profile

## Status
Accepted (v0.1). Amended by [0020](0020-stage-graph-and-placement.md): derivatives are prepared before the gate and
released only by it.

## Date
2026-12-09

## Context
A short or thumbnail made from a master that later fails review is wasted work and, worse, may be published. Review
comments that are not encoded as checks recur.

## Decision
- The gate **Layer** (`qa`) runs on the finished **Master**. Any failed **Gate** stops the **Run**; derived stages
  (package, thumbnails, shorts) never run on a failed **Master**, and `rushes publish` refuses a **Run** whose
  `out/qa.json` is not `"pass": true` (the publisher re-checks the master's hash against the gated one).
- Every **Gate** is deterministic code with a measured value, a threshold (from the **Profile** or a **Platform spec**)
  and a pass/fail. `qa.warn_only` downgrades named gates to warnings; that choice is recorded in `qa.json`.
- **Derivatives** have their own gates (short duration and safe zones, thumbnail **Scorecard**), checked before they are
  written to `out/`.
- Recurring human review findings become new gates (deterministic-first, ADR 0002).

## Alternatives considered
- **Gate at the end of everything**: simpler ordering, but wastes derived work and invites publishing a partial set.
  Rejected.
- **Model-based review of the master** (a vision model watches it): costly and unrepeatable. Rejected for core; an
  agent may still review contact sheets and filmstrips.

## Consequences
- The gate set is part of the product and grows each release; each gate has a unit test with a synthetic failing input.
