# Architecture decision records

One file per decision that is hard to reverse, surprising without context, and the result of a real trade-off (the
three-part test from the domain-modeling skill). Format: Status, Date, Context, Decision, Alternatives considered,
Consequences (documentation-and-adrs skill). Numbering is sequential (`NNNN-slug.md`). Records are append-only: when a
decision changes, write a new ADR that supersedes the old one and mark the old one `Superseded by NNNN`; never delete
or rewrite one.

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-one-profile-per-format.md) | One profile file per format, layered, schema in code, versioned | Accepted |
| [0002](0002-deterministic-first-models-propose.md) | Deterministic first: models only propose, code validates, local model first | Accepted |
| [0003](0003-licence-tiers-and-out-of-process-plugins.md) | Apache-2.0 core; copyleft and non-commercial only as out-of-process plugins | Accepted |
| [0004](0004-engine-ports-and-plugin-protocol.md) | Engines behind one port per stage family; JSON-over-stdio plugin protocol | Proposed |
| [0005](0005-cache-keys-and-range-cache.md) | Cache keys include engine fingerprints; heavy picture work cached per piece | Proposed |
| [0006](0006-words-before-pixels-mezzanine-captions-last.md) | Edit on words first; picture work only on kept pieces; mezzanine; captions last | Proposed |
| [0007](0007-gate-the-master-before-derivatives.md) | Gate the master before any derivative; gates are code | Accepted |
| [0008](0008-hyperframes-for-graphics-and-thumbnails.md) | HyperFrames renders graphics and thumbnails, pinned, local, telemetry off | Proposed |
| [0009](0009-person-matting-and-layered-bokeh.md) | Permissive matte by default, SAM 3 + MatAnyone 2 as plugin, clean-plate bokeh | Proposed |
| [0010](0010-thumbnails-real-frames-templates-scorecard.md) | Thumbnails from real frames, HTML templates and a feed-size scorecard | Proposed |
| [0011](0011-hardware-auto-per-stage-cpu-baseline.md) | Hardware picked per stage with a live probe; CPU is the tested baseline | Accepted |
| [0012](0012-versioned-cli-json-contract.md) | A versioned CLI JSON contract with stability tiers and fixed exit codes | Proposed |
| [0013](0013-publishing-private-readback-idempotent.md) | Publishing: separate command, private by default, read-back, idempotent ledger | Accepted |
| [0014](0014-python-tooling.md) | Keep hatchling; add uv dependency groups, ty, prek; ruff stays | Proposed |
| [0015](0015-component-registry-and-nightly-bumps.md) | One component registry; nightly bump PRs gated on golden takes, with a cooldown | Accepted |
| [0016](0016-no-personal-data-in-the-repository.md) | Nothing personal in the repository; private use lives in a separate overlay | Accepted |
| [0017](0017-sound-design-after-the-picture.md) | Music and ambience beds in the audio stage; SFX in a post-graphics `sfx` pass | Proposed |
| [0018](0018-reproducible-examples-and-showcase.md) | Examples fetched by hash, compared by tolerance; `rushes showcase` built from stage outputs | Proposed |
| [0019](0019-web-ui-svelte-web-first.md) | The UI is a Svelte 5 web app served by `rushes serve`; web first, a desktop shell later | Proposed |
| [0020](0020-stage-graph-and-placement.md) | Stage graph from declared data dependencies; a DAG scheduler places stages on lanes | Proposed |
| [0021](0021-presenter-appearances-layout-stage.md) | Presenter appearances: a `layout` stage solves face spans on whole sentences | Proposed |

"Accepted" records what v0.1 already does. "Proposed" becomes "Accepted" when the maintainer approves
[DESIGN.md](../DESIGN.md).
