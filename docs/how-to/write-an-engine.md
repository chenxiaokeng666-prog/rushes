# Write an engine

An **engine** is one way of doing a stage's heavy step: a matte model, a face detector, a depth model, a card
renderer. Stages never call a model directly; they ask their **port** (`ctx.engines.select("matte")`) and get the
engine the profile chose, on the best backend that passes its probe, with CPU last. This page shows the two ways to
add one: in process (permissive licences, contributed to Rushes) and out of process (any licence and any language,
opted in per profile). Background: ADR 0003 (licences), ADR 0004 (ports), DESIGN 8.6 (the subprocess protocol).

## The contract every engine meets

- A **manifest**: `id` (`<family>/<name>`), `family`, `version`, `licence` (SPDX), `isolation`, `backends` (best
  first, ending with `cpu`), `params_schema` (JSON Schema of its `<family>.params` keys, each with a default),
  `weights`, `unit` (`whole`, or `range` for engines that process frame ranges and can be range-cached),
  `overlap_s`, `mem_gb` (peak per worker, so the scheduler can size parallelism).
- **probe(backend) -> bool**: cheap, never raises, `False` for a backend it does not list, `True` for `cpu`.
- **run(req, ctx) -> res**: deterministic on CPU (same request, same result); scratch files only under `ctx.scratch`;
  failures as `EngineError(kind)`: `unavailable` and `oom` move the run to the next backend and are recorded,
  `bad_input`, `failed` and `protocol` fail the stage.
- `rushes.engines.testing.engine_contract(engine, sample_req)` checks all of that on CPU without weights. Every
  engine's test calls it.

## In process: one decorated function

For a permissive engine (MIT, BSD, Apache-2.0 ... code **and** weights) that ships with Rushes. The port refuses an
in-process engine with any other licence.

```python
# src/rushes/engines/matte_mymodel.py
from .matte import MATTE, MatteReq, MatteRes, run_matte
from .ports import EngineCtx, EngineError


@MATTE.engine(
    "matte/mymodel",
    licence="Apache-2.0",
    backends=("cuda", "cpu"),
    params={"threshold": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.5, "description": "..."}},
    unit="range",          # pieces are cached and served per frame range
    overlap_s=0.5,         # context frames either side, trimmed off after the run
    mem_gb=2.0,
)
def mymodel(req: MatteReq, ctx: EngineCtx) -> MatteRes:
    session = load_session(ctx.backend)              # raise EngineError("unavailable", ...) if the provider is missing
    infer = lambda rgb: session.alpha(rgb) > ctx.params["threshold"]
    return run_matte(req, ctx, infer, work_width=1024)  # decode, infer, upsample, temporal filter, encode


@mymodel.prober
def _probe(backend: str) -> bool:
    return backend == "cpu" or cuda_provider_present()
```

- `version` defaults to a hash of the function's source, so editing the engine re-keys every cache entry it made.
- Hardware-dependent choices (`model = "auto"`) go in a **resolver**: `@mymodel.resolver def _resolve(params, backend)
  -> (params, why)`. Rushes calls it once per backend per run; the cache key holds the concrete value and the stage
  record says what was chosen and why.
- Add the module to `CORE_MODULES` in `rushes/engines/__init__.py`, the model to `components/registry.yaml` (licence,
  size, sha256, source) so `rushes models fetch` can get it, regenerate the profile schema and reference
  (`rushes profile schema > src/rushes/data/schema/profile.schema.json`,
  `rushes profile schema --markdown > docs/profile-reference.md`), and add a test that calls `engine_contract`.

## Out of process: an executable that speaks JSON lines

For anything else: a non-commercial or GPL model, another language, another Python environment. Rushes starts the
executable once per request, writes one JSON line to its stdin, closes stdin and reads lines from stdout until the
result. Install it on `PATH` as `rushes-engine-<name>`; it runs only when a profile names it in `plugins.allow`.

```python
#!/usr/bin/env python3
# rushes-engine-mymatte: a matte plugin, stdlib only
import json, sys

def say(obj):
    sys.stdout.write(json.dumps(obj) + "\n"); sys.stdout.flush()

msg = json.loads(sys.stdin.readline())               # {"rushes_engine": 1, "op": ..., ...}
if msg["op"] == "manifest":
    say({"ok": True, "manifest": {
        "id": "matte/mymatte", "family": "matte", "version": "1.0", "licence": "CC-BY-NC-4.0",
        "backends": ["cuda", "cpu"], "mem_gb": 6,
        "params_schema": {"type": "object", "properties": {"max_size": {"type": "integer", "default": 1080}}}}})
elif msg["op"] == "probe":
    say({"ok": True, "available": msg["backend"] == "cpu" or have_cuda()})
elif msg["op"] == "run":
    req = msg["req"]                                 # rush, f0, f1, fps ... and out_dir (the scratch folder)
    say({"progress": 0.5})                           # optional; at least one line every idle_timeout_s (600 s)
    alpha = make_alpha(req, msg["params"], msg["backend"], out_dir=req["out_dir"])
    say({"ok": True, "res": {"alpha": alpha, "frames": req["f1"] - req["f0"]}})
```

```toml
# the profile that opts in
[plugins]
allow = ["matte/mymatte"]

[matte]
engine = "matte/mymatte"
```

Failures are `{"ok": false, "error": {"kind": "unavailable" | "oom" | "bad_input" | "failed", "message": "..."}}`.
A line that is not a JSON object, or an exit without a result, is a `protocol` error. 

**Results:** when the family has a typed result (the matte port's `MatteRes`), the plugin's `res` is turned into it:
`{"alpha": "<a file in out_dir>", "frames": n}` becomes a `MatteRes`; a missing field, a field the result type does
not have (typed results reject unknown fields: no extras for debugging, log them to stderr instead) and a path outside
the job folder are `protocol` errors, and a `unit = "range"` plugin is cached per frame range like a built-in engine. A manifest may carry `terms`
(the licence in plain words): Rushes logs a one-line licence banner whenever it loads the plugin, prints the terms
in full on stderr itself the first time it loads that plugin on a machine (a marker in its user cache, written even when stderr goes nowhere;
the plugin's own stderr is captured, so a notice printed there is never seen), and copies them into `qa.json`. A matte plugin
that declares `first_frame_mask: true` gets `seed_mask` filled in by Rushes (its `seed` param: `auto` mattes the
range's first frame with the best built-in engine at its own defaults, `mask` takes `seed_mask`, a file inside the
take folder). The range cache keys what the seed is made from (the mask file's content, or the seed engine's id and
fingerprint) through the port's `key` hook, so editing the mask or installing a better seed engine re-runs the range. The
plugin gets a scrubbed environment (PATH, HOME, locale and GPU variables, its own `RUSHES_ENGINE_<NAME>_*` settings,
and on Windows what a program needs to start), and bulk data travels as files in `out_dir`. A profile that names an
installed plugin without `plugins.allow` gets `licence_blocked` (the plugin is not started). Examples:
`tests/fixtures/rushes-engine-echo` (every protocol case) and the MatAnyone 2 plugin in `plugins/rushes-matanyone2/`
(a real matte engine, non-commercial model).

## Check it

```bash
rushes doctor                                    # the per-stage plan shows your engine and its backends
rushes profile validate my-show                  # your params against the engine's schema
rushes bench matte --clip clip.mp4 --engines matte/mymatte matte/birefnet   # speed, memory, stability, halo
```

For a matte engine, the [matting benchmark](../explanation/matting-benchmark.md) page explains the measurements; the
`matte_stability` gate in qa holds every engine to the same limit.
