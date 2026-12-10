# Rushes v0.2 to v1.0 implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: use subagent-driven-development (recommended) or executing-plans to
> implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking. Commit locally with the
> repository's configured identity and no AI trailers of any kind; never push, open PRs or publish unless the
> maintainer asks.

**Goal:** take Rushes from a working v0.1 (CPU, simple picture) to a launched v1.0 with professional picture quality,
four more formats, a publishing and analytics loop, and an open-source release.

**Architecture:** foundations first (engine ports, engine-aware cache, frame-exact timeline, mezzanine render path,
versioned JSON contract), then picture features behind the ports, then formats, then the feedback loop, then launch.
See [DESIGN.md](DESIGN.md) sections 8-10 and ADRs 0004-0006.

**Tech stack:** Python 3.11+, hatchling, uv, ruff, ty, pytest + Hypothesis, FFmpeg (external program), ONNX Runtime,
MediaPipe, numpy/scipy/OpenCV, Node 22.19+ with a pinned HyperFrames (optional), Playwright (optional).

**Spec:** [DESIGN.md](DESIGN.md), [GLOSSARY.md](GLOSSARY.md), [adr/](adr/README.md).

## Global constraints

- Core dependencies permissive only (MIT/BSD/Apache/ISC/Unlicense/CC0/HPND/OFL); GPL/LGPL only as external programs;
  NC, AGPL, source-available and unlicensed parts only as out-of-process plugins, opt-in via `plugins.allow` (ADR 0003).
- Every stage works with `[llm] provider = "none"`; models only propose ids; validators decide (ADR 0002).
- `rushes run` makes no network call except a configured LLM endpoint; no telemetry; HyperFrames always runs with
  `HYPERFRAMES_NO_TELEMETRY=1 DO_NOT_TRACK=1` from a pinned install, never `npx <pkg>@latest` (ADR 0008).
- Never generate, restore, relight or upscale a face (ADR 0010).
- Uploads: privacy always sent, default `private`, read back; `public` needs `--confirm-public` (ADR 0013).
- No personal data, names, hostnames, absolute home paths, secrets or tracking links in the repository;
  `scripts/scrub_check.sh` passes before every commit (ADR 0016). Ported constants tuned to one person become profile
  keys with neutral defaults or are computed relative to the take.
- Media in the repository: CC0 or public domain with a MANIFEST.md; large media as release assets, not in git.
- A new profile key goes in `src/rushes/schema.py` and `src/rushes/data/profiles/base.toml`, then regenerate
  `src/rushes/data/schema/profile.schema.json` and `docs/profile-reference.md` (sync tests enforce it).
- A stage declares every profile key it reads in `@stage(reads=...)`.
- Video correctness (video-use rules): captions burned last; per-segment extract then lossless concat; 30 ms fades at
  every cut; overlays PTS-shifted; captions in output time; never cut inside a word.
- Memory: each stage peak RSS <= `hardware.max_memory_gb` (default 60 % of RAM).
- CI time: the full PR test suite <= 6 minutes on a 4-vCPU runner; the sample take end to end <= 120 s.

## Review focus

Inputs and failure modes the spec implies that are most likely to bite a user; each has a test in the task named.

1. **Variable-frame-rate phone footage** should be conformed to constant frame rate with a warning, and piece frame
   maths must still sum exactly (test in F4 `test_vfr_source_conformed_and_frames_sum`).
2. **A take with no face visible** (screen-only, or the camera points away): matte, skin, bokeh, camoverlay and
   thumbnails must skip with a recorded reason, not fail or produce an empty subject (V2 `test_matte_skips_pieces_without_face`,
   V11 `test_thumbnails_without_face_use_text_layout`).
3. **A take shorter than the fades and minimum pieces** (under 3 s of speech): cut must produce a valid one-piece EDL
   and audio fades must shrink to a third of the piece (F4 `test_tiny_pieces_fade_clamped`).
4. **Re-running after editing one sentence in edits.json**: only the cut and downstream stages re-run, and the matte
   range cache serves every unchanged piece (F7 `test_edit_one_sentence_reuses_matte_ranges`).
5. **A GPU backend that is listed but fails at run time** (driver mismatch): the stage must retry on the next backend,
   finish on CPU, and record the fallback (F2 `test_backend_failure_falls_back_to_cpu_and_records`).

## How every task is executed

Each task below lists its files, its interfaces (what earlier tasks produce and later tasks consume), its tests with the
assertions that matter, and its steps. Steps are always this cycle, one checkable action each:

1. Write the failing tests named in the task.
2. Run them: `uv run pytest <test path> -q`, expect FAIL for the stated reason (missing name, wrong value), not an
   import error elsewhere.
3. Implement the named signatures, nothing more.
4. Run the task's tests: expect PASS. Then the whole suite: `uv run pytest -q` (expect 0 failures),
   `uv run ruff check src tests`, `uv run ruff format --check src tests`, `scripts/scrub_check.sh` (expect
   `scrub check passed`).
5. Regenerate generated files if the task touched the schema or the contract, append one CHANGELOG line under
   `[Unreleased]`, commit with the message given.

A task is done only when the PR description (or the commit body, for local work) contains the pasted output of step 4.
Until task F0 lands, use `.venv/bin/pytest` and `.venv/bin/ruff` instead of `uv run`.

---

## Milestone v0.2: foundations and visual quality

**Definition of done for v0.2**

- All F and V tasks merged; the full suite green on Linux CI for Python 3.11 and the newest supported version.
- The CC0 sample take runs end to end on CPU with `talking-head` (bokeh off) in <= 120 s on CI and passes every gate.
- The benchmark clip (public domain, one person at a desk, 30-60 s) runs through `talking-head` with
  `bokeh.enabled = true`, `skin.enabled = true`, a lower third and a link card, on CPU and on at least one GPU family;
  `out/qa.json` passes, including matte stability (<= 1.0 % pixels crossing 0.5 per frame on static shots) and halo
  gates.
- A matte comparison report (`docs/explanation/matting-benchmark.md`) lists mediapipe, birefnet and (if installed)
  matanyone2 on the benchmark clip: stability, halo score, fps and peak memory per backend.
- The screen-tutorial sample (synthetic screen + camera) produces a rounded camera overlay that never covers captions or
  graphics, and thumbnails whose scorecards pass.
- `rushes --json` outputs use the v1 envelope; `rushes contract --json` exists and docs reference it.
- README, ROADMAP, CHANGELOG, stage pages and the profile reference updated; scrub check passes; no new dependency
  outside the licence rules.

### Track F: foundations (do first, in order F0 -> F4; F5-F12 may run in parallel after F4)

#### Task F0: tooling (dependency groups, Hypothesis, format, ty, prek, CI hardening)

**Files:** modify `pyproject.toml`, `.github/workflows/ci.yml`, `.github/workflows/deps-nightly.yml`,
`CONTRIBUTING.md`, `AGENTS.md`; create `.editorconfig`, `.github/dependabot.yml`, `prek.toml` (or
`.pre-commit-config.yaml`, which prek reads).

**Interfaces:** produces the commands every later task uses: `uv sync --group dev`, `uv run pytest -q`,
`uv run ruff format --check src tests`, `uv run ty check src` (non-blocking).

- [ ] Write `tests/test_tooling.py::test_dev_group_has_hypothesis`: parse `pyproject.toml` with `tomllib`; assert
      `"hypothesis"` is in a `[dependency-groups] dev` entry and `dev` is absent from `[project.optional-dependencies]`.
- [ ] Write `tests/test_tooling.py::test_workflow_actions_pinned_to_sha`: for every `uses:` line in
      `.github/workflows/*.yml`, assert the ref after `@` matches `^[0-9a-f]{40}$`; assert each workflow has a
      top-level `permissions:` key.
- [ ] Run them: expect 2 FAIL.
- [ ] Move dev tools to `[dependency-groups] dev = ["pytest>=8", "ruff>=0.6", "hypothesis>=6.100", "ty"]`; run
      `uv run ruff format src tests` once (a separate commit "style: ruff format" so review diffs stay readable); pin
      actions to SHAs (`gh api repos/<owner>/<repo>/git/ref/tags/<tag>` or the release page), `permissions: {}` at the top
      and per-job grants; add `ty check src` as `continue-on-error: true`; add Dependabot for `pip` and
      `github-actions` with `cooldown: {default-days: 7}`; `.editorconfig` (utf-8, lf, 4 spaces py, 2 yaml/toml);
      prek hooks: ruff, ruff-format, `scripts/scrub_check.sh`, `rushes profile schema` sync check.
- [ ] Run the tests and the suite: PASS. Run the open-sourcing readiness check (trailofbits/skills `open-sourcing/scripts/check_readiness.sh`):
      `.editorconfig` and automated dependency updates now checked.
- [ ] Commit: `build: dependency groups, hypothesis, ruff format, ty, prek, pinned CI actions`.

#### Task F1: versioned JSON envelope, error kinds, exit codes, `rushes contract`

**Files:** create `src/rushes/contract.py`, `tests/test_contract.py`; modify `src/rushes/cli.py`,
`src/rushes/pipeline.py` (`StageFailed` gains `kind` and `fix`), `skills/rushes/SKILL.md`, `docs/agents.md`.

**Interfaces (produces):**

```python
ERROR_KINDS: frozenset[str]  # usage, profile_invalid, missing_tool, stage_failed, gate_failed, engine_unavailable,
                             # licence_blocked, publish_refused, locked, internal
EXIT: dict[str, int]         # ok 0, stage_failed 1, gate_failed 1, usage 2, profile_invalid 2, outdated 3,
                             # publish_refused 4, locked 5, missing_tool 127, interrupted 130
class RushesError(Exception):
    def __init__(self, kind: str, message: str, *, fix: str = "", stage: str | None = None, file: str | None = None): ...
def envelope(command: str, ok: bool, data: dict, error: RushesError | None = None, warnings: list[str] | None = None) -> dict
def emit(env: dict) -> int          # prints JSON to stdout, returns the exit code
def contract() -> dict              # {"rushes_json": 1, "version": __version__, "commands": {...argparse-derived...}}
```

`StageFailed(message, kind="stage_failed", fix="")` subclasses `RushesError`.

**Tests:**

```python
def test_envelope_shape():
    env = envelope("run", True, {"stages": {}})
    assert env["rushes_json"] == 1 and env["command"] == "run" and env["ok"] is True
    assert env["error"] is None and env["warnings"] == []

def test_unknown_error_kind_rejected():
    with pytest.raises(ValueError):
        RushesError("oops", "x")

def test_cli_profile_invalid_exit_2(tmp_path, capsys): ...   # bad --set -> exit 2, error.kind == "profile_invalid"
def test_run_json_failed_stage_has_fix(sample_take, tmp_path): ...  # a forced scan hit -> exit 1, error.fix non-empty
def test_contract_lists_every_subcommand(): ...                # every argparse subparser appears with its flags
def test_logs_go_to_stderr_only(sample_take, tmp_path, capfd): ...  # stdout parses as exactly one JSON object
```

- [ ] Steps as in "How every task is executed". Commit: `feat(cli): versioned JSON envelope, error kinds, exit codes, contract`.

#### Task F2: engine ports, manifest, adapters, licence gate, backend fallback

**Files:** create `src/rushes/engines/__init__.py`, `ports.py`, `select.py`, `subprocess_adapter.py`, `testing.py`;
`tests/test_engines.py`; `tests/fixtures/rushes-engine-echo` (a tiny Python script speaking the protocol); modify
`src/rushes/pipeline.py` (`Ctx.engines`), `src/rushes/schema.py` (`plugins.allow`), `base.toml`.

**Interfaces (produces):**

```python
@dataclass(frozen=True)
class Manifest:
    id: str; family: str; version: str; licence: str
    isolation: Literal["inproc", "subprocess"]
    backends: tuple[str, ...]
    params_schema: dict
    weights: tuple[str, ...] = ()
    unit: Literal["whole", "range"] = "whole"
    overlap_s: float = 0.0
    mem_gb: float = 1.0

class EngineError(RushesError): ...        # kind in {"unavailable", "oom", "bad_input", "failed", "protocol"}
@dataclass
class EngineCtx: backend: str; scratch: Path; params: dict; log: Callable[[str], None]

class Port(Generic[Req, Res]):
    family: str
    def engine(self, id: str, *, licence: str, backends: tuple[str, ...], params: dict, unit: str = "whole",
               overlap_s: float = 0.0, weights: tuple[str, ...] = (), mem_gb: float = 1.0) -> Callable: ...
    def register(self, engine: "Engine") -> None: ...
    def engines(self) -> dict[str, "Engine"]: ...

class BoundEngine:
    manifest: Manifest; backend: str
    def fingerprint(self) -> str                       # sha of manifest id+version+weights hashes+backend class
    def run(self, req: Req, ctx: "Ctx") -> Res        # applies fallback on unavailable/oom, records in state
def select(family: str, ctx: "Ctx") -> BoundEngine    # profile <family>.engine, licence gate, backend probe
PERMISSIVE: frozenset[str]                             # SPDX ids allowed in process
def engine_contract(engine, sample_req) -> None       # rushes.engines.testing
```

**Tests:**

```python
def test_nonpermissive_inproc_engine_refused():
    with pytest.raises(EngineError) as e:
        PORT.engine("x/nc", licence="CC-BY-NC-4.0", backends=("cpu",), params={})(lambda r, c: r)
    assert e.value.kind == "failed" and "subprocess" in e.value.message

def test_plugin_requires_allow(ctx_factory):              # subprocess engine not in plugins.allow -> licence_blocked
def test_backend_failure_falls_back_to_cpu_and_records(ctx_factory):
    # fake engine raises EngineError("unavailable") on "cuda", succeeds on "cpu"
    res = select("fake", ctx).run(req, ctx)
    assert res.ok and ctx.state["stages"]["fake"]["fallbacks"] == [{"from": "cuda", "to": "cpu", "kind": "unavailable"}]
def test_subprocess_engine_roundtrip(tmp_path):           # fixtures/rushes-engine-echo: manifest, probe, run, progress
def test_subprocess_protocol_garbage_is_protocol_error(tmp_path)
def test_engine_params_merged_into_profile_schema()       # <family>.params.<key> validates and appears in schema JSON
def test_fake_engines_pass_contract()                     # engine_contract for every built-in fake
```

- [ ] Steps as standard. Commit: `feat(engines): ports, manifests, subprocess protocol, licence gate, backend fallback`.

#### Task F3: cache keys v2, full rush hashing, atomic writes, run lock

**Files:** create `src/rushes/cache.py`, `tests/test_cache.py`; modify `src/rushes/pipeline.py`
(`cache_key`, `run_stage`, `run`), `src/rushes/util.py` (`jsave` atomic).

**Interfaces:**

```python
def code_fingerprint(module: str) -> str          # sha of the module and every rushes.* module it imports (transitively)
def rush_hash(path: Path, memo: Path) -> str      # blake2b-256 of the file, memoised by (path, size, mtime_ns, inode)
def stage_key(name: str, version: int, module: str, engine_fp: str | None, tool_fp: str | None,
              profile_subset: dict, input_fps: list[str]) -> str
@contextmanager
def atomic_write(path: Path) -> Iterator[Path]     # yields a temp path in the same folder; renames on success
class RunLock:                                     # context manager on <outdir>/.lock; raises RushesError("locked")
    def __init__(self, outdir: Path): ...
```

**Tests (Hypothesis where marked):**

```python
@given(st.dictionaries(keys, values))                              # property 7
def test_stage_key_stable_under_dict_order(subset): ...
@given(subset_and_key_and_new_value())
def test_stage_key_changes_when_declared_key_changes(...): ...
def test_undeclared_key_does_not_change_key(ctx_factory): ...
def test_imported_helper_change_changes_key(tmp_path, monkeypatch): ...   # edit a module the stage imports
def test_same_size_midfile_change_detected(tmp_path): ...                 # v0.1 head/tail hash would miss it
def test_rush_hash_memo_hit_skips_read(tmp_path, monkeypatch): ...
def test_crash_mid_write_leaves_no_output(tmp_path): ...
def test_second_run_on_same_folder_is_locked(sample_take, tmp_path): ...  # exit 5, kind "locked"
```

- [ ] Steps as standard. Commit: `feat(cache): engine-aware keys, full rush hashes, atomic writes, run lock`.

#### Task F4: timeline module (frame-exact pieces, time mapping, word inclusion)

**Files:** create `src/rushes/timeline.py`, `tests/test_timeline.py`; modify `src/rushes/stages/cut.py`
(`build_edl` writes `f0`, `f1`, `rush`; uses `timeline`), `stages/captions.py` (`output_words` delegates to
`words_in_pieces`), `stages/audio.py` (`_words_out` uses it; fades `min(fade, d/3)` kept), `stages/ingest.py` (VFR
detection and CFR conform flag), `src/rushes/data/schema/artifacts/edl.json`.

**Interfaces:**

```python
@dataclass(frozen=True)
class Piece: rush: str; src0: float; src1: float; out0: float; out1: float; f0: int; f1: int
def frame_pieces(spans: list[tuple[float, float]], fps: float, rush: str = "primary") -> list[Piece]
    # out0 cumulative; f0 = round(out0*fps); f1 = round(out1*fps); frames(p) = f1 - f0
def to_output(pieces: list[Piece], t_take: float) -> float | None
def to_take(pieces: list[Piece], t_out: float) -> float | None
def words_in_pieces(words: list[dict], pieces: list[Piece], min_share: float = 0.5) -> list[list]  # [[t0_out, t1_out, w]]
```

**Tests:**

```python
@given(pieces_strategy(), st.sampled_from([23.976, 24, 25, 29.97, 30, 50, 59.94, 60]))   # property 1
def test_frames_sum_to_runtime(spans, fps):
    ps = frame_pieces(spans, fps)
    assert sum(p.f1 - p.f0 for p in ps) == round(ps[-1].out1 * fps)
    assert all(p.f0 == round(p.out0 * fps) for p in ps)

@given(pieces_strategy(), st.floats(0, 1))                                                 # property 2
def test_take_output_roundtrip(spans, u): ...      # a time inside a piece maps out and back within 0.5/fps

@given(words_and_pieces())                                                                 # property 3
def test_caption_words_are_majority_inside(words, ps):
    for t0, t1, w in words_in_pieces(words, ps): assert t1 > t0 and 0 <= t0 and t1 <= ps[-1].out1

def test_straddling_word_kept_when_mostly_inside(): ...   # v0.1 dropped it
def test_removed_word_never_in_captions(): ...            # 40 % inside -> excluded
def test_tiny_pieces_fade_clamped(): ...                  # Review focus 3
def test_vfr_source_conformed_and_frames_sum(tmp_path): ...  # Review focus 1, lavfi VFR source
```

- [ ] Steps as standard. Commit: `feat(timeline): frame-exact pieces, time mapping, majority word inclusion`.

#### Task F5: artifact schemas and validation

**Files:** create `src/rushes/data/schema/artifacts/*.json` (ingest, words, sentences, flags, plan, edl, scan, audio,
captions, qa, meta, thumbnails, shorts, state, edits, overlays, analysis, redact), `src/rushes/artifacts.py`,
`tests/test_artifacts.py`; modify every stage's `jsave` call to include `"schema"`.

**Interfaces:** `def write_artifact(path: Path, name: str, data: dict) -> None` (adds `schema`, validates when
`RUSHES_VALIDATE_ARTIFACTS=1`, atomic); `def read_artifact(path: Path, name: str) -> dict` (validates, migrates
older versions).

**Tests:** `test_every_golden_take_artifact_validates(sample_take, tmp_path)` (run e2e with validation on; every JSON in
work/ and out/ has a known `schema` and validates); `test_edits_v1_file_still_accepted()`.

- [ ] Steps as standard. Commit: `feat(artifacts): versioned JSON schemas for every decision and deliverable`.

#### Task F6: range cache and `rushes cache gc`

**Files:** create `src/rushes/range_cache.py`, `tests/test_range_cache.py`; modify `src/rushes/engines/select.py`
(`BoundEngine.run` consults the range cache for `unit="range"` engines, padding requests by `overlap_s` and trimming
results), `src/rushes/cli.py` (`cache gc`, `cache info`).

**Interfaces:** `class RangeCache: def __init__(self, root: Path, max_gb: float); def key(self, rush_hash: str, f0: int,
f1: int, engine_fp: str, params: dict) -> str; def get(self, key: str) -> Path | None; def put(self, key: str, src: Path)
-> Path; def gc(self, max_gb: float | None = None) -> int` (bytes freed, least-recently-used first).

**Tests:** `test_edit_one_sentence_reuses_matte_ranges` (Review focus 4: fake range engine counts calls; change one
sentence in edits.json; only the new piece's range runs); `test_overlap_padding_trimmed_exactly` (fake engine returns
frame indices; result frames equal `f1 - f0`); `test_gc_removes_lru_until_under_cap`.

- [ ] Steps as standard. Commit: `feat(cache): per-piece range cache for heavy engines, cache gc`.

#### Task F7: mezzanine render path (windows, overlays, captions last)

**Files:** create `src/rushes/render/__init__.py`, `windows.py`, `compose.py`; move v0.1 `stages/render.py` logic to
`render/fastpath.py`; `tests/test_render_windows.py`; modify `stages/render.py` (chooses fast path when no
mezzanine-producing stage is enabled), `schema.py` (`render.mezzanine`, `render.keep_mezzanine`).

**Interfaces:**

```python
@dataclass(frozen=True)
class Window: out0: float; out1: float; f0: int; f1: int; overlays: tuple[str, ...]
def split_windows(runtime: float, fps: float, overlays: list[dict]) -> list[Window]   # cut where the active set changes
def compose_window(w: Window, sources: "WindowSources", ass: Path | None, enc: "EncoderChoice", dst: Path) -> None
def concat_windows(parts: list[tuple[Path, int]], fps: float, dst: Path) -> None          # FFV1 parts, explicit durations
def encode_delivery(src: Path, audio: Path, enc: "EncoderChoice", dst: Path) -> None     # the single lossy encode
```

**Tests:**

```python
@given(overlay_lists())
def test_windows_partition_runtime(overlays): ...   # contiguous, non-overlapping, cover [0, runtime], frames sum exact
def test_overlay_shifted_to_window_start(tmp_path): ...   # lavfi counter overlay: first frame shows its frame 0
def test_captions_drawn_over_overlays(tmp_path): ...      # caption pixels visible inside an opaque overlay box
def test_fast_path_unchanged_for_v01_profiles(sample_take, tmp_path): ...  # e2e still passes, master frame count exact
def test_no_double_encode_generation(tmp_path): ...       # mezzanine and window parts FFV1 -> exactly one lossy encode
def test_mezzanine_written_by_last_pixel_stage(ctx_factory): ...  # skin only -> skin writes; skin + bokeh -> bokeh writes
def test_failed_gate_keeps_master_and_publish_refuses(sample_take, tmp_path): ...  # exit 1, kind gate_failed
```

- [ ] Steps as standard. Commit: `feat(render): mezzanine path with overlay windows, captions last, exact concat`.

#### Task F8: memory-aware workers and backend probes

**Files:** modify `src/rushes/hardware.py` (`max_memory_gb`, `workers_for(manifest, caps)`, ONNX session options with
the CPU arena disabled), `schema.py` (`hardware.max_memory_gb`), `cli.py` (`doctor` per-stage plan with warnings);
`tests/test_hardware.py`.

**Interfaces:** `def workers_for(mem_gb: float, max_memory_gb: float, cpu_count: int) -> int` (clamped to [1, cpu_count]);
`def ort_session(model: Path, providers: list[str]) -> "onnxruntime.InferenceSession"`; `def stage_plan(profile, caps)
-> dict[str, dict]` (engine, backend, warnings).

**Tests:** `test_workers_never_zero_and_bounded` (property); `test_doctor_warns_cpu_birefnet` (`stage_plan` for a CPU-only
caps dict includes a warning naming the matte stage).

- [ ] Steps as standard. Commit: `feat(hardware): memory-aware workers, per-stage plan with warnings`.

#### Task F9: model fetch with hashes

**Files:** create `src/rushes/models.py`, `tests/test_models.py`; modify `components/registry.yaml` (model entries gain
`files: [{url, sha256, size}]`), `cli.py` (`models list|fetch|path`).

**Interfaces:** `def model_path(id: str) -> Path` (raises `RushesError("missing_tool", fix="rushes models fetch <id>")`);
`def fetch(id: str, *, accept_licence: bool = False) -> Path` (refuses plugin-tier models without `accept_licence`;
verifies sha256; atomic).

**Tests:** `test_fetch_verifies_hash` (local HTTP server fixture on 127.0.0.1 serving a file with a wrong hash -> error,
nothing stored); `test_plugin_model_needs_accept`; `test_run_never_downloads` (monkeypatch socket: e2e run makes no
connection).

- [ ] Steps as standard. Commit: `feat(models): hashed model downloads, separate from run`.

#### Task F10: analyze stage and the face port

**Files:** create `src/rushes/stages/analyze.py`, `src/rushes/engines/face.py` (port, `mediapipe` and `yunet`
engines, fake), `tests/test_analyze.py`; modify `pipeline.py` (`STAGE_NAMES`, `LAYERS`, `MODULES`), schema and
`base.toml` (`[analyze] fps = 5`, `width = 960`, `face_engine = "auto"`).

**Interfaces:** `FaceReq(rush: Path, fps: float, width: int)` -> `FaceRes(path: Path)` (JSONL per frame: `t`, boxes
`[x, y, w, h, score]` normalised, optional landmarks summary, yaw, pitch); `analysis.json` per rush:
`faces` (median-filtered track), `frontal`, `activity` (per second), `scenes`.

**Tests:** `test_analyze_with_fake_face_engine` (lavfi source + fake engine -> analysis.json validates, track median
equals the fake box); `test_activity_detects_scene_change` (lavfi with a hard cut at 2 s -> a scene at 2 s ± 1 frame);
`test_mediapipe_engine_on_sample` (`@pytest.mark.slow`).

- [ ] Steps as standard. Commit: `feat(analyze): face track and screen activity stage behind the face port`.

#### Task F11: overlays manifest and edits file v2

**Files:** create `src/rushes/overlays.py`, `tests/test_overlays.py`; modify `pipeline.Ctx.edits()` (validates
`rushes.edits/2`, accepts v1), `docs/agents.md`.

**Interfaces:** `def register(ctx, id: str, kind: str, out0: float, out1: float, box: tuple[float, float, float, float],
clip: Path | None, z: int) -> None`; `def active(ctx, t: float) -> list[dict]`; `def boxes_between(ctx, t0, t1) ->
list[tuple]`.

**Tests:** `test_register_and_query_overlap`; `test_edits_v2_fields_validate` (redact, overlays, thumbnail, shorts);
`test_edits_unknown_field_rejected_with_did_you_mean`.

- [ ] Steps as standard. Commit: `feat(overlays): overlay manifest and edits file v2`.

### Track V: visual quality (after F2-F7; V1 before V2; V2 before V4-V6; V7 before V8)

#### Task V1: temporal alpha filter (home-built gap)

**Files:** create `src/rushes/picture/__init__.py`, `src/rushes/picture/alpha.py`, `tests/test_alpha.py`.

**Interfaces:**

```python
def guided_upsample(alpha_lo: np.ndarray, guide_hi: np.ndarray, r: int, eps: float) -> np.ndarray
    # result clamped between erode3x3(alpha_lo) and dilate3x3(alpha_lo), upsampled
def temporal_filter(alphas: Iterable[np.ndarray], lumas: Iterable[np.ndarray], strength: float) -> Iterator[np.ndarray]
    # motion-adaptive EMA: w = clip(0.4 + 8 * d, 0.4, 1) scaled by strength; d = blurred |luma_t - luma_t-1|
def feather(alpha: np.ndarray, px: float) -> np.ndarray
```

**Tests (property 9):**

```python
@given(const_alpha(), st.floats(0, 1))
def test_constant_matte_is_fixed_point(a, s): assert all(np.allclose(x, a, atol=1/255) for x in temporal_filter([a]*5, [l]*5, s))
@given(alpha_sequences())
def test_output_in_unit_interval(seq): ...
def test_static_input_change_bounded(): ...       # noisy matte on static luma: mean |Δ| drops >= 50 %
def test_motion_never_lags(): ...                 # moving disc: alpha centroid within 1 px of truth each frame
def test_guided_upsample_respects_clamp(): ...
```

- [ ] Steps as standard. Commit: `feat(picture): temporal alpha filter and guided upsample`.

#### Task V2: matte stage with mediapipe and birefnet engines

**Files:** create `src/rushes/engines/matte.py` (port, `MatteReq`, `MatteRes`, fake), `src/rushes/engines/matte_mediapipe.py`,
`src/rushes/engines/matte_birefnet.py`, `src/rushes/stages/matte.py`, `tests/test_matte.py`; modify registry
(`birefnet` model files with sha256; `mediapipe-selfie` model), schema/`base.toml` (`[matte] enabled = false`,
`engine = "birefnet"`, `[matte.params] model = "hr-matting"`, `temporal = 0.6`), `qa.py` gates.

**Interfaces:** `MatteReq(rush: Path, f0: int, f1: int, fps: float, seed_mask: Path | None, stride: int = 1)`;
`MatteRes(alpha: Path, frames: int)` (FFV1 gray16le); stage writes consumer-scoped `work/matte/<range>.mkv` files and
`work/matte.json` (`{range: {piece, out, consumers, stride, engine, backend, frames, stability, area}}`).

**Gates (in qa):** `matte_stability` (default max 0.010), `matte_empty` (subject area >= 0.02 where the face track has a
face).

**Tests:** `test_matte_with_fake_engine_writes_exact_frames`; `test_matte_skips_pieces_without_face` (Review focus 2);
`test_birefnet_never_uses_rembg_default_model` (manifest params enum excludes `bria-rmbg`; the engine refuses an empty
model name); `test_stability_gate_fails_on_flicker` (synthetic flickering alpha); `test_mediapipe_engine_contract`
and `test_birefnet_engine_contract` (`slow`, need models).

- [ ] Steps as standard. Commit: `feat(matte): matte stage with mediapipe and birefnet engines, stability gates`.

#### Task V3: benchmark clip and `rushes bench`

**Files:** create `src/rushes/bench.py`, `tests/test_bench.py`, `docs/explanation/matting-benchmark.md` (filled from
real runs), `examples/bench/MANIFEST.md` (source, licence, sha256; the clip itself is a release asset);
modify `cli.py` (`bench <stage> [--engines ...] --clip PATH --json`).

**Interfaces:** `def bench(stage: str, engines: list[str], clip: Path, out: Path) -> dict` (per engine and backend:
fps, peak RSS, stability, halo score, wall time).

**Tests:** `test_bench_with_fake_engines_reports_all_fields`.

**Acceptance:** the report page contains a table with mediapipe and birefnet on CPU and one GPU backend, and a
side-by-side still (hair, hand, chair edge) per engine. The person clip is the public-domain NASA interview trim chosen
in `docs/design/demo-plan.md` (open decision 3, resolved: public-domain/CC footage, never the author).

- [ ] Steps as standard. Commit: `feat(bench): engine benchmark command and matting report`.

#### Task V4: skin stage (deterministic, off by default)

**Files:** create `src/rushes/picture/skin.py`, `src/rushes/stages/skin.py`, `tests/test_skin.py`; schema/`base.toml`
(`[skin] enabled = false`, `strength = 0.5`, `redness = 0.7`, `protect_beard = false`).

**Interfaces:** `def skin_mask(frame: np.ndarray, landmarks: np.ndarray, seg: np.ndarray | None, prev: np.ndarray | None)
-> np.ndarray`; `def retouch(frame: np.ndarray, mask: np.ndarray, face_w: float, strength: float, redness: float) ->
np.ndarray`; stage writes per-piece retouched camera video (FFV1) for downstream stages.

**Gates:** `skin_change_mean <= 1.0/255`, `skin_texture >= 0.98`, `skin_shimmer <= 0.25/255`, zero change outside mask.

**Tests:** `test_strength_zero_is_identity` (property); `test_high_frequency_texture_preserved`;
`test_low_frequency_blotch_reduced`; `test_no_change_outside_mask`; `test_color_conversion_roundtrip_error_small`
(ffmpeg rgb<->yuv with the accurate flags: mean error < 0.1 level).

- [ ] Steps as standard. Commit: `feat(skin): deterministic frequency-separation skin evening`.

#### Task V5: bokeh stage (clean plate, layered blur, decontamination)

**Files:** create `src/rushes/picture/plate.py`, `src/rushes/picture/bokeh.py`, `src/rushes/engines/depth.py` (port,
`vda-small` engine, `flat` engine, fake), `src/rushes/stages/bokeh.py`, `tests/test_bokeh.py`; schema/`base.toml`
(`[bokeh] enabled = false`, `strength = 0.8`, `depth_engine = "flat"`, `keep_sharp = 0.1`, `grain = true`,
`face_sharpen = 0.0`).

**Interfaces:** `def clean_plate(frames: Iterable[np.ndarray], alphas: Iterable[np.ndarray]) -> np.ndarray` (temporal
median where the subject moved; push-pull fill elsewhere); `def layered_blur(plate: np.ndarray, depth: np.ndarray | None,
max_coc_px: float, layers: int = 3) -> np.ndarray` (linear light, disc kernels); `def composite(frame, alpha, blurred,
plate_fill) -> np.ndarray` (decontamination identity in the soft band); `def grain_sigma(frame, alpha) -> float`.

**Gates:** `bokeh_halo` (normalised luminance step in the edge band vs source), `bokeh_plate_flicker`.

**Tests:** `test_subject_pixels_unchanged_where_alpha_one`; `test_background_high_frequency_drops`;
`test_no_subject_colour_in_plate` (red disc subject over grey: plate has no red within 3 px of the edge);
`test_flat_depth_engine_contract`; `test_vda_small_engine_contract` (`slow`); `test_bokeh_writes_mezzanine_per_piece`.

- [ ] Steps as standard. Commit: `feat(bokeh): clean-plate layered bokeh with edge decontamination`.

#### Task V6: camera overlay stage

**Files:** create `src/rushes/picture/camoverlay.py` (framing, corner scoring, timeline states, style rendering),
`src/rushes/stages/camoverlay.py`, `tests/test_camoverlay.py`; schema/`base.toml` (`[camoverlay] enabled = false`,
`style = "rounded"`, `size = 0.22`, `margin = 0.025`, `busy = 0.05`, `calm_ratio = 0.5`, `min_dwell = 4.0`,
`hide_busy = 0.25`, `morph_s = 0.35`, `shadow = true`); `screen-tutorial.toml` enables it.

**Interfaces:** `def framing(face_track: dict, style: str, src_w: int, src_h: int) -> tuple[int, int, int, int]`;
`def choose_corners(groups: list[dict], scores: dict[str, list[float]], cfg: dict) -> list[str]` (per sentence group:
`"right" | "left" | "hidden"`); `def render_run(run: dict, cfg: dict, dst: Path) -> None` (alpha clip); registers boxes
via `overlays.register`.

**Tests (property 12):** `test_no_move_within_min_dwell`; `test_never_moves_mid_sentence`; `test_hides_when_both_busy`;
`test_rounded_style_golden_still` (SSIM >= 0.99 against `tests/golden/camoverlay_rounded.png`);
`test_cutout_style_uses_matte`; `test_overlay_registered_for_caption_avoidance`.

- [ ] Steps as standard. Commit: `feat(camoverlay): smart-corner camera overlay with rounded, circle and cutout styles`.

#### Task V7: graphics stage, templates and the HyperFrames engine

**Files:** create `src/rushes/engines/graphics.py` (port, `hyperframes` engine, `fake` engine),
`src/rushes/tools.py` (`rushes tools install hyperframes`: Node check, pinned install into
`~/.cache/rushes/node/hyperframes@<pin>` from a committed lockfile, telemetry env), `src/rushes/templates/lint.py`,
`src/rushes/data/templates/{lower-third,link-card,chapter-card,end-card}/clean/{index.html,params.json}`,
`src/rushes/stages/graphics.py`, `tests/test_graphics.py`, `tests/golden/graphics_*.png`; schema/`base.toml`
(`[graphics] enabled = false`, `lower_third`, `link_cards`, `chapter_cards`, `end_card`, `[graphics.links]` registry
of spoken phrases -> label and URL, `min_gap = 20.0`, `hold = 5.0`).

**Interfaces:** `GraphicsReq(template: Path, params: dict, duration: float, fps: float, width: int, height: int)` ->
`GraphicsRes(clip: Path, frames: int)` (ProRes 4444 or VP9 alpha); `def lint_template(dir: Path) -> list[str]`;
`def cues(ctx) -> list[dict]` (rules + edits file); `def place(cue, faces, overlays, W, H) -> box`.

**Template rules (cut-the-curve):** arrivals binary opacity with 1-2 frame overlaps and `power4.out`; exits mirrored
`power4.in`; travel <= 12 % of frame; blur 10 px on text, 18-20 px on full-frame surfaces; no `http(s)://` assets;
fonts from the brand folder or bundled OFL fonts.

**Tests:** `test_template_lint_rejects_remote_url`; `test_template_lint_rejects_linear_ease`;
`test_link_card_once_per_link_and_min_gap`; `test_graphic_avoids_face_and_camoverlay`;
`test_fake_engine_clip_has_alpha_and_exact_frames`; `test_hyperframes_env_disables_telemetry` (the engine's subprocess
env has both variables; the command never contains `@latest`, `cloud`, `auto`, `share`);
`test_hyperframes_lower_third_golden` (`@pytest.mark.node`, SSIM >= 0.98).

- [ ] Steps as standard. Commit: `feat(graphics): HTML templates rendered by a pinned, telemetry-free HyperFrames`.

#### Task V8: caption placement, halo and overlay avoidance

**Files:** create `src/rushes/captions_place.py`; modify `stages/captions.py`, schema/`base.toml`
(`captions.place = "auto"`, `captions.candidates`, `captions.busy = 0.06`, `captions.halo_above = 150`);
`tests/test_captions_place.py`.

**Interfaces:** `def place_cues(cues: list[dict], faces: dict, overlays: list[dict], activity: Callable, cfg: dict, W: int,
H: int) -> list[dict]` (adds `baseline` and `style` per cue).

**Tests:** `test_cue_moves_up_when_face_below`; `test_cue_avoids_registered_overlay`; `test_bright_background_uses_halo`;
`test_default_position_when_clear`; property: `test_placed_cues_never_overlap_overlay_boxes`.

- [ ] Steps as standard. Commit: `feat(captions): face, overlay and busy-UI aware placement with halo`.

#### Task V9: voice finish chain and audio gates

**Files:** create `src/rushes/audio/chain.py` (de-plosive, expander, de-esser, leveler, peak catcher, gain solve, SFX
bus, ducking), modify `stages/audio.py` (`audio.chain = "voice" | "simple"`), `audiolab.py` (`crest999`, window crest,
band balance, momentary series), `qa.py`; schema/`base.toml` (`audio.chain`, `audio.eq` list, `audio.highpass = 70`,
`audio.deplosive`, `audio.expander`, `audio.deesser`, `audio.duck_db`, `audio.duck_attack`, `audio.duck_release`);
`tests/test_audio_chain.py`.

**Interfaces:** `def finish(voice: Path, words: list[tuple[float, float]], cfg: dict, work: Path) -> dict` (writes
`mix.wav`, returns measurements); `def solve_gain(mix: np.ndarray, sr: int, target: float, tp: float) -> float`.

**Gates:** loudness within tolerance on the delivered AAC; TP <= -1.0; crest >= 9 dB (peak and window median); limiter
active < 5 %; pause floor <= -55 dBFS; zero clipped samples.

**Tests:** `test_gain_solve_hits_target` (oracle pyloudnorm, property 10, random synthetic signals);
`test_deesser_only_acts_in_band`; `test_expander_lowers_pause_floor`; `test_limiter_share_gate_fails_on_squashed_input`;
`test_simple_chain_unchanged` (v0.1 behaviour preserved).

- [ ] Steps as standard. Commit: `feat(audio): measured voice finish chain and dynamics gates`.

#### Task V10: scan redaction boxes applied in render

**Files:** modify `stages/scan.py` (OCR hits -> `work/redact.json`; manual `redact` boxes from edits), render compose
(blur boxes per window: downscale 24x, upscale, Gaussian), schema (`scan.redact = true`, `scan.redact_pad`);
`tests/test_redact.py`.

**Tests:** `test_ocr_hit_becomes_blur_box` (fake OCR engine); `test_blurred_region_loses_detail` (rendered frame:
Laplacian variance in the box drops >= 90 %); `test_manual_redact_box_applied`.

- [ ] Steps as standard. Commit: `feat(scan): blur on-screen secrets instead of only failing`.

#### Task V11: thumbnails v2 (picker, cut-out, HTML templates, scorecard)

**Files:** create `src/rushes/thumbs/pick.py`, `cutout.py`, `score.py`, `src/rushes/engines/thumbnail_render.py`
(port, `hyperframes-still`, `playwright`, `pillow` engines, fake), `src/rushes/data/templates/thumbnail/{split,
text-behind,screen-callout}/`, modify `stages/thumbnails.py`, schema (`thumbnails.templates`, `thumbnails.engine`,
`thumbnails.face_range = [0.20, 0.55]`, `thumbnails.min_contrast = 4.5`); `tests/test_thumbs.py`.

**Interfaces:** `def pick_frames(analysis: dict, rush: Path, n: int) -> list[float]` (eye contact relative to the take's
median pose); `def cutout(frame: Path, matte: BoundEngine) -> tuple[Path, dict]` (RGBA + face box);
`def scorecard(png: Path, words: list[dict], spec: dict) -> dict` (ocr_320, contrast_min, words, face_h, corner_clear,
greyscale_ok, clutter, pass, score).

**Tests:** `test_scorecard_fails_unreadable_small_text` (synthetic 12 px text -> ocr_320 < 1);
`test_contrast_measured_behind_glyphs`; `test_corner_text_fails`; `test_thumbnails_without_face_use_text_layout`
(Review focus 2); `test_never_calls_generative_or_upscale_on_face` (engines list contains no such engine; the upscale
helper refuses an input with a detected face).

- [ ] Steps as standard. Commit: `feat(thumbnails): real-frame cut-outs, HTML templates, feed-size scorecard`.

#### Task V12: QA additions and `rushes review`

**Files:** modify `stages/qa.py` (new gates; engines/plugins/licences block; VMAF when available), create
`src/rushes/review.py` (filmstrip + waveform at each cut via vendored `timeline_view`), `cli.py` (`review`);
`tests/test_qa_v2.py`.

**Tests:** one failing-input test per new gate; `test_qa_lists_plugins_and_licences`; `test_review_pack_has_one_strip_per_cut`.

- [ ] Steps as standard. Commit: `feat(qa): picture, overlay and audio gates; review pack for agents`.

#### Task V13: non-commercial matting plugin package (decision 4 resolved: ship)

**Unblocked (2026-12-09):** decision 4 resolved (ship the wrapper as a separate opt-in package, never a dependency,
licence printed on install and in every qa.json that used it). Runs as written: model mocked in tests, one real run on
a GPU for the matting benchmark row.

**Files:** create `plugins/rushes-matanyone2/` (own `pyproject.toml`, Apache-2.0 wrapper code, README with the model's
licence terms, `rushes-engine-matanyone2` entry point implementing the subprocess protocol: SAM 3 first-frame mask or a
user mask, MatAnyone 2 at `max_size` 1080, alpha out); `tests/plugins/test_matanyone2_protocol.py` (protocol only,
model mocked).

**Acceptance:** `engine_contract` passes with the model mocked; with the model installed on a CUDA machine, the
benchmark report gains a matanyone2 row; core never imports the package; a profile without `plugins.allow` gets
`licence_blocked`.

- [ ] Steps as standard. Commit: `feat(plugins): MatAnyone 2 subprocess engine (non-commercial, opt-in)`.

#### Task V14: profiles, docs and release v0.2

**Files:** modify built-in profiles (`talking-head`: matte/skin/bokeh available but off; `screen-tutorial`: camoverlay
on, graphics lower third on), `README.md` (tools table, status), `ROADMAP.md` (point to PLAN.md), `docs/` (start the
Diataxis layout: `tutorials/first-video.md`, `how-to/background-blur.md`, `how-to/camera-overlay.md`,
`how-to/graphics.md`, `how-to/write-an-engine.md`, `reference/` generated pages, `explanation/` pages for matting and
caching), `CHANGELOG.md` (`[0.2.0]`), `pyproject.toml` (version, extras `matte`, `face`, `graphics`).

**Acceptance:** the v0.2 definition of done above, with each item's command output pasted; `git tag v0.2.0` locally
(not pushed).

- [ ] Steps as standard. Commit: `release: 0.2.0`.

---

### Public flip at v0.2 (decision 2, resolved 2026-12-09)

Quiet: no announcement (Show HN at v1.0). Preconditions, in order:

1. `v0.2.0` tagged; the demo clip embedded in the README.
2. `scripts/scrub_check.sh --history` passes: no author references or secrets in any blob or commit message of any
   commit, only noreply commit emails; gitleaks over the full history passes in CI.
3. The maintainer runs a final manual scrub, then flips visibility.
4. GitHub description includes "video pipeline" (decision 1), for example "Rushes: an open, agent-first video
   pipeline that turns raw takes into finished videos". Topics: video-editing, ffmpeg, video-pipeline, agents.

The trademark search (decision 1) happens before the v1.0 launch, not before this flip.

## Milestone v0.3: formats

A detailed task plan for v0.3 is written at the start of the milestone (writing-plans scope check: each format is an
independent subsystem). Tasks and acceptance tests:

| Task | Deliverable | Acceptance test |
|---|---|---|
| T0 ingest drift | start/end cross-correlation drift (ppm), `atempo` correction over `ingest.max_drift_ppm`, audalign engine for many devices | synthetic recorder at +50 ppm and a 3.2 s offset: offset within 1 ms, drift within 2 ppm, corrected sync error at the end < 10 ms |
| T1 align port | WhisperX-style CTC alignment engine; `transcribe.align = true` | word-boundary error on the sample take's hand-labelled words improves (mean |Δ| reported); no word ends after the next starts |
| T2 diarize port | pyannote community-1 engine (user-fetched gated weights), NeMo Sortformer engine, fake | `test_diarize_fake_two_speakers` produces alternating turns; slow test on a public-domain two-speaker clip: DER reported |
| T3 multicam stage | speaker-driven switcher: `switch_delay`, `min_shot`, wide on overlap/short turns, reaction shots | property: every shot >= `min_shot`; one speaker -> no switches; no switch inside a word |
| T4 podcast-2cam profile | built-in profile with multicam, per-speaker loudness match, chapter per topic | e2e on a synthetic two-camera take: master passes gates; per-speaker loudness within 1 LU |
| T5 gameplay separation | `separate` port: python-audio-separator / Demucs engines (weights per model; plugin where NC) | voice/game stems sum back to the mix within -40 dB residual |
| T6 highlight scorer | loudness spikes, onsets, voice excitement, scene cuts, optional chat log and kill-feed OCR -> windows | deterministic ranking on a synthetic take with planted spikes; top window contains the planted spike |
| T7 gameplay profile | facecam cut-out (matte port), highlight shorts | e2e on a synthetic capture + facecam passes gates |
| T7b speed-up of inactive stretches | per-piece `speed` field, `atempo` audio, caption times scaled, piece properties generalised (`cut.inactive = "speed"`) | properties 1-3 hold with random speeds; audio duration equals picture duration per piece within 1 frame |
| T8 vertical-first | `short-vertical` source-is-vertical path; subject reframe with One-Euro smoothing and dead zone; word-highlight captions within safe zones | reframe jitter (frame-to-frame crop centre change on a static subject) < 1 px; captions inside platform safe zones |
| T9 zoom stage | spring-mass-damper camera, dead zone, click anticipation; targets from `cursor.jsonl` or speech + OCR; crop + one scale | spring properties (converges, no overshoot at default damping); OCR target zoom keeps the whole visual line; never zooms into the top 14 % browser chrome |
| T10 cursor logger | `rushes record-cursor` (pynput, evdev/libinput X11) writing `{t, x, y, button}` against a start marker | unit tests on event parsing; manual test checklist per OS; Wayland limitation documented |
| T11 shorts engines bake-off | AutoClip and OpenShorts as optional engines behind a `shorts_select` port, bound to 127.0.0.1, local LLM | bake-off report on two public-domain takes; default stays the Rushes finder unless an engine wins on the report |
| T12 vlog stabilisation | `stabilize` port: ffmpeg vid.stab two-pass (system ffmpeg is a program), Gyroflow plugin | residual shake metric on a synthetic shaky clip drops >= 50 % |
| T13 Presidio PII | optional Presidio analyzer on transcript and OCR text | synthetic PII strings detected; nothing sent off machine |
| T14 grade | measured white balance -> `.cube` via colour-science -> `lut3d`; `picture.grade` | grey patch neutral within ΔE 2 after correction |
| T15 release v0.3 | docs (how-to per format), profiles, changelog | e2e for every built-in profile on synthetic takes in CI |

### v0.3 track: reproducible examples (after the v0.3 feature merges)

Plan: [plans/v0.3-EX.md](plans/v0.3-EX.md); decision: [ADR 0018](adr/0018-reproducible-examples-and-showcase.md).
One README example (an interview with a screen B-roll), from about ten minutes of free public raw footage, reproducible by any
user (`rushes examples fetch <slug>` + `rushes run` + `rushes examples check`), each with a build-up reel made by
`rushes showcase` from the stage outputs.

| Task | Deliverable | Acceptance test |
|---|---|---|
| EX1 fetch | `media.toml` + `rushes examples list|fetch`, sha256-verified, mirror fallback, user cache only | fake server: good hash, bad hash, mirror fallback; nothing written in the repository |
| EX2 compare | `rushes examples check` with per-stage tolerances | recorded runs: match / close / differs as specified |
| EX3 showcase | `rushes showcase <run>`: raw, then one layer at a time with labels and transitions, then the final | synthetic take: length, layer order, labels, cache reuse |
| EX4 example | one `examples/<slug>/` folder with profile, SOURCE, media manifest, expected outputs, readable README | fresh run on the reference machine checks as match |
| EX5 renders | full edits and reels rendered in the web app, published private/unlisted after review, embedded in the README | attribution lines match SOURCE.md; nothing published before review |

### v0.3 track: review loop (fast drafts and sign-off)

Design note: [review-loop.md](review-loop.md). The creator sees a minutes-fast draft after the deterministic first pass,
gives structured feedback and signs off cut, look and package before the expensive final render.

| Task | Deliverable | Acceptance test |
|---|---|---|
| R1 draft tier | `rushes draft` / `--tier draft`: 480p/720p proxy, fast engines only (no heavy matting, bokeh, skin), graphics as placeholder boxes, output in `work/draft/` | the sample take's draft renders in <= 25 % of the full CPU run time; draft never writes `out/` |
| R2 review pack | `work/draft/review.json` + readable summary: EDL, chapters, captions, overlays, graphics, each with a stable decision id | ids unchanged across a re-run with no edits; a changed cut renumbers only its own id |
| R3 feedback file | `feedback.json` schema (approve / reject / change per id, timestamped notes, free text); `rushes feedback apply` maps structured entries to edits/profile changes, free text to the agent or LLM port (proposals only, validated) | every applied change is reported with its source id; an unknown id is a usage error |
| R4 partial re-runs | applying feedback re-runs only the affected stages via stage fingerprints and the range cache | moving one graphic re-runs graphics + compose only; rejecting one cut re-runs cut and downstream, matte ranges served from cache |
| R5 staged sign-off | `rushes signoff cut|look|package` recorded with the approved fingerprints; final render refuses without all three for the current fingerprints (`--no-signoff` overrides) | a change after sign-off invalidates only the sign-offs whose fingerprints changed |
| R6 local review page | optional `rushes review --serve` (127.0.0.1 only, no network calls) playing the draft beside the decision list, writing `feedback.json` | page binds to loopback only; feedback written equals the CLI schema |

### v0.3 track: desktop app spike (exploration, after the review loop)

Design note: [desktop-app.md](desktop-app.md). Explore a desktop app that is a UI version of Rushes: whether it unlocks
visual iteration in the review step and lets the creator watch progress while the video is made. Sequenced after
R1-R4; the engine stays headless and every UI or agent action stays possible via CLI/JSON. The app hosts the
user's own agent session (single pane of glass) through a provider-neutral `agent` port.

| Task | Deliverable | Acceptance test |
|---|---|---|
| D1 progress events | structured per-stage/per-piece event stream (start, progress, preview written, gate, done, error) in the contract, on stdout with `--json` | events validate against the contract schema; a full sample-take run emits start and done for every stage |
| D1b agent-session adapter | `agent` port with a Claude Code adapter first: the app launches the user's own logged-in CLI (`claude -p`, stream-json, or the Agent SDK as the user's client) with Rushes exposed as tools (MCP server or JSON-over-stdio); never stores or proxies credentials, never shares a subscription; terms check for third-party apps before any public release | a fake agent adapter drives the sample take through the same CLI/JSON surface as a headless run and produces identical files; no credential is read or written by Rushes; the vendor-terms check is recorded as an open gate that must close before any public release |
| D2 spike prototype | clickable prototype (recommended shape: local web UI from `rushes serve`, 127.0.0.1 only, wrapped in Tauri) on a real public-domain take, with the agent session inside it: live progress, draft + decision list, approve/reject, a note, partial re-run | latency from click to updated draft measured on CPU for a moved graphic, a rejected cut and a profile key change; a full in-app session (agent first pass, two rounds of visual feedback with partial re-runs, sign-off) with time per round; shell install size and memory per OS tried |
| D3 go / no-go | written decision: shape (thin CLI client, local web UI + Tauri, or native toolkit), packaging per OS, licence check, engine work needed | decision recorded as an ADR; nothing in the UI that the CLI cannot do |

### v0.3 track: creator in the driver's seat (North Star)

Checked against the North Star in [DESIGN.md](DESIGN.md#north-star): the creator can shape every decision alongside the
agent, or go fully hands-off. These items feed the D2 review screen and build on R2 decision ids, R3 feedback, R4
partial re-runs and R5 sign-off.

| Task | Deliverable | Acceptance test |
|---|---|---|
| A1 autonomy dial | profile key `review.autonomy` (`hands-off` / `guided` / `hands-on`), overridable per run (`rushes run --autonomy ...`) and per gate (cut, look, package); hands-off auto-approves every gate and runs to final, guided stops at cut/look/package, hands-on surfaces every decision; GUI control; the agent adapter (D1b) reads and honours it | each level stops at exactly the documented gates on the sample take; the agent tools refuse to skip a gate the dial holds |
| A2 visible, reversible decisions | every agent or user decision is an R2-id'd entry in a decision log with author, before/after and reason; `rushes decision undo|redo|log` and matching API/GUI actions | undo then redo returns identical files; undoing one decision re-runs only its stages (R4) |
| A3 natural-language direction | free-text direction at any point ("tighter cut in the intro", "less blur", "make the title bigger") goes through the D1b agent port and comes back as concrete decision edits (A2 entries) shown as a diff before they are applied | a fake agent turns three sample directions into valid edits; nothing is applied without confirmation unless the dial is hands-off; invalid edits are rejected with the reason |
| A4 direct manipulation | GUI: drag cut points on the waveform, nudge caption timing, move/resize the camera card and lower third, blur/skin sliders; each change is an A2 decision with a live draft preview (R1) | each manipulation writes the same edit the CLI would; draft preview updates after a moved graphic within the D2 latency budget |
| A5 hands-off parity | `rushes run --autonomy hands-off` runs the same quality gates and `rushes qa` as guided | the same take under hands-off and guided-with-all-approved produces identical files and qa reports |
| A6 agent mind events | D1 event types `now`, `next` (with reason), `preparing`, `considering` (candidates, criteria, scores/evidence), `decided` (choice, why, rejected alternatives, confidence, R2 id), `waiting` (user/GPU/gate), `assumption`/`uncertain`; emitted by deterministic stages (cut, retakes, matte choice, captions) and by the D1b adapter from the agent CLI's structured stream (stated plans and summaries only, never hidden reasoning or secrets); `rushes explain <decision-id>` | events validate against the contract schema; the sample take emits a `considering` + `decided` pair for every cut decision; `explain` prints the options and reason for any id, including after a hands-off run; a secret planted in the agent stream never reaches events |
| A7 agent panel | GUI (direction C): an always-visible Agent panel with a live Now / Up next / Preparing queue; a "Deciding between" card showing options side by side (thumbnails or audio snippets), each with "pick this instead" (writes an A2 decision); a filterable decision timeline with reasons; `uncertain` items as questions the user answers or lets the agent default; hands-off stays fully visible and just does not stop | picking an alternative writes the same edit as the CLI; the panel renders from recorded events of a finished run identically to live |
| MV1 moves stage | `moves` stage (DESIGN 10.10b) between cut and the overlays: slow push-in toward the face track, punch-in at cuts from transcript emphasis, Ken Burns on stills/screen B-roll with a text-legibility guard; `work/moves.json`; render applies it to the base layer only, with crop + one high-quality scale at output fps (shared with T9 zoom); `moves.style` subtle/energetic/off and `moves.max_per_min`; headroom cap or qa warning; each move an R2 decision with a reason, `considering`/`decided` events, adjustable in the GUI under the autonomy dial | property tests: never off-frame, scale within the style's bounds, monotonic eased scale per move, cap per minute respected, no two consecutive punch-ins at one scale; overlays are bit-identical with moves on and off; qa jitter gate catches a `zoompan`-style stepped path; a 4K-to-1080 move reports no upscale; preview `previews/2x-moves-before-after.mp4` on the public-domain take |

### v0.3 track: pro finish (editing-craft audit, 2026-12-09)

An audit against broadcast and YouTube editing practice (EBU R128 / BS.1770, AES TD1008, EBU R95, the Netflix and BBC
subtitle guides, YouTube's upload settings) found the invisible engineering at or above pro level and the editorial craft
viewers notice mostly missing. Fixes, in the audit's ranked order:

| Task | Deliverable | Acceptance test |
|---|---|---|
| PF1 hide jump cuts | built as one stage with MV1 (punch-in / alternate framing inside sentence groups, face-centred crop, reset at chapters) | qa gate: no two consecutive jump cuts at the same framing |
| PF2 room tone at cuts | about 10 ms equal-power crossfades over piece handles, or a room-tone fill sampled from the take's own pauses; never digital silence at a join | no sample at a join falls below the take's room-tone floor minus a tolerance; picture timing unchanged (frame counts equal) |
| PF3 colour-only word highlight | karaoke highlight by colour (or a box) with unchanged weight; no `\b1` | rendered line width is identical across every highlight state |
| PF4 caption timing | cues 0.83-7 s, at least a 2-frame gap, about 17 CPS enforced as merge/split rules and checked in qa, pause split about 0.5 s, fades only on the first and last cue of a block | property tests over random word timings: every cue within bounds, gaps >= 2 frames, CPS <= limit or flagged; qa fails a planted 0.05 s cue |
| PF5 filler and false-start trims on | merge W1; `cut.fillers` / `cut.false_starts` = `remove` in guided talking-head and vertical profiles, each trim a vetoable `trim:` decision | sample take: trims listed in the review pack; vetoing one restores it on re-run |
| PF6 Shorts from the master | 9:16 face-centred crop of the master's windows (overlays, blur, retouch kept), eased moves between sentence groups, renormalised to -14 LUFS / -1 dBTP, platform safe zones | Short loudness within 0.5 LU of target; face box inside the crop on every frame; camoverlay/graphics present |
| PF7 long-form loudness | YouTube long-form target -14 LUFS / -1 dBTP | sample master measures -14 +/- 0.5 LUFS, TP <= -1 dBTP |
| PF8 music bed | duck held through speech gaps under 1.2 s; stereo bed and stereo delivery (voice centred, AAC 384 kbps) | no duck release inside a planted 0.6 s gap; delivered file has 2 channels with a stereo bed |
| PF9 auto WB / exposure (backlog) | measured per-take white balance and face-referenced exposure (face median 60-70 IRE) as a gated pre-grade | planted colour cast is neutralised within tolerance; no change on a neutral take |
| PF10 4:4:4 overlay compositing (backlog) | composite overlays in yuva444p/gbrap, one conversion to 4:2:0 at the end | chroma fringe metric on a red-on-white lower third below threshold |
| PF11 delivery encoder settings (backlog) | x264 High, closed GOP of fps/2, 2 B-frames, CRF 18; VAAPI QVBR with the same GOP; stereo AAC 384 kbps | ffprobe of the master shows the profile, GOP and B-frames |
| PF12 HDR sources (backlog) | detect HLG/PQ at ingest and tone-map to BT.709, or fail with a clear message | an HLG test clip delivers SDR-tagged, not HDR-tagged 8-bit |
| PF13 blur depth default (backlog) | `depth/vda-small` by default when fetched (flat fallback with a log line); band composite in linear light | default run with the model present records vda-small |
| PF14 safe-area nits (backlog) | long-form caption baseline about 0.88; graphics margin 5 %; camoverlay margin 3.5-4 %; opt-in "presence" EQ preset | layout tests at the new values |

Order: PF3, PF7, PF2, PF4, PF8 first (small, parallel); PF5 with W1's merge; PF1 with MV1; PF6 after the GUI; PF9-PF14
in the backlog in this order. Audible and visible fixes get before/after previews.

### v0.3 track: soundscape (after PF2 and PF8, which it extends)

| Task | Deliverable | Acceptance test |
|---|---|---|
| SC1 music bed | tracks from a user library folder plus a small bundled CC0 starter pack (licence file per track), chosen by mood and tempo per section (intro/body/outro from the plan); dialogue at the platform target (-14 LUFS long-form), music 18-25 dB under the voice while speaking and rising in gaps with smooth duck ballistics (PF8 hold); fades on phrase boundaries; optional beat-aligned section changes from beat detection (librosa, ISC; aubio is GPL-3 and stays out of core) | voice-to-music level difference while speaking within 18-25 dB on the sample; fades start and end in word gaps; a section change lands within one beat of a detected beat when beat alignment is on |
| SC2 ambience bed | a continuous room-tone/ambience bed under the whole voice track at about -45 to -50 dBFS, from the take's own pauses (PF2) or a CC0 ambience, so no join ever reaches digital silence | the master's minimum short-term level never falls below the bed level minus a tolerance; bed level within range |
| SC3 sound design | subtle whooshes and clicks on punch-ins (MV1), graphic entrances and screen transitions, from a bundled CC0 SFX pack; `sound.sfx` subtle (default) / energetic / off with a cap per minute | SFX count per minute within the cap; every SFX sits on a move, graphic or transition event; off renders bit-identical audio to no SFX |
| SC4 licence safety | every music and SFX file's licence recorded in qa.json and the provenance; a qa gate refuses music without a licence file; AI music generation only as an opt-in plugin with its terms shown (most open music models are non-commercial) | a track without a licence file fails qa with a fix text; the bundled pack passes; the plugin is refused unless allowed |
| SC5 reviewable sound choices | every music/SFX choice is an R2 decision with a reason, emitted as `considering` (for example three tracks: calm / upbeat / none) and `decided`; swappable and vetoable in the GUI with preview playback; autonomy dial applies; profiles: talking-head light bed, screen-tutorial very light or none, `none` always allowed | swapping a track re-runs audio and render only; `none` produces a bed-free mix; preview `previews/2x-soundscape-before-after.mp4` on the public-domain demo |

### v0.3 acceptance: a real multi-file take through the web app

| Task | Deliverable | Acceptance test |
|---|---|---|
| AC1 multi-file take end to end | a take folder with separate camera, screen and program recordings (OBS-style `cam.mkv`, `screen.mkv`, `program.mkv`, 4K camera) runs through `rushes serve` with the screen-tutorial profile: camera overlay, moves, review loop, Agent panel and autonomy dial; served on the LAN (`--host` + token) with smooth draft playback (proxies, HTTP Range) | a synthetic take of the same structure built from public-domain material (never private footage) completes in the browser end to end, and seeking in the draft player is served with HTTP 206 responses |
| AC2 promo demo | after blur, filler cuts, moves and the pro-finish fixes land: re-render the public-domain demo, README hero clip/webp/poster, `examples/demo/` committed | the README shows the hero; the public-flip checklist's demo item is ticked |

**Definition of done v0.3:** four new formats run end to end on CPU (synthetic takes in CI, public-domain takes in the
nightly), each with a tutorial or how-to page; zoom and multicam have property tests; no new non-permissive dependency
in core.

## Milestone v0.4: publishing and the analytics feedback loop

| Task | Deliverable | Acceptance test |
|---|---|---|
| P1 publish ledger | idempotency ledger for YouTube (ADR 0013) | retried intent uploads once (fake client); unknown-outcome intent resolved by listing before re-sending |
| P2 YouTube completeness | thumbnail set, caption track upload, playlist add, quota-aware scheduler, `publishAt` | request bodies always carry privacy; quota estimate printed before upload; read-back of each field |
| P3 publisher interface v2 | `Publisher` protocol: `plan`, `upload`, `read_back`, `delete_test` | contract test for every publisher with a fake transport |
| P4 more platforms | TikTok (private for unaudited apps), LinkedIn, Vimeo, X (pay-per-use flagged); Instagram documented as unsupported without a public URL | each refuses public without `--confirm-public`; each reads back |
| P5 integration test channel | manual workflow using the maintainer's test channel (open decision 6): private upload, read-back, delete | passes on demand; never runs on fork PRs |
| P6 analytics pull | `rushes learn pull` via YouTube Analytics + Reporting APIs into SQLite (`analytix` or google-api-python-client) | fake API responses load; schema migrations tested |
| P7 retention-to-edit mapper | map retention drops to output-time words and edit decisions via the EDL | synthetic retention curve with a planted drop at a cut maps to that cut |
| P8 suggestions | per-profile report and `rushes profile apply-suggestion` (a diff the creator accepts) | never writes a profile without the explicit command; suggestion diff validates |
| P9 repurpose | transcript -> markdown drafts (newsletter, post) via the LLM port, validated, never posted | drafts written to out/, lint passes, no network posting code path |
| P10 release v0.4 | docs, changelog | DoD below |

**Definition of done v0.4:** a private upload of the sample master to the test channel with thumbnail and captions,
read back; an analytics report on fixture data; every publisher refuses public without the flag.

## Milestone v1.0: launch

| Task | Deliverable | Acceptance test |
|---|---|---|
| L1 stability contract | ADR 0012 tiers applied; `rushes_json` frozen at 1; deprecations cleared | contract test diff against v0.4 shows only additions for stable commands |
| L2 profile packs | `rushes profile pack` export/import; community pack convention | a pack round-trips; `--profile-path` consumes it |
| L3 docs site | MkDocs Material on GitHub Pages; Diataxis layout complete; generated reference; drift check in CI | link check passes; every stage has reference + how-to; tutorials run verbatim in CI (doc tests) |
| L4 demo assets | 12-20 s before/after MP4 under 10 MB (1280x720, burned captions, silent-friendly), animated WebP fallback, CLI SVG cast, PNG poster, `demo/SOURCES.md`; gallery of three profiles | footage per `docs/design/demo-plan.md` (open decision 3 resolved: public-domain/CC footage, never the author), credit line in the caption; metadata stripped (`-map_metadata -1`); scrub check on media tags passes |
| L5 README final | 180-240 lines: logo, one-line definition, 5 badges, nav row, demo, two-line install + agent setup prompt, why, quickstart, how it works, profiles, tools table, comparison (verified cells), status, contributing, licence | a newcomer follows it verbatim in a clean container on Linux and macOS |
| L6 packaging | PyPI trusted publishing (open decision 5), provenance attestations, `pipx`/`uv tool install rushes` on Linux/macOS/Windows | install + `rushes doctor` + sample run on each OS in CI |
| L7 release readiness | open-sourcing workflow: full-history secrets audit (gitleaks over all commits, Actions logs, releases), readiness script clean, branch protection/rulesets, required checks, secret scanning + push protection, Discussions, issue labels, 15-30 labelled issues with >= 5 good first issues | readiness script reports no unexplained gaps; audit report attached to the release PR |
| L8 repository settings | description (< 120 chars), topics (12-15), social preview 1280x640 (no faces), homepage = docs site | checked by a script against the GitHub API |
| L9 launch | flip public (open decision 2), Show HN on a weekday 12:00-17:00 UTC with a first comment (why, what's different, limits, how agents use it), one secondary channel, 12 h in-thread, FAQ edits; then awesome-list PRs and two follow-up posts over a month | launch checklist completed; issues answered within hours for the first week |
| L10 release 1.0.0 | changelog, tag, PyPI | DoD below |

**Definition of done v1.0:** every built-in profile documented and green in CI; stable contract; PyPI package
installable on three OSes; docs site live; demo and gallery published; readiness audit clean; launch checklist done.

---

## Self-review (writing-plans)

1. **Spec coverage:** every DESIGN.md section 10 stage has a task: ingest VFR F4, drift T0; analyze F10; words F4;
   scan V10, T13; audio V9; matte V1-V3, V13; skin V4; bokeh V5; camoverlay V6; zoom T9-T10; multicam T2-T4;
   picture/grade T14; graphics V7; captions V8; render F7; qa V12; package P9; thumbnails V11; shorts T8, T11;
   publish P1-P5; learn P6-P8. Cross-cutting sections: contract F1 and L1; engines F2; cache F3, F6; schemas F5;
   hardware F8; models F9; tooling F0; docs V14 and L3; release L6-L10.
2. **Step scan:** v0.2 tasks name files, signatures, tests and commit messages; bodies are left to the implementer
   except where an algorithm is not determined by the signature (alpha EMA weight, gain solve tolerance), where the
   values are pinned.
3. **Type consistency:** `Piece` (F4) is used by F6, F7, V2; `BoundEngine.run` (F2) by V2, V5, V7, V11; `RushesError`
   (F1) by F2, F3, F9; `overlays.register` (F11) by V6, V7, V8.
4. **Review focus:** each of the five lines has a named test in its owning task.
5. **Proportion:** the plan states interfaces and tests, not implementations; v0.3+ tasks are a table until their
   milestone starts.
