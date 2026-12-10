# 0020: The stage graph is derived from declared data dependencies; a DAG scheduler places each stage on a lane

## Status
Proposed (v0.3). Amends 0007 (derivatives are prepared before the gate, released only by it) and 0005 (a take-level
stage store, addendum below). Extends 0011 (placement per stage, now also *when*).

## Date
2026-12-09

## Context
The runner walked a hand-written list of twenty stages one after another. Most of them do not depend on each other:
analyze (face track, screen activity) and transcribe both need only the ingest, yet on a clean install a 13-minute
analyze on the CPU held back a 1-minute transcription, and a machine with a GPU worker on the LAN left it idle while
the CPU worked (clean-install findings 15 and 10). The order also encoded policy nobody had chosen on purpose:
thumbnails and the package copy waited for the master render and its gate, although they read only the transcript,
the plan and the analysis. Three further findings come from the same "one knob, one order" thinking:
`hardware.accel` picked both the model GPU and the delivery encoder, so `accel = "cuda"` (to send models to the
worker) made a box with a working VAAPI encoder encode its 4K master on the CPU (finding 23); speech recognition was not
a worker family at all (finding 10); and switching profile on the same take re-ran analyze and transcribe although
nothing they read had changed (finding 28).

A hand-written order or a hand-written dependency table drifts from what the code reads. The cache (0005) already
keys every stage by the files it reads, so the pipeline knows those files; it just never used them for ordering.

## Decision

### The graph comes from declarations
- Every stage declares its data: `outputs` (as before), `writes` (files and folders it may write besides its outputs,
  e.g. `work/matte/**`, `work/overlays/camoverlay.json`) and `needs` (the run-folder artefacts it reads: `work/x.json`,
  `out/x`, globs). For a stage whose `inputs` is a list, `needs` defaults to its run-folder entries. `needs` may be a
  function of the **profile** (never of files on disk), for edges a setting creates: camoverlay needs the matte only
  for the cut-out style.
- Stage B depends on stage A when one of B's `needs` matches one of A's `outputs` or `writes`. Nothing else orders
  stages. `STAGE_NAMES` stays the display order and the serial order, and a test checks that it is a topological order
  of the derived graph.
- Declarations are checked, not trusted, two ways (both in CI):
  1. **Inputs**: for every stage and several profiles (picture layers on and off), every path the stage's cache-key
     `inputs` resolves to inside the run folder matches a declared `needs` or the stage's own footprint. The cache key
     and the graph therefore can never disagree.
  2. **Access recorder**: the session's sample-take run (CPU, every default stage) runs under a recorder built on
     `sys.addaudithook` (`open`, `os.rename`, `subprocess.Popen` argument paths), attributed to a stage by the thread
     that runs it. Every run-folder file a stage reads must be declared or its own; every file it writes must be in
     its footprint; footprints of different stages must not overlap.

  Why both, and not only a static comparison of `ctx.w(...)` calls: paths are built in helpers, loops and f-strings
  (`short{k}.ass`, `work/overlays/<owner>.json`), so a static scan over the source would either miss reads or need its
  own declarations. The recorder sees what really happens, including ffmpeg reading a file by name, at no extra cost
  (it rides on a run the suite makes anyway). Its blind spot, stages the sample profile switches off (matte, skin,
  bokeh, camoverlay), is covered by the input check, which evaluates every stage's inputs whether or not it is on.
  It has two more: reads inside native libraries (soundfile, OpenCV, ONNX Runtime open files in C, below the audit
  hooks) and paths that appear only inside an ffmpeg filter string (`movie=`, `subtitles=`, a `-filter_complex_script`
  file's contents). For those the input check is the backstop: what a stage keys on must be declared, whoever opens it.

### The executor
- `rushes run` executes the graph (`rushes.sched`). A stage is **ready** when every dependency in this run has
  finished (done, cache hit or skipped); a dependency outside the run (`--from`, `--only`) counts as finished.
- **Placement** picks a **lane** for each ready stage: `cpu` (this machine), `gpu:<backend>` (a local GPU encoder or
  model backend, e.g. `gpu:vaapi`), or `remote:<machine>` (a remote worker, 0011 addendum). An engine stage takes the
  lane of the backend its engine selection picks (the same selection its cache key uses; a busy worker follows
  `hardware.remote_busy` exactly as before: `wait` keeps the stage on the remote lane, `fallback` moves it to a local
  one); render and shorts take the lane of their encoder (`hardware.encode`, below); everything else is `cpu`.
  Placing a stage may probe a remote worker (up to `RUSHES_REMOTE_PROBE_TIMEOUT`), so placement runs in its own
  thread, never under the executor's lock: other stages are admitted meanwhile, and a placement slower than a second
  shows as `waiting` on `placement`.
- **Admission**: each lane has slots (`cpu`: `hardware.parallel`, 0 = a quarter of the cores, 1 to 4; a local GPU and
  each remote worker: one, as a worker runs one job at a time), and every local stage claims its memory estimate
  against `hardware.max_memory_gb` (60 % of RAM, or of the cgroup limit when the process runs in one). An engine
  stage claims its engine's `mem_gb` (its peak in one process; threads share the model). It was first engine
  `mem_gb` times the doctor's worker estimate, which is no pool any engine runs: on a 24-CPU box under a 28 GB cgroup
  thumbnails claimed the whole budget and held sfx, render and qa back (the 27-scheduler proof). A stage on a remote lane
  claims 0.25 GB. When the worker refuses at run time (busy, unreachable) and a local backend, or another local
  engine, takes the stage, the engine layer reports that backend before it runs (`Ctx.on_backend`): the stage gives
  up its remote slot and is re-admitted, like any stage, on the new lane with that backend's claim, so a fallback
  never overlaps a full CPU lane or breaks the memory budget. The same holds for a local backend fallback
  (`cuda` to `cpu`).
  The `gpu:<backend>` lanes are per backend, not per device: a local encoder lane (`gpu:vaapi`) and a model lane
  (`gpu:rocm`, `gpu:vulkan`) may run at once on one integrated GPU. They share its engines and memory bandwidth, not
  its encoder block, and on the 890M the two together finish sooner than one after the other; a shared GPU token is a
  follow-up if a machine shows otherwise. A stage larger than the whole budget runs only when nothing else does. Ties go to
  `STAGE_NAMES` order, so a run is reproducible in what it starts first.
- **Failure** of a stage cancels its dependants (transitively) and nothing else: independent stages run to their end
  (their results are cached for the re-run), and the run fails, naming the first stage that failed. Ctrl-C reaches the
  main thread only: the runner cancels the run (a stage that returns afterwards records `interrupted`, keeps nothing
  and emits no event), refuses new child processes from the run's threads, kills every child they started (ffmpeg,
  plugins and their process groups: `rushes.procs` records each `subprocess.Popen` made from a stage or placement
  thread; only this run's, never another run's in the same process), joins those threads, gives every running
  stage its `error` event (`interrupted`) and only then releases the run lock. A thread still inside a long C call
  after 30 s keeps the lock: a reaper releases it when the thread ends (a second Ctrl-C ends the process, and the lock
  with it); `rushes draft` holds both of its locks the same way. On Windows each plugin is created suspended, put in a
  kill-on-close Job Object and only then resumed, so its own children go with it; the job handle is closed once the
  plugin has been waited for. Plugins start through a small exec launcher (`python -I -S`) that arms `PR_SET_PDEATHSIG` on Linux;
  no `preexec_fn` runs between fork and exec in the threaded process.
- **Serial mode** (`rushes run --serial`, `hardware.schedule = "serial"` or `RUSHES_SERIAL=1`) runs one stage at a
  time in `STAGE_NAMES` order: the old behaviour, for debugging and for tests that want a fixed order.
- **Safety under concurrency**: each stage runs on its own view of the run context (its name and its event emitter;
  profile, in-memory state and hardware detection shared); every read-modify-write of `state.json` and of the rush
  hash memo holds one lock; the files a stage produced are recorded only inside its declared footprint, so a sibling's
  files are never attributed to it (with a missing declaration the consumer falls back to the content key: slower,
  never wrong). Overlay manifests were already one file per owning stage (`work/overlays/<stage>.json`).

### Events and the GUI
`rushes.event/1` grows additively (no contract version bump: new optional fields and one new type, ADR 0012):
`run_start.mode` (`serial` or `dag`) and `run_start.deps` (stage -> the stages it waits for); `lane` on `start`,
`progress`, `done` and `error`; and `waiting` (before a stage's `start`): `waits_on` lists the missing inputs
(`work/words.json`), `slot:<lane>` / `memory` when the inputs exist but the lane or the memory budget is full, or
`placement` while a slow placement (a remote probe) is still being computed.
In `dag` mode stages interleave; `check_sequence` then checks that each stage's events lie between its `start` and its
terminal event and that it starts only after its dependencies' terminal events. `work/schedule.json`
(`rushes.schedule/1`) holds the live per-stage lane, state, `waits_on`, start and end; `rushes status --json` (and so
`GET /api/takes/{take}/status`) adds `lane` and `waits_on` to every stage, for the GUI to draw lanes.

### What the graph gives (the owner's examples, all checked by tests on the derived graph)
- analyze and transcribe both need only ingest: they start together right after it.
- package reads the transcript through the EDL itself (it no longer needs captions' `words_out.json`) and the plan; it
  no longer waits for `out/qa.json`. thumbnails need the analysis, the package copy, the EDL, the words and the scan's
  redactions: they start long before the render.
- shorts reframe each Short from the master's own picture (`shorts.fit = "reframe"`, 0.3): they read the mezzanine
  that qa keeps for them and qa's verdict, so they follow qa. Choosing the Shorts before the master render needs the
  selection split into its own stage (a follow-up below); until then shorts are the one derivative after the gate.
- captions need the cut, the words, the analysis and the overlays that are live: with the default camera overlay
  (rounded) they run beside matte, skin and bokeh. With the cut-out style camoverlay needs the matte, so captions wait
  for it (a follow-up below removes that wait).
- With a remote worker, matte (and depth, and now speech recognition) runs on the `remote:` lane while this machine
  runs audio and captions on its CPU lane.

### Derivatives before the gate (amends 0007)
0007 said derived stages never run on a failed master. Preparing them early is now the default: package and thumbnails
run as soon as their inputs exist (shorts read the gate's mezzanine and follow qa). What 0007 protects still holds: qa runs on every master and a failed gate
fails the run; `rushes publish` refuses a run whose `out/qa.json` does not pass (it re-checks the master's hash); the
derivatives' own gates are unchanged. The cost is derived work wasted when the master then fails, seconds against
minutes saved on every passing run.

### Streaming the render: scope
In this change the render starts when every picture layer has finished and encodes the windows in order. Streaming,
where the render encodes piece *k* while the picture layers still work on piece *k + 1*, needs per-piece readiness (the
mezzanine manifest written per piece, the render consuming a queue) and is a follow-up, as are: camoverlay registering
its boxes before the cut-out alpha exists (so captions never wait for the matte), splitting shorts selection into its
own stage, and per-piece placement across lanes (half of a matte on the worker, half here).

### #23: models and the encoder are separate settings
`hardware.encode = "auto" | "cpu" | "vaapi" | "cuda" | "qsv" | "amf" | "videotoolbox"` picks the delivery encoder;
`hardware.accel` keeps picking model backends. `auto` takes the best *working* local encoder from the encoder probe
cache (VAAPI on an AMD iGPU), whatever `hardware.accel` says; a named encoder that is not working falls back to the CPU
encoder with a log line. Encoder output may differ bit for bit (0011): gates compare measured quality.

### #10: speech recognition is a worker family
The `asr` port (`asr/faster-whisper`, backends `cuda`, `cpu`) runs faster-whisper behind the normal engine selection,
so `RUSHES_REMOTE_URL` sends it to a worker that offers CUDA, with the normal busy policy and CPU fallback, and
`hardware.accel = "cuda"` no longer logs "no CUDA device" on a machine whose worker has one. whisper.cpp and sidecar
transcripts stay local programs.

## Alternatives considered
- **A hand-written dependency table** next to `STAGE_NAMES`: quick, but it is a second copy of what the stages read and
  drifts the first time a stage gains an input. Rejected; the declarations are the inputs the cache already needs.
- **Infer the graph only from a recorded run**: no declarations to write, but a run only sees the stages and branches
  its profile takes, and the order would change with the last run. Rejected; the recorder checks declarations instead.
- **Processes instead of threads per stage**: isolation and no shared interpreter, but stages pass large in-memory
  state (engine sessions, the profile, the in-memory stage records) and spend their time in ffmpeg, ONNX Runtime and
  numpy, which release the GIL. Rejected for now; a stage that needs isolation can still use a subprocess engine.
- **An external workflow engine** (Snakemake, Prefect, Ray): mature, but a heavy dependency, often outside the licence
  rules (0003), and none of them knows the cache keys, the remote worker's busy policy or the memory rule. Rejected.

## Consequences
- A new stage must declare `needs` and `writes`; the two checks fail loudly when it reads or writes something
  undeclared.
- Logs of concurrent stages interleave (each line names its stage); the event stream stays well formed and names the
  lane of every stage.
- Wall time on a typical take drops by the longest independent branch (analyze or the picture layers beside the words
  layer); the per-stage peak memory rule (DESIGN 13) now applies to the sum of the running stages.
- Tests that assert a stage order run with `--serial`.

## Addendum to 0005 (2026-12-09): the take-level stage store
Stages whose result depends only on the take and their own key (ingest, analyze, transcribe: `share = True` in the
declaration) keep a copy of their outputs in `<take>/_rushes/.stages/<stage>/<key>/`: anchored to the take (a custom
`--out` does not move it) under a dot name that no profile can take and the GUI never lists as a profile. Saves go to
a private temporary folder under a per-stage lock (`rushes.cache.file_lock`: `flock` on POSIX, `msvcrt` on Windows)
and are renamed into place; the manifest records each file's size and SHA-256. A restore holds the same lock (a prune
never removes what it copies), accepts only strictly relative manifest paths, regular files and a manifest of this
stage and key, and walks every directory from the take folder down to each stored file, and below the run folder, through
descriptors opened without following links (POSIX). Windows has no such calls: it proves each opened file is the
plain file it checked (same file id, no reparse point) and re-checks every parent before each move, which leaves a
short window there against another process of the same user rewriting the run folder (one that can already write
the run folder's files directly). Backups of replaced files live in their own temporary folder, apart from the
staged tree. It hashes each
file while copying it into a private temporary tree, moves the files in only when every one matches, and undoes the
moves already made (restoring what they replaced) if a later one fails. A cache miss in a run folder first looks there: a stored result with the same stage key is copied in (never
linked: some writers truncate in place) and the stage counts as a cache hit (`note: take store`), with its files
recorded as produced under that key, so its consumers' keys are the same as in the profile that made it. Switching
profile on a take therefore never re-runs analyze or transcribe unless a key they read changed. The store keeps the
three newest keys per stage; `rushes cache gc` does not touch it (it is per take; deleting `_rushes/` clears it).
