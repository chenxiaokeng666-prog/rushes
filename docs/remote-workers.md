# Remote workers

Run Rushes' heavy engines (matting, depth, speech recognition and other model inference) on another machine's GPU over your local network,
for example a desktop with an NVIDIA card, while the edit itself runs on a small always-on box.

A remote worker is `python -m rushes.worker serve` on the GPU machine. On the machine that runs Rushes, set
`RUSHES_REMOTE_URL`: every engine that has a GPU backend then tries the worker first, as the backend
`remote:<backend>` (for example `remote:cuda`), and falls back to the local backends (CPU last) when the worker is
unreachable, busy or fails. Results, cache keys and gates are the same as for a local GPU run (ADR 0011).

This is a network exception to "`rushes run` makes no network call": with the variable set, the engine's inputs are
uploaded to the worker (for matting, a downscaled lossless proxy of each requested range; for other engines, whole
input files), and the token is sent over **plain HTTP** unless a TLS proxy is in front of it. Use it only with your own machine on a trusted local network (see Security notes below).

## Set up the worker (GPU machine)

1. Install the **same Rushes version** as the client, plus the GPU runtime. NVIDIA on Windows or Linux:

   ```bash
   uv venv --python 3.12 worker-venv
   uv pip install --python worker-venv rushes "onnxruntime-gpu[cuda,cudnn]"
   ```

   Do not install `onnxruntime` (CPU) into the same environment: the two packages overwrite each other. The worker
   loads the CUDA and cuDNN libraries from those pip wheels at start, so no system CUDA install is needed.
   Client and worker releases are deployed together. Protocol 3 requires the client and worker to use the same
   protocol major, and matte engine outputs are not cross-version compatible. In particular, dynamic BiRefNet
   batching intentionally changes the source-derived `matte/birefnet` manifest version. `rushes doctor` reports
   `worker matte/birefnet version X, client Y: update the worker` and keeps that engine local until the worker matches.
2. Fetch the models the engines need, on the worker: `rushes models fetch birefnet-portrait` (set `RUSHES_MODELS`
   to choose where they go). The model registry ships inside the package, so this works from any folder.
3. Create a token (at least 16 characters) in a file only the worker's user can read:
   `python -c "import secrets; print(secrets.token_hex(32))" > worker-token`.
4. Start it, bound to the LAN and limited to the client:

   ```bash
   python -m rushes.worker serve --host 192.168.1.20 --port 8792 --token-file worker-token \
       --allow-ip 192.168.1.10 --engines matte/birefnet --idle-exit 1800
   ```

   Add `asr/faster-whisper` to `--engines` (and `pip install "rushes[asr]"` on the worker) to transcribe there too:
   speech recognition is the `asr` engine family, so with the worker set it runs on its CUDA first and falls back to
   this machine like any other engine. Only faster-whisper goes out; whisper.cpp and sidecar transcripts stay local.
   While the worker transcribes or mattes, this machine runs the stages that do not need it (audio, captions) at the
   same time (ADR 0020).
5. Allow TCP 8792 **from the client's address only** in the host firewall. Never forward the port from your router.
   The worker speaks plain HTTP: keep it on a network you trust, or put it behind a TLS proxy.

## Use it (client)

```bash
export RUSHES_REMOTE_URL=http://192.168.1.20:8792
export RUSHES_REMOTE_TOKEN_FILE=~/.config/rushes/worker-token
rushes run ./take
```

`state.json` records the backend each stage used (`remote:cuda`) and any fallback (`{"from": "remote:cuda", "to":
"cpu", "kind": "unavailable"}`).

At run start, before ingest, Rushes plans matte, depth and faster-whisper ASR completely. A configured worker gets a
bounded cold-start window (`hardware.remote_cold_start_s`, 90 seconds by default) with exponential-backoff health
retries. If it answers inside that window, its GPU lane is used. The worker health manifest advertises which
registry models are actually fetched; Rushes resolves `model = "auto"` separately for the worker and each possible
local fallback, then verifies all of them. A worker missing its selected model is skipped with the worker-side fix
(`rushes models fetch <id>`), and the local lane is planned. A missing local model is fetched before ingest only when
`models.auto_fetch_core = true`; otherwise the run fails immediately with that same exact command. Model absence is
never first discovered after a heavy stage has started.

The resulting engine, concrete model, lane, candidates, decision and cold-start wait are in the `run_start` event and
`work/schedule.json`; `rushes status --json` and the serve status endpoint expose the same planned values. `rushes
doctor` reports the planned lane/model without starting a run and explains a worker model mismatch.

| Variable | Meaning |
|---|---|
| `RUSHES_REMOTE_URL` | `http(s)://host:port[/prefix]` of the worker, or of a proxy in front of it. Unset = no remote worker. |
| `RUSHES_REMOTE_TOKEN` / `RUSHES_REMOTE_TOKEN_FILE` | The shared token, or a file holding it. Never put it in a profile. |
| `RUSHES_REMOTE_FAMILIES` | Comma list of families to send, e.g. `matte,depth`. Default: every family whose engine has a GPU backend. |
| `RUSHES_REMOTE_PROBE_TIMEOUT` | Seconds to wait for the worker's health check (default 10). Raise it when a proxy wakes the GPU machine first. |
| `RUSHES_REMOTE_WAKE` | A command that wakes the worker's machine and starts the worker (Wake-on-LAN, a supervisor call). Run once when the worker does not answer; health is then retried. |
| `RUSHES_REMOTE_WAKE_TIMEOUT` | Seconds to keep retrying after the wake command (default 180). |
| `RUSHES_REMOTE_TINY_FRAMES` | Remote proxy-frame threshold for coalescing concurrently prepared short matte pieces into one job (default 48; `0` disables). |

With `hardware.accel = "auto"` (the default) a configured, healthy worker is used whenever it helps, also on a
machine without any GPU:

- A model stage goes to the worker first when the worker advertises a GPU backend for its engine that ranks at least
  as high as this machine's best backend (order: cuda, rocm, coreml, directml, openvino, mps, CPU last). A worker GPU
  that ranks below a local GPU comes after the local GPU, still before CPU.
- An engine this machine cannot run at all (its runtime or weights are missing here) is still chosen when the worker
  offers it. If the worker then refuses the job (busy, gone) and `hardware.remote_busy` is not `fail`, the stage
  runs this machine's own choice instead and records the move (`fallbacks`, a `remote_busy` notice naming it).
- A worker that is unreachable or refuses the token is logged once (`remote: worker not used (...); ... run locally`)
  and the run stays on this machine.
- The stage cache key records the same choice (a busy worker keeps its key from its last known health answer).
- When the worker is busy and the stage falls back to this machine (possibly to another engine, when the worker's
  engine cannot run here), the result is keyed by what actually ran, and the state record keeps the planned key as
  `planned_key`. While the worker stays busy (a gate answers 503, or the worker's health says `busy` because its
  `--busy-cmd` refuses jobs) a re-run is a cache hit (no CPU re-run every time); once the worker is free the stage
  runs again on it. A gate that refuses only `/v1/run` answers health normally, so a refused job is also kept as a
  busy mark next to the kept health answer (`remote-health/<id>.busy`) until its `retry_after` (300 s without one,
  at most 1 h) has passed; a job the worker runs clears it.
- Logged worker URLs never carry `user:password@`.
- `rushes doctor` probes the worker once with a short timeout (5 s per network step, no wake command unless
  `--wake-remote`, which can wait up to 600 s for the wake command plus `RUSHES_REMOTE_WAKE_TIMEOUT`) and
  shows each family it would run as `remote:<backend>` with the worker's GPU name and a speed estimate, or why the
  worker is not used (unreachable, refused token, busy) and the local plan. See [hardware.md](hardware.md#another-machines-gpu).

- The thumbnail cut-out (one matte per candidate still) stays on this machine while `matte.enabled = false`, unless
  this machine cannot run it (BiRefNet's runtime or model missing): then it goes to a worker that offers
  `matte/birefnet`.

`hardware.accel = "cpu"` keeps everything local. `hardware.accel = "cuda"` (or another model backend) uses the worker
only when it offers that backend.

Five profile keys control the worker per profile; the URL and the token stay in the environment, never in a profile:

| Key | Default | Meaning |
|---|---|---|
| `hardware.remote` | `"auto"` | `auto` uses the worker when `RUSHES_REMOTE_URL` is set. `off` keeps every engine on this machine, even with the variable set. |
| `hardware.remote_families` | `[]` | Families the worker may run, e.g. `["matte"]`. Empty = every family with a GPU backend. With `RUSHES_REMOTE_FAMILIES` also set, a family must be in both. |
| `hardware.remote_busy` | `"wait"` | What a run does when the worker is busy: `wait`, `fallback` or `fail` (see below). |
| `hardware.remote_wait_max` | `1800` | Seconds a run may wait in total for a busy worker before it falls back. |
| `hardware.remote_cold_start_s` | `90` | Seconds run preflight retries unavailable health checks before it plans local lanes; `0` makes one attempt. |

### When the worker is busy

A worker is busy when its `--busy-cmd` refuses a job, or when a GPU gate in front of it answers HTTP 503 or 429 with
a `Retry-After` header, a `retry_after` field or an error that names "busy" (for example `{"error": "pc_busy",
"reason": "...", "retry_after": 300}`). A gate may also refuse the health check while busy. A busy worker is up, so
the wake command is not run. `hardware.remote_busy` decides what happens:

- `wait` (the default) tries again until the worker is free, for at most `hardware.remote_wait_max` seconds in total
  per run. Each try sends `X-GPU-Wait: <seconds left>`, so a gate that supports the header queues the request until
  the GPU is free. A worker that answers busy at once is asked again after its `retry_after` (or after 60 s). Every
  wait is a progress event ("waiting for the remote worker (busy: ...); retry in 300 s, up to 1500 s more"). When the
  time is up, the run falls back as with `fallback`, and later stages of the same run do not wait again.
- `fallback` runs on this machine at once, but loudly:
  - a `WARNING` line in the log;
  - a progress event;
  - a `remote_busy` entry under the stage's `notices` in `state.json`, which qa repeats in `qa.json` (`notices` and
    `info.engine_notices`). The entry has the reason, the seconds waited, the frames and an estimate of the local
    time at the engine's DESIGN 13 budget, for example "about 2.5 min". It is a budget: a real CPU can be much slower.
- `fail` stops the stage with `engine_unavailable`, a "remote worker busy" message and the fix. Nothing runs on this
  machine.

Why `wait` is the default: a worker is configured because the GPU is wanted, and a busy GPU is usually free again soon.
Without a wait, a heavy engine such as BiRefNet silently becomes hours of CPU work that holds the machine. With a
bounded wait, an unattended run still finishes.

A few details:

- **Queue time counts.** When a gate holds a request in its queue (`X-GPU-Wait`), the time until it answers counts
  against `hardware.remote_wait_max`. Rushes measures it as the time to the answer's headers, because no answer says it
  was queued. Later tries send only the seconds still left.
- **No estimate at selection.** When the worker is already busy at the health check (the engine is chosen without it),
  the notice has no frame count and no time estimate. The stage has not built a request yet.
- **Only Ctrl-C stops a wait.** A wait can only be interrupted with Ctrl-C; the run then stops like any interrupted
  run, and finished stages stay cached.

The policy is never part of a stage key. It changes when and where a result is made, not the result (the backend class
is in the key already). Changing it never re-runs a finished stage. A busy worker never changes a key either:

- Computing a key asks the worker's health once and never waits or fails.
- When the worker answers busy, its last health answer stands in for it. That answer is kept in the user cache
  folder, under `remote-health/`, one small file per worker URL, holding the engines, versions, machine label and GPU
  memory, never the token.
- So a finished GPU stage stays a cache hit while the worker is busy. This holds under every policy, including
  `model = "auto"`, which resolves against the worker's GPU memory.
- The kept file is private to the user (mode 0600). Rushes ignores it once it is more than 30 days old, or when it is
  not a well-formed answer.
- With no answer kept yet (a fresh cache folder), the busy worker still counts as a GPU backend in the key. An engine
  with `model = "auto"` can then still miss: without the worker's GPU memory, `auto` resolves as for an unknown GPU,
  which gives a different model and so a different key. The stage then runs and follows `hardware.remote_busy`
  loudly (it waits, or falls back with a notice, or fails).
- A kept answer can be stale. Suppose the worker's GPU was swapped while it was busy. Until the worker answers again,
  keys still see the old GPU: they stay the same as before (consistent, even if the model they name no longer fits),
  and a stage that runs meanwhile follows the policy loudly. The first health answer after that brings the keys up
  to date.

## Worker options

| Option | Default | Meaning |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, `8792` | Address to bind: the worker machine's LAN address (never a public one). |
| `--token-file` | required | The shared token. |
| `--allow-ip` | any | Only these client addresses (repeatable). Add `127.0.0.1` for a local supervisor's health check. |
| `--engines` | all core engines | Engine ids to offer. Plugins are never served. |
| `--busy-cmd` | none | Run before every job, and again once the job holds the GPU (it may have waited behind another one): a non-zero exit refuses the job (its first output line is the reason) and the client falls back. Use it to keep the GPU for games or other work. |
| `--idle-exit` | `0` (never) | Exit after this many seconds without a request, so a supervisor can start the worker on demand. |
| `--max-blob-gb` | `20` | Uploaded input files kept for reuse, completed and in-progress uploads together; the oldest are evicted first, and a file larger than the store is refused. |
| `--max-inflight` | `2` | Requests allowed to decode/encode or transfer concurrently. GPU model calls stay bounded and ordered by the inference gate; values below 2 are raised to 2. |
| `--root` | `<user cache>/rushes/worker` | Work folder: `blobs/` (inputs by sha256) and `jobs/` (one folder per job, deleted after the client fetches the result, or after an hour). |

`GET /v1/health` includes `machine`, the GPU's name when `nvidia-smi` can read it; `rushes bench` uses it to label
`remote:<backend>` rows (never a host name or address). It also includes `device_memory_gb`, the total memory of the
GPU per backend it offers (`null` when unknown), which the client uses to resolve `"auto"` parameters (below).

`GET /v1/ping` needs no token and returns `{"ok": true}`: use it for supervisor health checks.

## How it works

- **Same engine, same version.** The worker runs Rushes' own in-process engine. The client checks the engine id and
  its version (part of the cache fingerprint) against the worker's `/v1/health` before it sends anything. A different
  version is treated as "not offered".
- **`"auto"` is resolved by the client, for the worker's GPU.** An engine parameter such as `matte.params.model =
  "auto"` becomes a concrete value before the request is sent: the engine's own rule is applied to the device memory
  the worker reports in `/v1/health` (BiRefNet: 10 GB or more picks `portrait`, 24 GB or more `hr-matting`). The
  concrete value is what the worker runs, what the cache keys hold and what `state.json` records under `resolved`, so
  two workers with different GPUs never share a cache entry. A worker that does not report its memory (an older
  version) gets the engine's unknown-memory choice (BiRefNet: `general-lite`); update it, or name the model.
- **Matting sends a proxy, not the rush (protocol 3).** For `matte/birefnet` the client decodes only the requested
  range (plus the temporal overlap), squashes each frame to the model's square input (1024 x 1024, or 2048 x 2048
  for `hr-matting`) exactly as a local run does, and writes it losslessly (FFV1). The worker infers each frame and
  returns the low-resolution alpha (1024 px wide, 16-bit FFV1). The client then lifts it onto its own
  full-resolution frames: guided upsample, temporal filter, feather, encode. So the worker never decodes, filters or
  encodes 4K and the GPU is never left waiting on its CPU. On the 4K NASA interview, a 124-frame piece moves about 62 MB up (the proxy; 150 MB for 10 s) and
  about 4 MB down (the low-resolution alpha). Protocol 1 uploaded the whole 6.3 GB source file and downloaded the
  4K alpha (about 45-70 MB for the same piece).
- **Pieces overlap without changing pixels.** The client keeps the current piece plus at most two pieces ahead,
  bounded by `RUSHES_MATTE_BUDGET_MB` using each piece's in-flight frame count x source resolution. Thus upload and
  worker inference for piece N+1 can run while piece N is lifted, temporally filtered, feathered and encoded locally.
  Results are consumed in EDL order. Concurrent tiny pieces below `RUSHES_REMOTE_TINY_FRAMES` share one worker job and
  are split before the unchanged per-piece post-processing, so temporal state never crosses a cut. Any error cancels
  the other jobs.
- **Worker inference is batched and overlapped.** At least two requests may be in flight: their proxy decode,
  preprocessing, result encode and network transfer run around a single bounded model gate. A model that accepts a
  batch receives several ordered frames per call (`RUSHES_MATTE_BATCH`; otherwise 4 frames by default, 8 on a GPU
  with at least 24 GB). The worker advertises that limit and its frame-memory budget; before a request runs the client
  and worker derive the same effective width from those settings and the resolved model/source geometry. Batch
  boundaries restart at every piece, including pieces sharing one transport job. The batch is a performance setting,
  not part of the result: CUDA kernels differ per batch shape, so alpha may differ at the ULP level between widths
  (measured within one 8-bit code), and the range cache treats every width as the same result (it is not in the
  engine fingerprint). The requested width is recorded in `state.json` as `engines[].cache_material.inference_batch`
  and the widths the worker actually used as `engines[].worker_inference_batches`, for diagnostics only. Precision,
  model and stride stay in the key. A fixed-batch ONNX export safely falls back to one-frame calls.
- **CUDA precision is explicit and guarded.** `matte.params.precision = "auto"` resolves to fp16 on a CUDA worker
  that advertises `onnxconverter-common`, otherwise fp32; the concrete precision and converter version enter the
  range-cache fingerprint and are recorded in `state.json`. The worker caches the converted ONNX beside the
  source model by source SHA and converter version. On its first frame it compares fp16 with a low-memory CPU fp32
  reference (avoiding two resident CUDA sessions) and falls back to fp32 CUDA when the mean drift exceeds 0.5/255, the
  99.9th-percentile drift exceeds 4/255, any pixel drifts more than 64/255, or fp16 is not finite. `matte.params.cuda_algo` selects exhaustive or heuristic cuDNN search.
  `matte.params.trt = true` opts into TensorRT and its models-cache engine cache; leave it off unless minutes of
  first-build latency are acceptable. Verify the worker stream contains `onnxruntime providers`, `effective precision`,
  and `fp16 numerics check`, and verify `state.json` `engines[].cache_material.precision`.
- **Inputs once.** Files in a request are uploaded in chunks under their sha256 and reused by later requests, so an
  input (a whole file for other engines) is sent once even when it is processed in many ranges.
- **Results as files.** The worker returns the result with file references, the client downloads them into the
  engine's scratch folder, and the result then looks exactly like a local one (the range cache, trimming and stitching
  are unchanged).
- **Typed errors cross the wire.** `bad_input` and `failed` from the worker fail the stage as they would locally.
  Network errors, a refused token, a busy worker or `unavailable`/`oom` on the worker's GPU cancel concurrent matte
  peers and restart every piece on one local backend; the fallback is recorded and late remote results are discarded.
- **One health answer per process.** A process asks each worker configuration (URL, token, timeouts) for its health
  once and keeps the answer for the rest of the process, including "did not answer" after the wake command: a run
  probes and wakes a worker at most once, not once per cache key. The command line starts a new process per run, so
  this never goes stale there. A long-lived program that uses Rushes as a library (a service, a notebook) and wants a
  fresh answer after the worker came back or changed calls `rushes.engines.remote.reset_clients()`.
- **Only work that is needed.** A disabled stage's cache key never contacts the worker. The thumbnail cut-out is an
  independent portrait-matte consumer and may use a configured worker even when the full-video matte stage is off.
- **One model configuration on the GPU.** Jobs with the same engine, backend and params share the worker's model
  session (a run's pipelined pieces overlap); a job with a different configuration is told it is queued and waits,
  and on its turn the previous sessions are released before its own are built, so two configurations never compete
  for device memory. The worker log (stderr) has a line per job start and end with the GPU memory in use, and every
  engine log line (per-piece timings, the fp16 self-check) prefixed with the job id. A job that ends by cancellation
  (client request, lease expired, client disconnected) or an error releases the sessions when no other job shares its
  configuration, and logs the GPU memory after the release; a normal finish keeps them for the run's next piece.
- **The batch follows free GPU memory.** A desktop GPU's memory is shared with its owner's apps, and on Windows a
  batch that no longer fits does not fail: it spills into shared system memory and crawls (BiRefNet portrait fp16 at
  batch 4 ran at about 26 s a frame instead of 1.5 s with 15.8 of 16 GB in use). When a matte job starts on CUDA the
  worker reads the free device memory (`nvidia-smi --query-gpu=memory.free,memory.total`) and uses the largest batch,
  up to the client's, whose frames fit it plus what its own session already holds, less a 1024 MiB margin
  (`rushes.engines.matte.VRAM_MARGIN_MIB`). BiRefNet's estimate is about 2900 MiB a frame in fp16 and 5900 MiB in
  fp32 at 1024 px, four times that at 2048 px (`matte_birefnet.BATCH_FRAME_MIB`). Every job logs
  `inference batch N (requested M): F MiB free, ...`; a smaller batch, or not even one frame fitting, is also sent to
  the client as a warning event of the matte stage (once per change, not per piece). The model is never switched on
  the worker: that would change the result under the same cache key; choose `matte.params.model = "general-lite"` on
  the client when the GPU is that short.
- **A crawl halves the batch.** If inference stays slower than 5 s a frame for 30 s (`RUSHES_MATTE_SLOW_S_PER_FRAME`,
  `RUSHES_MATTE_SLOW_SUSTAIN_S` on the worker; the first call at each batch width is warm-up and not counted), the
  worker halves the batch for the rest of the job, down to 1, and sends the warning `matte on the remote GPU slowed
  to X s/frame (likely VRAM pressure: N MiB free); batch 4 -> 2`. Later jobs of the same session keep the smaller
  batch for 10 minutes. Each job logs `inference batches used: 4, 2` and sends them to the client for the stage
  record; the cache key does not change (see above).
- **Leases and cancellation.** A protocol-3 client gives every job an id and a 90-second lease, renewed every 5
  seconds (a client machine thrashing on memory once delayed its heartbeats past the old 20 s lease and failed a
  matte 135 s into a piece). Heartbeats failing for half the lease log a warning. When the worker ends a job because
  its lease expired and this client did not cancel it, the client leases the same request again under a new job id,
  up to twice, with a warning event each time; it never falls back to a local backend for this. Errors name their
  side: `worker ended the job: lease expired: no heartbeat for N s` (or `client request`, `client disconnected`), or
  `cancelled by this Rushes (<why>)`. Ctrl-C, SIGTERM, a run cancellation, a peer-piece error, or a broken streaming connection sends DELETE and
  trips the same cooperative cancel flag. Cancellation stops that run's heartbeats before DELETE, retries a failed
  DELETE once, and never cancels another run that shares the process-global client. Thus lease expiry remains the
  backstop when DELETE fails. It stops matte decode and inference no later than the current model call plus the
  lease-check interval.
- **Sleep.** On Windows the worker holds a "system required" power request while a job runs and releases it when the
  job ends, so the machine cannot sleep mid-job and an idle worker never keeps it awake. If it sleeps or the worker
  is stopped anyway, the broken connection counts as `unavailable` and the run falls back to local backends.

Protocol reference (version 3.0): see the module docstring of `rushes.engines.remote`. Client and worker must use the
same protocol major. A protocol 2 worker is refused at health with instructions to update it, and the run stays local.
Protocol compatibility does not override engine-manifest compatibility: install the same Rushes build on the client
and worker. A manifest mismatch is named by doctor/preflight and that backend is not selected.

## Measure it

`python -m rushes.matte_bench` runs one matte piece and prints seconds and frames per second per stage, the CPU
milliseconds per frame of the stages that run in Python threads (the same however busy the machine is), and the
bytes moved. `starved` is how long the model waited for its next input; near 0 means inference is the slowest step:

```bash
# on the client, through the worker (the worker's --busy-cmd still decides whether it takes the job)
RUSHES_REMOTE_URL=http://192.168.1.20:8792 RUSHES_REMOTE_TOKEN_FILE=~/.config/rushes/worker-token \
    python -m rushes.matte_bench take/main.mp4 --engine matte/birefnet --backend cuda --model portrait \
    --f0 900 --frames 124 --path remote
# on the GPU machine itself, the worker's half without the network (stops at once if --busy-cmd says busy)
python -m rushes.matte_bench main.mp4 --engine matte/birefnet --backend cuda --model portrait \
    --f0 900 --frames 124 --path split --busy-cmd "<the worker's busy command>"
```

Rows prefixed `worker` are the worker's own timings. `wall` is the elapsed time of the piece, and its fps is the
number that counts; the other rows are CPU seconds summed over threads.

## Security notes

- The token is compared in constant time, and every request except `/v1/ping` needs it.
- The worker checks a request's parameters against the engine's own params schema before it runs anything (an unknown
  key or a bad value is `bad_input`), and refuses a run request body over 8 MB (uploads go through the chunked blob
  endpoint, at most 256 MB a chunk).
- Request and result types are imported only from `rushes.*`. Result paths must stay inside the job folder, and the
  client refuses absolute paths or paths containing `..`.
- Bind to a LAN address, restrict `--allow-ip`, and add a firewall rule scoped to the client. On Windows, give the
  worker its own Python interpreter: existing "allow Python" rules created by firewall prompts otherwise open the port
  to the whole network. The firewall matches the interpreter's resolved path: when its folder is a junction or a
  symlink (uv-managed Pythons use one per minor version), name the resolved path in the rules too, and test from a
  second machine that the port is really closed.
- On a shared machine, use `--busy-cmd` so that the owner's games and applications always win.
