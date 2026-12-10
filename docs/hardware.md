# Hardware

Rushes runs on CPU everywhere (that is what CI tests) and goes faster on any GPU. `[hardware] accel = "auto"` (the
default) picks, per stage, the fastest backend that is installed **and passes a live probe**, and falls back to CPU
automatically if a GPU path fails at run time. `rushes doctor` shows what was detected and what each stage will use.

```bash
rushes doctor                 # GPUs, ffmpeg hwaccels, encoders that work, missing core models, memory budget, the per-stage plan
rushes doctor --accel cuda    # what a forced backend would give you
rushes doctor --wake-remote   # also wake a sleeping remote worker (RUSHES_REMOTE_WAKE) before planning
rushes run ./take --hardware nvidia      # overlay a hardware preset
rushes run ./take --set hardware.accel=\"cpu\"
```

## Settings

| Key | Values |
|---|---|
| `hardware.accel` | `auto`, `cpu`, `cuda`, `rocm`, `vulkan`, `vaapi`, `qsv`, `amf`, `metal`, `videotoolbox`, `directml`, `openvino`: where models run |
| `hardware.encode` | `auto` (default), `cpu`, `cuda`, `vaapi`, `qsv`, `amf`, `videotoolbox`: the delivery encoder, apart from `accel` |
| `hardware.schedule` | `dag` (default: stages start as soon as their inputs exist) or `serial` |
| `hardware.parallel` | stages at once on the CPU lane; 0 (default) = a quarter of the cores, 1 to 4 |
| `hardware.codec` | `h264` (default, plays everywhere), `hevc`, `av1` |
| `hardware.quality` | CRF / CQ / QP scale, lower is better (default 20) |

Hardware presets (`src/rushes/data/profiles/hardware/*.toml`): `cpu`, `nvidia`, `amd`, `intel`, `apple`. They set
`accel` and a sensible ASR model size; `cpu` also sets `encode = "cpu"`, so the tested baseline never touches a GPU.

### Models and the encoder are separate

`hardware.accel` says where **models** run; `hardware.encode` says which **encoder** makes the master and the shorts.
With `encode = "auto"` the render takes the best encoder that passed this machine's probe, whatever `accel` says (an
encoder-only `accel` such as `vaapi`, the AMD and Intel presets, is tried first). So `accel = "cuda"`, set to send
models to a remote worker's NVIDIA card, still encodes with VAAPI on a box whose iGPU has it, instead of asking for
NVENC it lacks and falling back to the CPU. Name an encoder (`encode = "vaapi"`) to insist on it; one that fails its
probe falls back to the CPU encoder.

### Stages at once

Independent stages run at the same time, each on a lane: `cpu`, `gpu:<backend>` or `remote:<machine>` (ADR 0020,
[architecture](architecture.md#the-stage-graph-and-the-scheduler)). `hardware.max_memory_gb` (60 % of RAM, or of the
cgroup limit when Rushes runs in one) bounds the sum of the running stages' memory, not each stage alone. A stage
sent to a remote worker still claims its local fallback's memory unless `hardware.remote_busy = "fail"`. Lanes are per
backend, not per device: the VAAPI encoder lane and a ROCm or Vulkan model lane can run at the same time on one iGPU.

## Per-stage backends

| Stage | Backend family | Order tried with `auto` (CPU always last) |
|---|---|---|
| transcribe | whisper.cpp | CUDA, Vulkan, Metal, ROCm/HIP (whichever your build has), CPU |
| transcribe | faster-whisper (CTranslate2), the `asr` engine family | a remote worker's CUDA, CUDA (float16), CPU (int8) |
| render, shorts | ffmpeg encode | NVENC (`cuda`), VideoToolbox, QSV, VAAPI, AMF, then libx264 / libx265 / SVT-AV1 |
| picture (plugins), thumbnails, scan OCR | ONNX Runtime execution providers | CUDA, ROCm/MIGraphX, DirectML, CoreML, OpenVINO, CPU |
| picture plugins (roadmap) | PyTorch device | CUDA, ROCm (HIP), MPS, CPU |
| audio | ffmpeg filters, DeepFilterNet | CPU (real-time on one core) |

Encoders are probed with a 0.2 s test encode and the result is cached (`~/.cache/rushes/encoder_probe.json`): an
encoder that ffmpeg lists but the driver cannot open is never chosen. The cache is keyed on the ffmpeg build, which GPU
device nodes (`/dev/dri/renderD*`, `/dev/nvidia*`) your user can read and write, and your group ids, and it expires
after 7 days. So after `sudo usermod -aG render $USER` and a new login, the next run probes again and picks up VAAPI.
When a device node exists but your user cannot open it, `rushes doctor` says so and names the node's group, for
example `VAAPI / QSV unavailable: /dev/dri/renderD128 is not accessible (not in group render): sudo usermod -aG render
$USER, then log out and back in`.

## By vendor

| Vendor | Encode | ASR | Models | Install |
|---|---|---|---|---|
| NVIDIA | `h264_nvenc`, `hevc_nvenc`, `av1_nvenc` (RTX 40+) | faster-whisper CUDA, whisper.cpp `-DGGML_CUDA=1` | ONNX Runtime CUDA EP | `pip install "rushes[cuda]"` (CUDA 12 runtime libraries required) |
| AMD | VAAPI on Linux (`h264_vaapi`, `hevc_vaapi`, `av1_vaapi` on RDNA3+), AMF on Windows | whisper.cpp `-DGGML_VULKAN=1` or `-DGGML_HIP=1` | ONNX Runtime ROCm / MIGraphX | `pip install "rushes[rocm]"` (wheels from AMD's index; see ONNX Runtime docs) |
| Intel | QSV or VAAPI | whisper.cpp CPU / Vulkan / SYCL | ONNX Runtime OpenVINO EP | `pip install onnxruntime-openvino` |
| Apple | VideoToolbox | whisper.cpp (Metal by default), mlx-whisper (roadmap) | ONNX Runtime CoreML EP | `pip install "rushes[apple]"` |
| CPU | libx264, libx265, SVT-AV1 | faster-whisper int8, whisper.cpp | ONNX Runtime CPU | `pip install "rushes[asr]"` |

Windows DirectML: `pip install "rushes[directml]"`.

## Another machine's GPU

A box without a good GPU can send heavy engines (matting, depth, speech recognition) to a desktop's GPU on the same network: run
`python -m rushes.worker serve` there and set `RUSHES_REMOTE_URL` here. Engines try `remote:<backend>` first and fall
back to local backends. `hardware.remote = "off"` in a profile keeps that profile local even with the variable set, and
`hardware.remote_families` limits which families go out. See [remote-workers.md](remote-workers.md).

`rushes doctor` asks a configured worker's health once, with a 5 s timeout on each network step (connect, each
read; a slow answer can take longer in total) and without waking its machine, and plans with it. `--wake-remote` runs
`RUSHES_REMOTE_WAKE` and uses the configured probe timeout instead: that can take up to 600 s for the wake command
plus `RUSHES_REMOTE_WAKE_TIMEOUT` (default 180 s) of retries. A family the worker would run shows its backend, the worker and its GPU, and a speed
estimate from the DESIGN 13 budgets, instead of this machine's CPU estimate:

```text
remote worker: http://192.168.1.20:8792: ok (NVIDIA GeForce RTX 5080, 15.9 GB); offers matte/birefnet on cuda
per-stage plan:
  matte: matte/birefnet on remote:cuda (worker http://192.168.1.20:8792, NVIDIA GeForce RTX 5080)
    speed: about 1.5x real time (DESIGN 13 budget for a discrete GPU; not measured here)
```

A worker that is unreachable, refuses the token or is busy is named with the reason, and the plan below it is the
local one a run would fall back to. `rushes doctor --json` carries the same as `data.remote` (`state`: `none`, `ok`,
`busy`, `unreachable`, `refused`, `protocol`, `off` or `invalid`; `reason`, `worker`, `machine`, `engines`,
`device_memory_gb`) and, per remote family, `stage_plan.<family>.remote` and `.estimate`. The token and any
`user:password@`, query or fragment of the URL are never printed; a value that is not an http(s) URL is shown only as
"(not an http(s) URL)". Text the worker sends (its GPU name, a busy reason) is printed without control characters.

## Notes

- Debian/Ubuntu's ffmpeg builds include VAAPI, NVENC and QSV wrappers; the probe tells you which actually work.
- Debian's ffmpeg has no `libvmaf`; the informational VMAF score in qa needs a static ffmpeg build.
- HyperFrames motion graphics need Node 22.19 or newer (Debian 13 ships Node 20). `rushes doctor` says so plainly
  ("graphics: off, Node 20 is too old (need 22.19+)") and names `rushes tools install hyperframes`, which offers to fetch a
  pinned private Node (sha256-checked) into `<user data>/node/<version>`: `~/.local/share/rushes` on Linux,
  `$XDG_DATA_HOME/rushes` when that is set, or the folder `RUSHES_DATA` names. `--yes` fetches without asking.
  `RUSHES_NODE` still names any other Node. `data.graphics` (`on`, `reason`, `fix`) in `rushes doctor --json`.
- Heavy stages are memory-bounded by design (streamed ffmpeg filters, no per-pixel Python); a 4K master renders in a few
  GB of RAM.
- The per-stage memory budget (`hardware.max_memory_gb`, 0 = auto) is 60 % of the RAM Rushes may use: physical RAM, or
  the limit of its cgroup when that is lower (a container, a systemd slice). Rushes reads its cgroup v2 path from
  `/proc/self/cgroup` and takes the lowest `memory.max` or `memory.high` at that path and every parent. `rushes doctor`
  prints the budget and where it comes from (`host RAM` or the cgroup file).
