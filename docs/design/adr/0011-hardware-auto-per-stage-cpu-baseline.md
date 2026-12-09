# 0011: Hardware is chosen per stage with a live probe and CPU fallback; CPU is the tested baseline; hardware never changes the result's meaning

## Status
Accepted (v0.1), extended to engines by this record.

## Date
2026-12-09

## Context
Users run NVIDIA (CUDA, NVENC), AMD (ROCm, Vulkan, VAAPI, AMF), Intel (QSV, VAAPI, OpenVINO) and Apple (Metal, CoreML,
VideoToolbox) machines, or none. Encoders that ffmpeg lists may fail to open; ROCm on new consumer chips is young; CI
has only CPUs.

## Decision
- `hardware.accel = "auto"` (default) resolves per **Stage** to the first **Backend** in the **Engine**'s preference
  list that is installed and passes a live probe (a 0.2 s test encode; a one-tensor inference), cached per tool build.
  A run-time failure on a GPU **Backend** retries once on the next, CPU last, and records the fallback in the stage's
  **Decision**.
- Hardware selects the **Backend**, never the **Engine** or its parameters: the same **Profile** gives the same edit, the
  same captions and the same gates on any machine. (An `engine = "auto"` fallback by *availability* is allowed, follows
  a fixed documented order, and is recorded.)
  One recorded exception: `matte.params.model = "auto"` picks the BiRefNet model from the backend and GPU memory,
  since the heavier models do not fit smaller machines; it is resolved once per run, shown by `rushes doctor` and
  overridden by naming a model (ADR 0009, addendum 2026-12-09).
- CPU is the only backend CI tests end to end. Each GPU family gets a smoke test in a nightly or manual workflow on
  available runners, and `rushes doctor --json` output from users is the compatibility matrix.
- Memory is a resource like compute: `hardware.max_memory_gb` (default: 60 % of RAM) bounds parallel workers per stage,
  using per-engine memory estimates from the manifest (the predecessor pipeline was repeatedly OOM-killed by fixed
  worker counts).
- ONNX Runtime execution providers are the default route for permissive vision models (CUDA, ROCm/MIGraphX, DirectML,
  CoreML, OpenVINO, CPU); PyTorch devices are for plugins.

## Alternatives considered
- **Per-run single accelerator**: simpler, but mixes badly (VAAPI encode + CPU matting is a common best combination).
  Rejected.
- **Pick the engine by hardware** (MatAnyone on CUDA, BiRefNet elsewhere): results would depend on the machine. Rejected.

## Consequences
- `rushes doctor` prints the per-stage plan and is the first command in every tutorial and agent skill.
- Encoder output may differ bit-for-bit across backends; gates compare measured quality, not hashes.

## Addendum (2026-12-09): remote workers are a backend, and a network exception
A **Backend** may live on another machine: with `RUSHES_REMOTE_URL` set, an in-process engine with a GPU backend gets
a `remote:<backend>` backend first (`rushes.engines.remote`, served by `python -m rushes.worker serve`), and the normal
fallback moves to local backends, CPU last, when the worker is unreachable, busy or fails; the fallback is recorded.
A remote GPU result counts as the `gpu` backend class. Hardware still never changes the result's meaning: the worker
runs the same engine version, and `"auto"` parameters are resolved by the client against the device memory the
worker's health reports (`device_memory_gb`), so the request, the cache keys and the stage record name the concrete
model (unknown memory takes the engine's unknown-memory rule). A disabled stage's key holds no engine, and a run asks
(and wakes) each worker at most once.

This is the second exception to "`rushes run` makes no network call except a configured LLM endpoint" (DESIGN 8.1,
12): it is configured only in the environment (the URL and token never go in a profile; `hardware.remote = "off"`
overrides the environment), it uploads the engine's inputs including whole rush files, and the token travels in plain
HTTP unless a TLS proxy is in front of the worker. The worker is meant for the user's own GPU machine on a trusted
LAN, bound to a LAN address with `--allow-ip` and a scoped firewall rule (docs/remote-workers.md).

A busy worker (owner using the GPU) follows `hardware.remote_busy`: `wait` (default, at most `hardware.remote_wait_max`
= 1800 s per run, with `X-GPU-Wait` and `retry_after`), then a loud fallback; `fallback` at once but loudly (WARNING,
progress event, a `remote_busy` notice with a budget-based time estimate in the stage record and qa.json); or `fail`
(`engine_unavailable`, no fallback). A silent multi-hour CPU fallback is never the outcome. The policy is not part of
any stage key: with the same backend class the result is the same (task K2, docs/remote-workers.md).
