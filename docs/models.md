# Model weights

Rushes never hosts weights. `components/registry.yaml` (the `models:` list) points each model at its upstream release
file with a sha256 and a size. Downloading is a separate, explicit step; `rushes run` never touches the network.

```
rushes models list                  # id, tier, licence, size, status (fetched | missing | unavailable)
rushes models fetch --core          # every missing model of the core set (about 400 MB), with progress
rushes models fetch <id>            # download, verify size and sha256, then atomically move into place
rushes models fetch <id> --accept-licence   # plugin-tier (non-permissive) models only
rushes models path <id>             # the verified local file; exit "missing_tool" with the fetch command if absent
```

Store: `$RUSHES_MODELS`, else `<user cache>/models/<id>/` (`$XDG_CACHE_HOME/rushes/models` on Linux).

## The core set

A fresh install has no models. The **core set** (`core_set: true` in the registry) is the permissively licensed
models a default run uses: face finding (`yunet`, `mediapipe-face-detector`), face landmarks
(`mediapipe-face-landmarker`), the MediaPipe segmenters (21 MB together) and the word aligner the built-in profiles'
filler and false-start cuts need (`wav2vec2-base-960h-onnx`, 378 MB; it also needs the `align` extra). About 400 MB in
all. `rushes models fetch --core` fetches all of them, and `rushes doctor` prints that command while any is missing
(and whether filler cuts can run).

`rushes run` still never downloads by default (runs stay offline-safe). When a stage degrades because a model is
missing (analyze finds no face engine; transcribe cannot align the words for filler cuts; the thumbnail cut-out has no
BiRefNet model and no remote worker offers it),
the run logs one `WARNING` per run naming the command, and emits a `notice` event (`kind`, `message`, `fix`,
`models`) the GUI can show with a fix button. To fetch instead, set `models.auto_fetch_core = true` in the profile:
the model is fetched on first need (verified as usual, with progress events), permissive models only. That covers the
core set and the thumbnail cut-out's BiRefNet model (`birefnet-general-lite`, 224 MB, not in the core set).

A wrong hash or size stores nothing (`stage_failed`). A plugin-tier model is refused without `--accept-licence`
(`licence_blocked`). If upstream removes a file, the entry is marked `unavailable: true` and engines report
`unavailable` instead of failing mid-run.

| id | licence | tier | size |
|---|---|---|---|
| mediapipe-selfie-multiclass | Apache-2.0 | core | 16 MB |
| mediapipe-selfie-segmenter | Apache-2.0 | core | 0.2 MB |
| yunet | MIT | core | 0.2 MB |
| mediapipe-face-detector | Apache-2.0 | core | 0.2 MB |
| mediapipe-face-landmarker | Apache-2.0 | core | 3.8 MB |
| birefnet-portrait | MIT | core | 973 MB |
| birefnet-general-lite | MIT | core | 224 MB |
| birefnet-hr-matting | MIT | core | 1.1 GB |
| video-depth-anything-small-onnx | Apache-2.0 | core | 117 MB |
| video-depth-anything-small | Apache-2.0 | core | 116 MB |
| depth-anything-v2-small | Apache-2.0 | core | 99 MB |
| wav2vec2-base-960h-onnx | Apache-2.0 | core | 378 MB |

Deliberately not registered: rembg's default `u2net` and `bria-rmbg` (non-commercial), and Video Depth Anything
Base/Large (CC-BY-NC-4.0). Video Depth Anything publishes PyTorch weights only; Depth Anything V2 Small has an ONNX export.

## Text model tier

Plan (chapters, topic), package (titles, description lead, tags) and thumbnail text use language models as an
optional tier, never as a requirement (ADR 0002). Rules always run first and always give a result; a model may then
propose, tier by tier, and code validates every proposal:

1. **Rules.** Chapter titles, the topic and the title are real transcript phrases (see
   [plan](stages/plan.md#rules-titles-are-real-phrases)), else `Part <n>` / `Untitled video`.
2. **Local.** A local OpenAI-compatible server: llama.cpp `llama-server`, Ollama, vLLM or LM Studio. With
   `llm.provider = "auto"` (the default) Rushes looks for one on the loopback interface: `llm.base_url`, then
   `llm.local_urls` (`127.0.0.1` ports 8080, 11434 and 1234). Detection is one `GET <url>/models` per candidate,
   waits at most `llm.detect_timeout` (0.5 s), is cached for 5 minutes (one run sees one answer) and never probes
   another machine. Only a well-formed OpenAI-compatible model list (`{"data": [{"id": ...}]}`, at least one model)
   counts, so another service on one of those ports is ignored. The first detection in a run logs the server's URL
   and model id, so you can see where transcripts go. In agent sessions (`RUSHES_AGENT_GUARD=1`) there is no
   detection: a local model is used only when the profile names it (`llm.provider = "openai-compatible"`). The local tier
   uses `llm.local_model`, else the first model the server lists. It never reads `llm.api_key_env` and sends no
   authorization header.
3. **Hosted.** `openai` or `anthropic`, only when `llm.provider` names one (the key comes from the environment
   variable named in `llm.api_key_env`, or the SDK's own login). A detected local server is still asked first.

A proposal that fails its checks (schema, ids, phrase and length rules, lint) gets one repair round, then the next
tier is asked; with no valid proposal the rules result stands. A local endpoint is probed before each request, so a
server that is down costs at most `llm.detect_timeout`, not `llm.timeout`. `plan.json` `text_tier` and `copy.json`
`text_tier` / `title_source` / `thumb_source` record which tier produced the text and why, and the stages emit
`decided` events with the same.

| Setting | Effect |
|---|---|
| `llm.provider = "none"` | rules only, no probe |
| `llm.detect = false` | no loopback detection (an explicit `openai-compatible` endpoint still works) |
| `RUSHES_LLM_DETECT=0` | no detection for this process (the test suite and CI set it) |
| `llm.provider = "openai-compatible"` | the server at `llm.base_url` (any host you name) |
| `plan.llm = false`, `package.llm = false` | that stage keeps its rules text |
| `llm.thinking = true` | let a reasoning model think first (off by default: requests send `chat_template_kwargs.enable_thinking = false`, so Qwen3-style models on llama.cpp or vLLM answer directly instead of spending `llm.max_tokens` on reasoning; a reasoning-only reply is reported as such and falls through) |

A small instruct model is enough for chapter titles and title variants; for example, llama.cpp:

```
llama-server -m <model>.gguf --host 127.0.0.1 --port 8080
rushes run <take> --profile talking-head          # detected; plan.json text_tier says "local"
```
