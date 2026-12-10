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
