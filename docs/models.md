# Model weights

Rushes never hosts weights. `components/registry.yaml` (the `models:` list) points each model at its upstream release
file with a sha256 and a size. Downloading is a separate, explicit step; `rushes run` never touches the network.

```
rushes models list                  # id, tier, licence, size, status (fetched | missing | unavailable)
rushes models fetch <id>            # download, verify size and sha256, then atomically move into place
rushes models fetch <id> --accept-licence   # plugin-tier (non-permissive) models only
rushes models path <id>             # the verified local file; exit "missing_tool" with the fetch command if absent
```

Store: `$RUSHES_MODELS`, else `<user cache>/models/<id>/` (`$XDG_CACHE_HOME/rushes/models` on Linux).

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
