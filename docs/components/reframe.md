# reframe

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## RF-DETR (Apache sizes) + MediaPipe + One-Euro smoothing

- **Tier:** core (flags: weights-separate)
- **Licence:** Apache-2.0 (Nano/Small/Medium/Large + segmentation); other sizes Roboflow Platform Model License
- **Pinned:** `rfdetr 1.13.1`  **Update source:** `pypi:rfdetr`
- **Repo:** https://github.com/roboflow/rf-detr  **Home:** https://rfdetr.roboflow.com
- **Install:** `pip install rfdetr mediapipe`
- **Used by:** reframe, shorts  **Formats:** vertical  **Hardware:** cpu, cuda, apple
- **Fallback:** MediaPipe face/pose only

Ultralytics YOLO is AGPL: plugin only. Crop path = detect -> One-Euro filter -> dead zone -> ffmpeg crop.

