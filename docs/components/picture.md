# picture

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## SAM 3

- **Tier:** plugin (flags: weights-separate)
- **Licence:** SAM License (Meta custom; commercial use allowed with prohibited-use list)
- **Pinned:** `HEAD 2026-12-08 (no tags)`  **Update source:** `github-commits:facebookresearch/sam3`
- **Repo:** https://github.com/facebookresearch/sam3  **Home:** https://ai.meta.com/sam3
- **Install:** `optional plugin; pip from git; weights gated on HF`
- **Used by:** matte  **Formats:** talking-head, vlog, podcast, gameplay, vertical  **Hardware:** cuda, rocm, cpu
- **Fallback:** MediaPipe selfie segmentation (Apache-2.0)

Text prompt "person" -> track. Custom licence, so plugin not core.

## MatAnyone 2

- **Tier:** plugin (flags: nc)
- **Licence:** S-Lab License 1.0 (non-commercial)
- **Pinned:** `v1.0.0`  **Update source:** `github:pq-yang/MatAnyone2`
- **Repo:** https://github.com/pq-yang/MatAnyone2  **Home:** https://github.com/pq-yang/MatAnyone2
- **Install:** `optional plugin, user-installed`
- **Used by:** matte  **Formats:** talking-head, vlog, podcast, gameplay, vertical  **Hardware:** cuda, rocm
- **Fallback:** BiRefNet-HR-matting per frame + temporal alpha smoothing (MIT)

Best open video matte (VideoMatte240K MAD 4.04 vs RVM portrait 10.89). 22 GB at 2K: run at ~1080p and upsample alpha.

## BiRefNet (via rembg)

- **Tier:** core
- **Licence:** MIT (code and weights)
- **Pinned:** `HEAD 2026-12-05 (no tags); rembg v2.0.90`  **Update source:** `pypi:rembg`
- **Repo:** https://github.com/ZhengPeng7/BiRefNet  **Home:** https://huggingface.co/ZhengPeng7/BiRefNet_HR-matting
- **Install:** `pip install "rembg[cpu]"  (or rembg[gpu] / rembg[rocm])`
- **Used by:** matte, thumbnail  **Formats:** all  **Hardware:** cpu, cuda, rocm, apple
- **Fallback:** MediaPipe selfie segmentation

Never use rembg's default bria-rmbg (CC BY-NC). Use -m birefnet-portrait / birefnet-hr-matting and -dc decontamination. No temporal variant, so video needs a deterministic alpha filter (home code).

## Video Depth Anything (Small)

- **Tier:** core (flags: weights-separate)
- **Licence:** Apache-2.0 (Small); Base/Large CC-BY-NC-4.0
- **Pinned:** `v1.3.1`  **Update source:** `github:DepthAnything/Video-Depth-Anything`
- **Repo:** https://github.com/DepthAnything/Video-Depth-Anything  **Home:** https://videodepthanything.github.io
- **Install:** `pip from git; fetch Small weights only`
- **Used by:** bokeh  **Formats:** talking-head, vlog, podcast  **Hardware:** cuda, rocm, cpu
- **Fallback:** flat blur of a clean background plate

Last commit 2025-10. Only the Small model is permissive; gate Base/Large behind an explicit NC flag.

## MediaPipe

- **Tier:** core
- **Licence:** Apache-2.0
- **Pinned:** `v1.3.0`  **Update source:** `pypi:mediapipe`
- **Repo:** https://github.com/google-ai-edge/mediapipe  **Home:** https://ai.google.dev/edge/mediapipe
- **Install:** `pip install mediapipe`
- **Used by:** skin, picture, thumbnail, shorts  **Formats:** all  **Hardware:** cpu, apple
- **Fallback:** OpenCV YuNet (rushes analysis)

Face landmarks + blendshapes for skin masks, expression picking and reframing.

## ONNX Converter Common

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `v1.16.0`  **Update source:** `pypi:onnxconverter-common`
- **Repo:** https://github.com/microsoft/onnxconverter-common  **Home:** https://github.com/microsoft/onnxconverter-common
- **Install:** `pip install onnxconverter-common`
- **Used by:** matte  **Formats:** all  **Hardware:** cuda
- **Fallback:** fp32 ONNX inference

Builds a keep-IO-types fp16 copy of BiRefNet once; the source hash, converter version and converted hash guard its cache.

## colour-science + ffmpeg lut3d (+ OpenColorIO)

- **Tier:** core
- **Licence:** BSD-3-Clause (colour); OCIO BSD-3-Clause
- **Pinned:** `colour-science 0.4.7; OpenColorIO v2.6.0`  **Update source:** `pypi:colour-science`
- **Repo:** https://github.com/colour-science/colour  **Home:** https://www.colour-science.org
- **Install:** `pip install colour-science opencolorio`
- **Used by:** grade  **Formats:** all  **Hardware:** cpu, vulkan
- **Fallback:** ffmpeg grayworld + colortemperature + eq

Pipeline = measure (face-patch white balance, luma) -> generate .cube with colour-science -> apply with ffmpeg lut3d. OCIO only when ACES/camera log footage is involved. Ship no third-party LUT packs (licences vary).

## Skin retouch (home, deterministic)

- **Tier:** core
- **Licence:** Apache-2.0 (part of Rushes, roadmap)
- **Pinned:** `n/a`  **Update source:** `none:rushes`
- **Repo:** this repository (rushes skin)
- **Install:** `part of Rushes`
- **Used by:** picture  **Formats:** talking-head, vlog, podcast  **Hardware:** cpu
- **Fallback:** off

TRUE GAP. Open retouch tools are generative (GFPGAN/CodeFormer, which change identity) or GUI. Frequency separation + Lab redness pull through a MediaPipe mask, faint by default.

## Gyroflow

- **Tier:** plugin (flags: gpl)
- **Licence:** GPL-3.0
- **Pinned:** `track releases`  **Update source:** `github:gyroflow/gyroflow`
- **Repo:** https://github.com/gyroflow/gyroflow  **Home:** https://gyroflow.xyz
- **Install:** `optional plugin (CLI binary)`
- **Used by:** stabilize  **Formats:** vlog, music-video  **Hardware:** cpu, vulkan, cuda, apple
- **Fallback:** ffmpeg vidstabdetect/vidstabtransform (vid.stab, GPL in the ffmpeg build, called as subprocess)

Gyro-data stabilization for action cams/phones; has a CLI. Optional.

