# qa

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## ffmpeg detectors (ebur128, blackdetect, freezedetect, silencedetect, signalstats, astats)

- **Tier:** core
- **Licence:** LGPL/GPL (subprocess)
- **Pinned:** `7.1.6`  **Update source:** `debian:ffmpeg`
- **Repo:** https://git.ffmpeg.org/ffmpeg.git  **Home:** https://ffmpeg.org/ffmpeg-filters.html
- **Install:** `apt install ffmpeg`
- **Used by:** qa  **Formats:** all  **Hardware:** cpu
- **Fallback:** n/a

Plus ffprobe stream checks and a per-platform spec check (resolution, fps, duration, size).

## VMAF / ffmpeg-quality-metrics

- **Tier:** core
- **Licence:** BSD-2-Clause-Patent (vmaf); MIT (ffmpeg-quality-metrics)
- **Pinned:** `vmaf v3.2.1; ffmpeg-quality-metrics 3.14.0`  **Update source:** `pypi:ffmpeg-quality-metrics`
- **Repo:** https://github.com/Netflix/vmaf  **Home:** https://github.com/Netflix/vmaf
- **Install:** `pip install ffmpeg-quality-metrics; libvmaf needs a non-Debian ffmpeg or the vmaf CLI`
- **Used by:** qa  **Formats:** all  **Hardware:** cpu, cuda
- **Fallback:** ffmpeg ssim/psnr

Debian ffmpeg lacks the libvmaf filter.

## gitleaks (secrets on OCR text)

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `v8.30.1 (Debian 8.16 is old)`  **Update source:** `github:gitleaks/gitleaks`
- **Repo:** https://github.com/gitleaks/gitleaks  **Home:** https://gitleaks.io
- **Install:** `release binary`
- **Used by:** scan  **Formats:** screen-tutorial, product-demo, gameplay, all  **Hardware:** cpu
- **Fallback:** detect-secrets (Apache-2.0, stale since 2024)

`gitleaks stdin --report-format json < ocr.txt`. TruffleHog is AGPL and verifies secrets over the network: exclude.

## Microsoft Presidio (PII on OCR text and transcript)

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `presidio-analyzer 2.2.366`  **Update source:** `pypi:presidio-analyzer`
- **Repo:** https://github.com/microsoft/presidio  **Home:** https://microsoft.github.io/presidio/
- **Install:** `pip install presidio-analyzer presidio-image-redactor; python -m spacy download en_core_web_lg`
- **Used by:** scan  **Formats:** all  **Hardware:** cpu
- **Fallback:** regexes

presidio-image-redactor can also blur detected regions.

## RapidOCR (+ Tesseract)

- **Tier:** core
- **Licence:** Apache-2.0 (RapidOCR); Apache-2.0 (Tesseract)
- **Pinned:** `rapidocr 3.10.1; tesseract 5.5.5 (Debian 5.5.0)`  **Update source:** `pypi:rapidocr`
- **Repo:** https://github.com/RapidAI/RapidOCR  **Home:** https://rapidai.github.io/RapidOCRDocs/
- **Install:** `pip install rapidocr onnxruntime`
- **Used by:** scan, screen, thumbnail-qa  **Formats:** all  **Hardware:** cpu, cuda, apple
- **Fallback:** tesseract-ocr (Debian)

ONNX, light. PaddleOCR 3.8 (Apache) more accurate but heavy.

## Caption / metadata lint (home)

- **Tier:** core
- **Licence:** Apache-2.0 (part of Rushes)
- **Pinned:** `built-in (v0.1)`  **Update source:** `none:rushes`
- **Repo:** this repository (rushes lint)
- **Install:** `part of Rushes`
- **Used by:** qa, package  **Formats:** all  **Hardware:** cpu
- **Fallback:** none

TRUE GAP. No open checker for caption CPS/line length, chapter rules (00:00, >=3, >=10 s), title<=100, description<=5000, tags<=500 chars, no < > in title/description, platform caption limits.

