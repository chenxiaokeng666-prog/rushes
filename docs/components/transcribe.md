# transcribe

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## whisper.cpp

- **Tier:** core
- **Licence:** MIT (code); Whisper weights MIT
- **Pinned:** `v1.9.6`  **Update source:** `github:ggml-org/whisper.cpp`
- **Repo:** https://github.com/ggml-org/whisper.cpp  **Home:** https://github.com/ggml-org/whisper.cpp
- **Install:** `cmake -B build -DGGML_VULKAN=1 (or -DGGML_HIP=1 / -DGGML_CUDA=1 / Metal default on macOS) && cmake --build build`
- **Used by:** transcribe  **Formats:** all  **Hardware:** cpu, vulkan, rocm, cuda, apple
- **Fallback:** faster-whisper (MIT, PyPI faster-whisper 1.2.1) on CPU int8

The one ASR runtime with first-class backends on all four hardware profiles. Model large-v3-turbo.

## faster-whisper

- **Tier:** core
- **Licence:** MIT (code); Whisper weights MIT
- **Pinned:** `1.2.1`  **Update source:** `pypi:faster-whisper`
- **Repo:** https://github.com/SYSTRAN/faster-whisper  **Home:** https://github.com/SYSTRAN/faster-whisper
- **Install:** `pip install "rushes[asr]"`
- **Used by:** transcribe  **Formats:** all  **Hardware:** cpu, cuda
- **Fallback:** whisper.cpp, or a sidecar transcript.json

CTranslate2 backend; CUDA float16 or CPU int8. The Python-only ASR path (no compiler needed).

## Parakeet TDT 0.6B v3 via onnx-asr

- **Tier:** core (flags: weights-separate, attribution)
- **Licence:** MIT (onnx-asr); weights CC-BY-4.0
- **Pinned:** `v0.12.0`  **Update source:** `pypi:onnx-asr`
- **Repo:** https://github.com/istupakov/onnx-asr  **Home:** https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3
- **Install:** `pip install onnx-asr[cpu,hub]`
- **Used by:** transcribe  **Formats:** all  **Hardware:** cpu, cuda, rocm, apple
- **Fallback:** whisper.cpp

About 18x real time on CPU (self-reported), word timestamps by default, 25 European languages. Weights fetched, not vendored.

## WhisperX (alignment + diarization)

- **Tier:** core (flags: weights-separate)
- **Licence:** BSD-2-Clause (code); wav2vec2 align models vary; pyannote models gated
- **Pinned:** `v3.8.6`  **Update source:** `pypi:whisperx`
- **Repo:** https://github.com/m-bain/whisperX  **Home:** https://github.com/m-bain/whisperX
- **Install:** `pip install whisperx`
- **Used by:** transcribe, diarize  **Formats:** all  **Hardware:** cpu, cuda, rocm, apple
- **Fallback:** keep align.py

About 65 ms word-boundary error (TIMIT). PyTorch; ROCm via AMD gfx1150 wheels.

## CrisperWhisper (verbatim, fillers)

- **Tier:** plugin (flags: nc, weights-separate)
- **Licence:** code MIT; weights CC-BY-NC-4.0 (Nyra Health)
- **Pinned:** `v2.1.0`  **Update source:** `github:nyrahealth/CrisperWhisper`
- **Repo:** https://github.com/nyrahealth/CrisperWhisper  **Home:** https://huggingface.co/nyrahealth/CrisperWhisper
- **Install:** `optional plugin; user fetches weights`
- **Used by:** cut  **Formats:** talking-head, podcast, screen-tutorial  **Hardware:** cuda, rocm, cpu
- **Fallback:** gap heuristics over WhisperX/Parakeet timings + deterministic filler lexicon (rushes retakes stage)

Best filler/repeat recall and ~30 ms boundaries, but NC weights: never default, never vendored.

