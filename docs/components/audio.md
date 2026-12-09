# audio

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## DeepFilterNet3

- **Tier:** core
- **Licence:** MIT OR Apache-2.0 (code and weights)
- **Pinned:** `v0.5.6 (2023-08; repo active 2026-11)`  **Update source:** `github:Rikorose/DeepFilterNet`
- **Repo:** https://github.com/Rikorose/DeepFilterNet  **Home:** https://github.com/Rikorose/DeepFilterNet
- **Install:** `release binary deep-filter or pip install deepfilternet`
- **Used by:** audio  **Formats:** all  **Hardware:** cpu, cuda
- **Fallback:** ffmpeg arnndn (RNNoise, BSD-3) / GTCRN ONNX (MIT; weights licence unstated)

~22x real time on one desktop core. No permissive CPU successor beats it (DPDFNet is NC-ND).

## ffmpeg voice chain (highpass, adeclick, deesser, acompressor, alimiter)

- **Tier:** core
- **Licence:** LGPL/GPL (subprocess)
- **Pinned:** `7.1.6`  **Update source:** `debian:ffmpeg`
- **Repo:** https://git.ffmpeg.org/ffmpeg.git  **Home:** https://ffmpeg.org/ffmpeg-filters.html
- **Install:** `apt install ffmpeg`
- **Used by:** audio  **Formats:** all  **Hardware:** cpu
- **Fallback:** LSP Plugins via lv2apply / ffmpeg lv2 (LGPL-3, plugin)

No mature open dedicated mouth-click / breath / plosive tool exists; adeclick + expander + 80-100 Hz highpass.

## LSP Plugins

- **Tier:** plugin
- **Licence:** LGPL-3.0
- **Pinned:** `1.2.21 (Debian trixie)`  **Update source:** `debian:lsp-plugins`
- **Repo:** https://github.com/lsp-plugins/lsp-plugins  **Home:** https://lsp-plug.in
- **Install:** `apt install lsp-plugins-lv2 lilv-utils`
- **Used by:** audio  **Formats:** all  **Hardware:** cpu
- **Fallback:** ffmpeg filters

Run via `lv2apply -i in.wav -o out.wav <URI>`; user-installed.

## pedalboard (Spotify)

- **Tier:** plugin (flags: gpl)
- **Licence:** GPL-3.0
- **Pinned:** `0.9.26`  **Update source:** `pypi:pedalboard`
- **Repo:** https://github.com/spotify/pedalboard  **Home:** https://spotify.github.io/pedalboard/
- **Install:** `optional plugin, run as a separate script`
- **Used by:** audio  **Formats:** all  **Hardware:** cpu, apple
- **Fallback:** ffmpeg

Best Python audio graph and VST3 host, but GPL: never import from the core.

## ffmpeg-normalize

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `v1.46.2`  **Update source:** `pypi:ffmpeg-normalize`
- **Repo:** https://github.com/slhck/ffmpeg-normalize  **Home:** https://github.com/slhck/ffmpeg-normalize
- **Install:** `pip install ffmpeg-normalize`
- **Used by:** audio  **Formats:** all  **Hardware:** cpu
- **Fallback:** own loudnorm two-pass

161 releases. Per-profile targets: -14 LUFS YouTube/Shorts reference, -16 for speech-heavy long form.

## pyloudnorm

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `0.2.0`  **Update source:** `pypi:pyloudnorm`
- **Repo:** https://github.com/csteinmetz1/pyloudnorm  **Home:** https://github.com/csteinmetz1/pyloudnorm
- **Install:** `pip install pyloudnorm`
- **Used by:** roadmap (v0.1 measures loudness with ffmpeg ebur128)  **Formats:** all  **Hardware:** cpu
- **Fallback:** ffmpeg ebur128

In-process LUFS for gates.

## silero-vad

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `v6.3`  **Update source:** `pypi:silero-vad`
- **Repo:** https://github.com/snakers4/silero-vad  **Home:** https://github.com/snakers4/silero-vad
- **Install:** `pip install silero-vad`
- **Used by:** roadmap (v0.1 uses word timings and ffmpeg silencedetect)  **Formats:** all  **Hardware:** cpu
- **Fallback:** ffmpeg sidechaincompress keyed on the voice

Ducking = VAD mask -> smoothed gain envelope (attack ~50 ms, release 300-500 ms, -12 to -18 dB) applied with ffmpeg volume=eval=frame. More robust than sidechaincompress when the voice has bleed.

## python-audio-separator (Demucs/Roformer)

- **Tier:** plugin (flags: weights-separate)
- **Licence:** MIT (code); model weights vary (check per model)
- **Pinned:** `v0.49.1`  **Update source:** `pypi:audio-separator`
- **Repo:** https://github.com/nomadkaraoke/python-audio-separator  **Home:** https://github.com/nomadkaraoke/python-audio-separator
- **Install:** `pip install "audio-separator[cpu]"`
- **Used by:** audio  **Formats:** gameplay, podcast, vlog  **Hardware:** cpu, cuda, rocm, apple
- **Fallback:** none

Plugin because weight licences vary per model.

