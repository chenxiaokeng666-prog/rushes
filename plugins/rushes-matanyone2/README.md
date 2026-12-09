# rushes-matanyone2

A Rushes `matte` engine that runs [MatAnyone 2](https://github.com/pq-yang/MatAnyone2) video matting out of process.
It is a separate, opt-in package: Rushes never depends on it, never imports it and never installs it.

## Licence: read this first

| Part | Licence | What it means |
|---|---|---|
| This wrapper (the code in this folder) | Apache-2.0 (`LICENSE`) | use it for anything |
| MatAnyone 2 code and weights (`matanyone2.pth`) | **S-Lab License 1.0, non-commercial** | non-commercial use and redistribution only; commercial use needs the authors' permission |
| SAM 3 (optional first-frame mask, `seed = "sam3"`) | SAM License (Meta, custom) | commercial use allowed, with a prohibited-use list; weights gated on Hugging Face |

**MatAnyone 2 is for non-commercial use.** That covers what you make with it: a matte, and a video whose
background effects used that matte, inherit the restriction. If you publish commercially (a monetised channel, client
work), use Rushes' default `matte/birefnet` (MIT) instead, or obtain permission from the MatAnyone 2 authors
(S-Lab, Nanyang Technological University; contacts in their `LICENSE.txt`).

The S-Lab License 1.0, as published with MatAnyone 2:

```
S-Lab License 1.0

Copyright 2023 S-Lab

Redistribution and use for non-commercial purpose in source and
binary forms, with or without modification, are permitted provided
that the following conditions are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in
   the documentation and/or other materials provided with the
   distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

In the event that redistribution and/or use for commercial purpose in
source or binary forms, with or without modification is required,
please contact the contributor(s) of the work.
```

### Where you see these terms

Python packaging has no install hook: a wheel cannot run code when pip, uv or pipx installs it, and a source build's
hooks run in an isolated environment whose output the installer hides. So the terms are not printed on install.
They are shown at first use instead, and recorded wherever the model's output goes:

- `rushes-engine-matanyone2 --fetch-weights` prints them and downloads nothing until you add `--accept-licence`;
- `rushes-engine-matanyone2 --licence` prints the full text; `--check` prints the terms the first time it runs;
- the first time Rushes loads the plugin on a machine (a run whose profile allows it, or `rushes bench` naming it),
  Rushes itself prints the terms on stderr, even with `RUSHES_QUIET=1` (once; a marker in Rushes' user cache, written
  even when stderr goes nowhere, such as a service or a redirected job: the banner and qa.json still carry the terms). The
  plugin's own protocol requests print nothing: Rushes captures their stderr;
- Rushes logs a one-line licence banner every time it loads the plugin, and copies the terms into the `plugins`
  block of every `qa.json` (and every `rushes bench` result) the engine took part in.

## Install

Into its own environment (it does not need Rushes installed alongside; it needs `ffmpeg` and `ffprobe` on PATH):

```bash
uv venv ~/.local/share/rushes-matanyone2 && . ~/.local/share/rushes-matanyone2/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128     # or the build for your GPU / CPU
uv pip install "rushes-matanyone2[model]"                                   # this wrapper + MatAnyone 2's runtime deps
echo "hatchling==1.27.0" > build-constraints.txt                          # MatAnyone 2 does not build with newer hatchling
uv pip install --no-deps --build-constraint build-constraints.txt \
  "matanyone2 @ https://github.com/pq-yang/MatAnyone2/archive/0079197acd6d16a741f71558809c06c586c579e0.zip"
rushes-engine-matanyone2 --fetch-weights --accept-licence                   # 141 MB, sha256-checked, from the v1.0.0 release
rushes-engine-matanyone2 --check                                            # cuda: available / cpu: available
```

MatAnyone 2 is installed with `--no-deps` because its own package metadata also pulls its GUI, demo and training
stack (PySide6, gradio, tensorboard, ...); the `model` extra lists what inference imports. Its build needs hatchling
1.27 (newer versions reject a duplicate file in its `force-include` table). Optional and unverified (not run in
Rushes' tests or benchmarks): SAM 3 for the first-frame mask with `seed = "sam3"` (`pip install git+https://github.com/facebookresearch/sam3`, then a Hugging Face login that accepted
Meta's licence, or a local checkpoint in `RUSHES_ENGINE_MATANYONE2_SAM3_CHECKPOINT`).

Put the environment's `bin` (`Scripts` on Windows) folder on PATH for Rushes, or link the one program into a PATH
folder: Rushes finds `rushes-engine-matanyone2` there.

## Use

```toml
# your profile
[plugins]
allow = ["matte/matanyone2"]     # the opt-in: without it Rushes refuses with licence_blocked

[matte]
engine = "matte/matanyone2"

[matte.params]
max_size = 1080                   # MatAnyone 2 works at a short side of at most 1080 px; the alpha comes back full size
```

| `matte.params` | default | meaning |
|---|---|---|
| `seed` | `auto` | first-frame mask. `auto`: Rushes mattes each range's first frame with its best built-in engine (BiRefNet, else MediaPipe) at that engine's own defaults (your `matte.params` are this plugin's and never reach it) and thresholds it at 0.5; `mask`: the image `seed_mask` names; `sam3`: SAM 3 (opt-in, unverified) |
| `seed_mask` | `""` | with `seed = "mask"`: a first-frame mask image (white = subject), a path relative to the take folder |
| `max_size` | 1080 | short side (px) MatAnyone 2 runs at; 0 = full size (about 22 GB of GPU memory at 2K) |
| `warmup` | 10 | first-frame refinement passes |
| `erode_dilate` | 10 | px kernel of the dilate-then-erode on the first-frame mask |
| `prompt` | `person` | SAM 3 text prompt |

Settings that are not profile values travel as environment variables named `RUSHES_ENGINE_MATANYONE2_*` (the only
ones besides PATH, locale and GPU variables that reach the plugin): `_HOME` (data folder; default
`~/.cache/rushes/plugins/matanyone2`, `%LOCALAPPDATA%\rushes\plugins\matanyone2` on Windows), `_WEIGHTS` (the
`.pth` file), `_SAM3_CHECKPOINT`.

Benchmark it against the default engine on your machine:

```bash
rushes bench matte --clip clip.mp4 --engines matte/birefnet matte/matanyone2 --seed-mask first-frame.png
```

## How it works

Rushes starts `rushes-engine-matanyone2` once per frame range, writes one JSON request line and reads JSON lines back
(the subprocess engine protocol, version 1: `manifest`, `probe`, `run`). For a run the plugin decodes the range with
ffmpeg on exactly the frame grid Rushes renders on, takes the first-frame mask Rushes hands it (or asks SAM 3 for the best `person`, with `seed = "sam3"`),
runs MatAnyone 2 as its own inference script does (warm-up on the first frame, then frame by frame with its memory),
and writes the alpha as an FFV1 16-bit greyscale file in the job folder. A GPU failure is reported as `unavailable`,
so Rushes moves on to the next backend (CPU last; slow, but it works).
