"""The model's licence terms, and the notice printed the first time the engine runs.

Why on first run and not on install: a wheel cannot run code when it is installed (PEP 427 has no install hooks;
pip, uv and pipx copy files and write entry points, nothing else), and a source build's hooks run in an isolated build
environment whose output installers hide. So the terms are shown at the first moment the plugin is used:

- ``rushes-engine-matanyone2 --fetch-weights`` refuses without ``--accept-licence`` and prints the terms;
- the first protocol request on a machine prints them to stderr and leaves a marker (``notice_marker()``);
- Rushes logs ``TERMS`` (the manifest's ``terms``) every time it loads the plugin, and copies them into the
  ``plugins`` block of every qa.json (and ``rushes bench`` result) that used it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

SPDX = "LicenseRef-S-Lab-License-1.0"
MODEL_LICENCE_URL = "https://github.com/pq-yang/MatAnyone2/blob/main/LICENSE.txt"

TERMS = (
    "MatAnyone 2 (code and weights) is under the S-Lab License 1.0: use and redistribution for NON-COMMERCIAL "
    "purposes only; commercial use needs permission from its authors (S-Lab, Nanyang Technological University). "
    "This applies to anything made with it, including mattes in a published video. "
    f"Licence: {MODEL_LICENCE_URL}. The Rushes wrapper code is Apache-2.0; the model is not."
)

S_LAB_LICENSE_1_0 = """S-Lab License 1.0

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
"""

SAM3_NOTE = (
    "The first-frame mask comes from SAM 3 (Meta's SAM License, a custom licence with a prohibited-use list; its "
    "weights are gated on Hugging Face) unless you pass your own mask."
)


def full_text() -> str:
    return f"{TERMS}\n\n{SAM3_NOTE}\n\n--- MatAnyone 2 licence ---\n\n{S_LAB_LICENSE_1_0}"


def data_dir() -> Path:
    """Where the plugin keeps its weights and notice marker: ``RUSHES_ENGINE_MATANYONE2_HOME``, else a folder in the
    user's cache (``~/.cache/rushes/plugins/matanyone2``; ``%LOCALAPPDATA%`` on Windows)."""
    env = os.environ.get("RUSHES_ENGINE_MATANYONE2_HOME")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else None  # XDG_* does not pass Rushes' scrubbed env
    root = Path(base) if base else Path.home() / ".cache"
    return root / "rushes" / "plugins" / "matanyone2"


def notice_marker() -> Path:
    return data_dir() / "licence-notice-shown"


def first_run_notice(stream=None) -> bool:  # noqa: ANN001
    """Print the terms to ``stream`` (stderr: stdout carries the protocol) once per machine; True when printed."""
    marker = notice_marker()
    if marker.exists():
        return False
    print(f"rushes-engine-matanyone2: {TERMS}", file=stream or sys.stderr, flush=True)
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(TERMS + "\n")
    except OSError:
        pass  # a read-only home: the notice simply shows again next time
    return True
