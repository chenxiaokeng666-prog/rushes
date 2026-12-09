"""``rushes-engine-matanyone2`` with its models replaced by deterministic fakes (the protocol test's engine).

Everything else is the plugin's real code: the protocol loop, manifest, parameters, ffmpeg decode and FFV1 alpha
encode, error mapping, licence notice. Switches (environment, passed through ``env_allow``):
``MA2_MOCK_CUDA`` = ``ok`` (cuda probes fine) or ``fail`` (cuda probes fine, then raises a driver error at run time);
``MA2_MOCK_NO_RUNTIME`` = 1 (torch missing); ``MA2_MOCK_NO_PERSON`` = 1 (the seeder finds nobody);
``MA2_MOCK_CHATTY`` = 1 (the model prints to stdout, as PyTorch's hub download does).
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "plugins" / "rushes-matanyone2" / "src"))

import numpy as np  # noqa: E402
from rushes_matanyone2 import model, protocol  # noqa: E402


def runtime_status(backend):
    if os.environ.get("MA2_MOCK_NO_RUNTIME"):
        return False, "model runtime not installed (mocked)"
    if backend == "cpu" or (backend == "cuda" and os.environ.get("MA2_MOCK_CUDA")):
        return True, ""
    return False, "no CUDA (mocked)"


class FakeSeeder:
    def mask(self, rgb, prompt):
        if os.environ.get("MA2_MOCK_NO_PERSON"):
            raise model.ModelError("bad_input", f"SAM 3 found no {prompt!r} in the first frame")
        h, w = rgb.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        return np.where(((xx - w / 2) / (0.25 * w)) ** 2 + ((yy - h / 2) / (0.4 * h)) ** 2 <= 1, 255, 0).astype(np.uint8)


class FakeMatter:
    """The seed for every frame, softened by the frame's own brightness: deterministic, and frame dependent."""

    def __init__(self, backend):
        self.backend = backend

    def run(self, frames, seed):
        if os.environ.get("MA2_MOCK_CHATTY"):
            print("Downloading: https://example.invalid/resnet50.pth", flush=True)
            os.write(1, b"a C library writes here too\n")
        for rgb in frames:
            if self.backend == "cuda" and os.environ.get("MA2_MOCK_CUDA") == "fail":
                raise RuntimeError("CUDA error: no kernel image is available for execution on the device")
            y = rgb.astype(np.float32).mean(axis=2) / 255.0
            yield (seed.astype(np.float32) / 255.0) * (0.75 + 0.25 * y)


model.runtime_status = runtime_status
model.load_seeder = lambda backend: FakeSeeder()
model.load_matter = lambda backend, params: FakeMatter(backend)
model.free = lambda backend: None

if __name__ == "__main__":
    sys.exit(protocol.main())
