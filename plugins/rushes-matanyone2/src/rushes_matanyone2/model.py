"""The models: SAM 3 for the first-frame mask, MatAnyone 2 for the video matte. Everything here imports torch lazily,
so the protocol layer (manifest, probe, errors) works, and is tested, without it.

`load_matter` and `load_seeder` are the two seams the protocol test replaces with deterministic fakes.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Protocol

import numpy as np

from .licence import data_dir

MODEL_VERSION = "1.0.0"  # the upstream release the weights come from
WEIGHTS_URL = f"https://github.com/pq-yang/MatAnyone2/releases/download/v{MODEL_VERSION}/matanyone2.pth"
WEIGHTS_SHA256 = "5e9821e4087231427376b437c85bb6e072b41e582314f06fd524f75bc4af5914"
WEIGHTS_BYTES = 141_429_115


class ModelError(Exception):
    """A model failure with an engine error kind: unavailable, oom, bad_input or failed."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def weights_path() -> Path:
    """``RUSHES_ENGINE_MATANYONE2_WEIGHTS``, else ``matanyone2.pth`` in the plugin's data folder."""
    env = os.environ.get("RUSHES_ENGINE_MATANYONE2_WEIGHTS")
    return Path(env) if env else data_dir() / "matanyone2.pth"


def sam3_checkpoint() -> Path | None:
    """``RUSHES_ENGINE_MATANYONE2_SAM3_CHECKPOINT`` (a local SAM 3 checkpoint), else None: SAM 3 loads from its
    gated Hugging Face repository, which needs a Hugging Face login that accepted Meta's licence."""
    env = os.environ.get("RUSHES_ENGINE_MATANYONE2_SAM3_CHECKPOINT")
    return Path(env) if env else None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def fetch_weights(dst: Path | None = None) -> Path:
    """Download the MatAnyone 2 weights from the upstream release and check their sha256. Called only by
    ``--fetch-weights --accept-licence``, never during a run (a Rushes run makes no network calls)."""
    dst = dst or weights_path()
    if dst.exists() and sha256(dst) == WEIGHTS_SHA256:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(".part")
    with urllib.request.urlopen(WEIGHTS_URL, timeout=60) as r, open(part, "wb") as fh:  # noqa: S310 - fixed https URL
        while blk := r.read(1 << 20):
            fh.write(blk)
    got = sha256(part)
    if got != WEIGHTS_SHA256:
        part.unlink(missing_ok=True)
        raise ModelError("failed", f"downloaded weights have sha256 {got}, expected {WEIGHTS_SHA256}")
    part.replace(dst)
    return dst


def runtime_status(backend: str) -> tuple[bool, str]:
    """``(available, why not)`` for a backend: torch and MatAnyone 2 importable, the weights present, CUDA visible."""
    if backend not in ("cuda", "cpu"):
        return False, f"unknown backend {backend}"
    try:
        import matanyone2  # noqa: F401, PLC0415
        import torch  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001 - any import failure means the runtime is not installed
        return False, f"model runtime not installed ({type(e).__name__}: {e})"
    w = weights_path()
    if not w.is_file():
        return False, f"weights missing: run rushes-engine-matanyone2 --fetch-weights --accept-licence ({w.name})"
    if backend == "cuda" and not torch.cuda.is_available():
        return False, "torch sees no CUDA device"
    return True, ""


class Matter(Protocol):
    def run(self, frames: Iterable[np.ndarray], seed: np.ndarray) -> Iterator[np.ndarray]:
        """Float 0..1 alphas (H x W, the frames' size), one per frame; ``seed`` is uint8 0/255 for the first frame."""
        ...


class Seeder(Protocol):
    def mask(self, rgb: np.ndarray, prompt: str) -> np.ndarray:
        """uint8 0/255 subject mask of one frame (H x W)."""
        ...


def _device(backend: str):  # noqa: ANN202
    import torch  # noqa: PLC0415

    if backend == "cuda" and not torch.cuda.is_available():
        raise ModelError("unavailable", "torch sees no CUDA device")
    return torch.device("cuda" if backend == "cuda" else "cpu")


def load_network(device):  # noqa: ANN001, ANN201
    """MatAnyone 2 with its checkpoint, as upstream's ``get_matanyone2_model`` builds it, except that the ResNet
    encoders are not first initialised from ImageNet weights: upstream downloads those from the PyTorch hub on every
    fresh machine (a network call during a run) only for the checkpoint to overwrite them."""
    import torch  # noqa: PLC0415
    from hydra import compose, initialize_config_module  # noqa: PLC0415
    from matanyone2.model.matanyone2 import MatAnyone2  # noqa: PLC0415
    from omegaconf import open_dict  # noqa: PLC0415

    with initialize_config_module(version_base="1.3.2", config_module="matanyone2.config"):
        cfg = compose(config_name="eval_matanyone_config")
    with open_dict(cfg):
        cfg["weights"] = str(weights_path())
        cfg.model["pretrained_resnet"] = False
    net = MatAnyone2(cfg, single_object=True).to(device).eval()
    net.load_weights(torch.load(cfg.weights, map_location=device))
    return net


class MatAnyone2Matter:
    """MatAnyone 2 exactly as its own inference script runs it: the first frame repeated ``warmup`` times as
    first-frame predictions, the mask dilated then eroded by ``erode_dilate`` px, frames downscaled (area) when the
    short side exceeds ``max_size``, the alpha brought back to full size (bilinear)."""

    def __init__(self, backend: str, max_size: int, warmup: int, erode_dilate: int):
        import torch  # noqa: PLC0415
        from matanyone2.inference.inference_core import InferenceCore  # noqa: PLC0415

        self.torch = torch
        self.device = _device(backend)
        if backend == "cpu":
            torch.use_deterministic_algorithms(True, warn_only=True)
        net = load_network(self.device)
        self.core = InferenceCore(net, cfg=net.cfg, device=self.device)
        self.max_size, self.warmup, self.erode_dilate = int(max_size), int(warmup), int(erode_dilate)

    def _prep(self, rgb: np.ndarray):  # noqa: ANN202
        import torch.nn.functional as F  # noqa: PLC0415, N812

        t = self.torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float()
        h, w = t.shape[-2:]
        if self.max_size > 0 and min(h, w) > self.max_size:
            nh, nw = int(h / min(h, w) * self.max_size), int(w / min(h, w) * self.max_size)
            t = F.interpolate(t[None], size=(nh, nw), mode="area")[0]
        return (t / 255.0).to(self.device)

    def run(self, frames: Iterable[np.ndarray], seed: np.ndarray) -> Iterator[np.ndarray]:
        import torch.nn.functional as F  # noqa: PLC0415, N812
        from matanyone2.utils.inference_utils import gen_dilate, gen_erosion  # noqa: PLC0415

        torch = self.torch
        it = iter(frames)
        first = next(it, None)
        if first is None:
            return
        H, W = first.shape[:2]
        mask = seed.astype(np.float32)
        r = self.erode_dilate
        if r > 0:
            mask = gen_dilate(mask, r, r)
            mask = gen_erosion(mask, r, r)
        with torch.inference_mode(), torch.amp.autocast(device_type=self.device.type):
            img0 = self._prep(first)
            m = torch.from_numpy(mask).float().to(self.device)
            if tuple(img0.shape[-2:]) != (H, W):
                m = F.interpolate(m[None, None], size=tuple(img0.shape[-2:]), mode="nearest")[0, 0]
            core = self.core
            core.step(img0, m, objects=[1])
            prob = core.step(img0, first_frame_pred=True)
            for _ in range(self.warmup):
                prob = core.step(img0, first_frame_pred=True)
            yield self._full(core.output_prob_to_mask(prob), H, W)
            for rgb in it:
                prob = core.step(self._prep(rgb))
                yield self._full(core.output_prob_to_mask(prob), H, W)

    def _full(self, a, H: int, W: int) -> np.ndarray:  # noqa: ANN001
        import torch.nn.functional as F  # noqa: PLC0415, N812

        a = a.float()
        if tuple(a.shape[-2:]) != (H, W):
            a = F.interpolate(a[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        return a.clamp(0, 1).cpu().numpy().astype(np.float32)


class Sam3Seeder:
    """SAM 3 image model with a text prompt; the highest-scoring instance is the subject."""

    def __init__(self, backend: str):
        try:
            from sam3.model.sam3_image_processor import Sam3Processor  # noqa: PLC0415
            from sam3.model_builder import build_sam3_image_model  # noqa: PLC0415
        except Exception as e:  # noqa: BLE001
            raise ModelError(
                "unavailable",
                f"SAM 3 is not installed ({type(e).__name__}: {e}); pass a first-frame mask or set matte.params.seed = 'mask'",
            ) from e
        dev = _device(backend)
        ckpt = sam3_checkpoint()
        try:
            model = build_sam3_image_model(
                device=dev.type, checkpoint_path=str(ckpt) if ckpt else None, load_from_HF=ckpt is None
            )
        except Exception as e:  # noqa: BLE001 - gated weights, no login, no network
            raise ModelError("unavailable", f"SAM 3 weights could not be loaded ({type(e).__name__}: {e})") from e
        self.proc = Sam3Processor(model, device=dev.type)

    def mask(self, rgb: np.ndarray, prompt: str) -> np.ndarray:
        import torch  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415

        with torch.inference_mode():
            state = self.proc.set_image(Image.fromarray(rgb))
            out = self.proc.set_text_prompt(prompt=prompt, state=state)
        scores = out["scores"]
        if scores is None or len(scores) == 0:
            raise ModelError("bad_input", f"SAM 3 found no {prompt!r} in the first frame; pass a mask instead")
        best = int(torch.argmax(scores))
        m = out["masks"][best].squeeze().cpu().numpy().astype(bool)
        return np.where(m, 255, 0).astype(np.uint8)


def load_matter(backend: str, params: dict) -> Matter:
    return MatAnyone2Matter(backend, params["max_size"], params["warmup"], params["erode_dilate"])


def load_seeder(backend: str) -> Seeder:
    return Sam3Seeder(backend)


def free(backend: str) -> None:
    """Return GPU memory between the SAM 3 and MatAnyone 2 phases."""
    if backend == "cuda":
        import gc  # noqa: PLC0415

        import torch  # noqa: PLC0415

        gc.collect()
        torch.cuda.empty_cache()
