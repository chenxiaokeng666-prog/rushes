"""Hardware detection and per-stage backend selection.

CPU is the guaranteed baseline (and what CI runs). Every stage that can use a GPU declares its backends in
STAGE_BACKENDS; `[hardware] accel = "auto"` picks the fastest backend that is installed AND passes a live probe,
and every stage falls back to CPU automatically when a GPU path fails at run time.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .util import log, which

ACCELS = ["auto", "cpu", "cuda", "rocm", "vulkan", "vaapi", "qsv", "amf", "metal", "videotoolbox", "directml", "openvino"]

# What each stage can run on, fastest first. "encode"/"decode" are ffmpeg; "asr" is whisper.cpp / faster-whisper;
# "onnx" is ONNX Runtime execution providers (matting, OCR, detection); "torch" is PyTorch devices (plugins).
STAGE_BACKENDS: dict[str, dict[str, list[str]]] = {
    "transcribe": {"whisper.cpp": ["cuda", "vulkan", "metal", "rocm", "cpu"], "faster-whisper": ["cuda", "cpu"]},
    "render": {
        "encode": ["cuda", "videotoolbox", "qsv", "vaapi", "amf", "cpu"],
        "decode": ["cuda", "videotoolbox", "qsv", "vaapi", "cpu"],
    },
    "shorts": {"encode": ["cuda", "videotoolbox", "qsv", "vaapi", "amf", "cpu"]},
    "picture": {"onnx": ["cuda", "rocm", "directml", "metal", "openvino", "cpu"], "torch": ["cuda", "rocm", "metal", "cpu"]},
    "thumbnails": {"onnx": ["cuda", "rocm", "directml", "metal", "openvino", "cpu"]},
    "scan": {"onnx": ["cuda", "rocm", "directml", "metal", "openvino", "cpu"]},
    "audio": {"cpu": ["cpu"]},
}

# ffmpeg H.264 / HEVC / AV1 encoders per accel
ENCODERS = {
    "cuda": {"h264": "h264_nvenc", "hevc": "hevc_nvenc", "av1": "av1_nvenc"},
    "vaapi": {"h264": "h264_vaapi", "hevc": "hevc_vaapi", "av1": "av1_vaapi"},
    "qsv": {"h264": "h264_qsv", "hevc": "hevc_qsv", "av1": "av1_qsv"},
    "videotoolbox": {"h264": "h264_videotoolbox", "hevc": "hevc_videotoolbox"},
    "amf": {"h264": "h264_amf", "hevc": "hevc_amf", "av1": "av1_amf"},
    "cpu": {"h264": "libx264", "hevc": "libx265", "av1": "libsvtav1"},
}
ORT_PROVIDERS = {
    "cuda": "CUDAExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "directml": "DmlExecutionProvider",
    "metal": "CoreMLExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "cpu": "CPUExecutionProvider",
}

CACHE = Path(os.environ.get("RUSHES_CACHE", Path.home() / ".cache" / "rushes"))


def _cmd(args: list[str], timeout: int = 10) -> str:
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return r.stdout + r.stderr
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _pci_vendors() -> set[str]:
    v = set()
    for p in Path("/sys/class/drm").glob("card*/device/vendor"):
        try:
            v.add(p.read_text().strip().lower())
        except OSError:
            pass
    return v


def render_node() -> str | None:
    nodes = sorted(Path("/dev/dri").glob("renderD*")) if Path("/dev/dri").exists() else []
    return str(nodes[0]) if nodes else None


def detect(probe_encoders: bool = True) -> dict:
    """Everything `rushes doctor` reports. Cheap except the optional live encoder probe (cached per ffmpeg build)."""
    sysname, mach = platform.system(), platform.machine()
    vendors = _pci_vendors()
    gpus: dict[str, dict] = {}
    if which("nvidia-smi"):
        q = _cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]).strip()
        if q and "failed" not in q.lower():
            gpus["nvidia"] = {"devices": [x.strip() for x in q.splitlines()]}
    if "0x10de" in vendors and "nvidia" not in gpus:
        gpus["nvidia"] = {"devices": ["NVIDIA GPU (driver tools not found)"]}
    if "0x1002" in vendors:
        info: dict = {"devices": ["AMD GPU"]}
        if which("rocminfo"):
            names = re.findall(r"Marketing Name:\s+(.+)", _cmd(["rocminfo"]))
            info["rocm"] = True
            if names:
                info["devices"] = sorted(set(n.strip() for n in names if "CPU" not in n))
        gpus["amd"] = info
    if "0x8086" in vendors:
        gpus["intel"] = {"devices": ["Intel GPU"]}
    if sysname == "Darwin":
        gpus["apple"] = {"devices": [f"Apple {mach}"], "metal": mach == "arm64"}
    vulkan = bool(which("vulkaninfo")) and "deviceName" in _cmd(["vulkaninfo", "--summary"])

    ff = {"present": bool(which("ffmpeg"))}
    if ff["present"]:
        ff["version"] = _cmd(["ffmpeg", "-version"]).splitlines()[0] if _cmd(["ffmpeg", "-version"]) else "?"
        hw = _cmd(["ffmpeg", "-hide_banner", "-hwaccels"]).split()
        ff["hwaccels"] = [h for h in hw if h not in ("Hardware", "acceleration", "methods:")]
        enc = _cmd(["ffmpeg", "-hide_banner", "-encoders"])
        all_enc = {e for accel in ENCODERS.values() for e in accel.values()}
        ff["encoders"] = sorted(e for e in all_enc if re.search(rf"\s{e}\s", enc))
        ff["filters"] = {
            f: bool(re.search(rf"\s{f}\s", _cmd(["ffmpeg", "-hide_banner", "-filters"])))
            for f in ("ass", "loudnorm", "ebur128", "libvmaf", "lut3d")
        }
        ff["working_encoders"] = working_encoders(ff["encoders"]) if probe_encoders else {}

    tools = {}
    for t in ("ffmpeg", "ffprobe", "whisper-cli", "auto-editor", "deep-filter", "gitleaks", "node", "npx", "ffmpeg-normalize"):
        tools[t] = which(t)
    node_v = _cmd(["node", "--version"]).strip() if tools["node"] else ""
    py = {}
    for mod in ("faster_whisper", "onnxruntime", "torch", "rembg", "rapidocr", "googleapiclient", "anthropic", "pyloudnorm"):
        py[mod] = importlib.util.find_spec(mod) is not None
    ort = []
    if py["onnxruntime"]:
        try:
            import onnxruntime  # noqa: PLC0415

            ort = onnxruntime.get_available_providers()
        except Exception:  # noqa: BLE001
            ort = []
    ct2_cuda = 0
    if py["faster_whisper"]:
        try:
            import ctranslate2  # noqa: PLC0415

            ct2_cuda = ctranslate2.get_cuda_device_count()
        except Exception:  # noqa: BLE001
            ct2_cuda = 0
    return {
        "os": sysname,
        "machine": mach,
        "cpu_count": os.cpu_count(),
        "gpus": gpus,
        "vulkan": vulkan,
        "vaapi_device": render_node(),
        "ffmpeg": ff,
        "tools": tools,
        "node": node_v,
        "python": py,
        "onnxruntime_providers": ort,
        "ctranslate2_cuda_devices": ct2_cuda,
    }


def working_encoders(listed: list[str]) -> dict[str, bool]:
    """Probe each listed hardware encoder with a 0.2 s test encode (listing != working). Cached per ffmpeg build."""
    ver = _cmd(["ffmpeg", "-version"]).splitlines()[:1]
    key = json.dumps([ver, listed, render_node()])
    cf = CACHE / "encoder_probe.json"
    try:
        c = json.loads(cf.read_text())
        if c.get("key") == key:
            return c["result"]
    except (OSError, ValueError):
        pass
    res = {}
    for enc in listed:
        accel = next(a for a, m in ENCODERS.items() if enc in m.values())
        pre, vf, _ = encoder_args(accel, enc)
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            *pre,
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=256x144:d=0.2:r=30",
            "-vf",
            ",".join(["format=yuv420p"] + vf),
            "-c:v",
            enc,
            "-f",
            "null",
            "-",
        ]
        try:
            res[enc] = subprocess.run(cmd, capture_output=True, timeout=30).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            res[enc] = False
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps({"key": key, "result": res}))
    except OSError:
        pass
    return res


def encoder_args(accel: str, enc: str, quality: int = 20) -> tuple[list[str], list[str], list[str]]:
    """(args before -i, filters to append to the video chain, codec args) for an encoder."""
    if accel == "vaapi":
        return (
            ["-vaapi_device", render_node() or "/dev/dri/renderD128"],
            ["format=nv12", "hwupload"],
            ["-c:v", enc, "-qp", str(quality)],
        )
    if accel == "cuda":
        return [], [], ["-c:v", enc, "-preset", "p5", "-rc", "vbr", "-cq", str(quality), "-b:v", "0"]
    if accel == "qsv":
        return [], [], ["-c:v", enc, "-global_quality", str(quality)]
    if accel == "videotoolbox":
        return [], [], ["-c:v", enc, "-q:v", str(max(1, 100 - quality * 2))]
    if accel == "amf":
        return [], [], ["-c:v", enc, "-rc", "cqp", "-qp_i", str(quality), "-qp_p", str(quality)]
    if enc == "libsvtav1":
        return [], [], ["-c:v", enc, "-crf", str(quality + 10), "-preset", "8"]
    return [], [], ["-c:v", enc, "-crf", str(quality), "-preset", "medium", "-pix_fmt", "yuv420p"]


@dataclass(frozen=True)
class EncoderChoice:
    """One video encoder with its ffmpeg arguments: the delivery encode (lossy, hardware or CPU) or the mezzanine."""

    accel: str
    encoder: str
    pre: tuple[str, ...] = ()  # before the first -i (e.g. -vaapi_device)
    vf_tail: tuple[str, ...] = ()  # appended to the video filter chain (e.g. format=nv12,hwupload)
    cargs: tuple[str, ...] = ()  # codec arguments, starting with -c:v
    lossless: bool = False
    pix_fmt: str | None = None

    @classmethod
    def delivery(cls, accel: str, enc: str, quality: int = 20) -> "EncoderChoice":
        pre, tail, cargs = encoder_args(accel, enc, quality)
        return cls(accel, enc, tuple(pre), tuple(tail), tuple(cargs))


MEZZANINE_CODECS = ("ffv1", "prores")


def mezzanine_encoder(kind: str = "ffv1", pix_fmt: str = "yuv420p") -> EncoderChoice:
    """Lossless FFV1 (intra-only, sliced, CRC-checked) or, when asked, ProRes 422 HQ (near-lossless, one more generation)."""
    if kind == "prores":
        return EncoderChoice(
            "cpu", "prores_ks", cargs=("-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0"), pix_fmt="yuv422p10le"
        )
    if kind != "ffv1":
        raise ValueError(f"unknown mezzanine codec {kind!r} (known: {', '.join(MEZZANINE_CODECS)})")
    cargs = ("-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "4", "-slicecrc", "1")
    return EncoderChoice("cpu", "ffv1", cargs=cargs, lossless=True, pix_fmt=pix_fmt)


def mezzanine_pix_fmt(source_pix_fmt: str | None) -> str:
    """yuv420p, or the source's own pixel format when it carries more than 8 bits (10-bit footage stays 10-bit)."""
    f = source_pix_fmt or ""
    return f if re.search(r"(9|10|12|14|16)(le|be)$", f) else "yuv420p"


def pick_encoder(pref: str, codec: str = "h264", caps: dict | None = None) -> tuple[str, str]:
    """(accel, encoder) for `[hardware] accel` + `[render] codec`. auto = first working GPU encoder, else CPU."""
    caps = caps if caps is not None else detect()
    working = caps.get("ffmpeg", {}).get("working_encoders", {})
    order = STAGE_BACKENDS["render"]["encode"] if pref == "auto" else [pref, "cpu"]
    for accel in order:
        enc = ENCODERS.get(accel, {}).get(codec)
        if not enc:
            continue
        if accel == "cpu" or working.get(enc):
            return accel, enc
    return "cpu", ENCODERS["cpu"].get(codec, "libx264")


def ort_providers(pref: str, caps: dict | None = None) -> list[str]:
    caps = caps if caps is not None else detect(probe_encoders=False)
    have = caps.get("onnxruntime_providers", [])
    order = STAGE_BACKENDS["picture"]["onnx"] if pref == "auto" else [pref, "cpu"]
    chosen = [ORT_PROVIDERS[a] for a in order if a in ORT_PROVIDERS and ORT_PROVIDERS[a] in have]
    return chosen or ["CPUExecutionProvider"]


def asr_device(pref: str, caps: dict | None = None) -> tuple[str, str]:
    """(device, compute_type) for faster-whisper."""
    caps = caps if caps is not None else detect(probe_encoders=False)
    if pref in ("auto", "cuda") and caps.get("ctranslate2_cuda_devices", 0) > 0:
        return "cuda", "float16"
    if pref == "cuda":
        log("hardware: CUDA requested for faster-whisper but no CUDA device is visible; using CPU")
    return "cpu", "int8"


def suggest_profile(caps: dict) -> str:
    g = caps.get("gpus", {})
    if "nvidia" in g:
        return "nvidia"
    if "apple" in g:
        return "apple"
    if "amd" in g:
        return "amd"
    if "intel" in g:
        return "intel"
    return "cpu"
