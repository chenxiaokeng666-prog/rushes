"""Hardware detection and per-stage backend selection.

CPU is the guaranteed baseline (and what CI runs). Every stage that can use a GPU declares its backends in
STAGE_BACKENDS; `[hardware] accel = "auto"` picks the fastest backend that is installed AND passes a live probe,
and every stage falls back to CPU automatically when a GPU path fails at run time.
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .util import log, user_cache_dir, which

# The backend vocabulary, in one place.
# Model-runtime backends (ONNX Runtime execution providers, torch devices) an engine may list, best first, CPU last.
MODEL_BACKENDS: tuple[str, ...] = ("cuda", "rocm", "coreml", "directml", "openvino", "mps", "cpu")
# Accel values that only pick ffmpeg encoders/decoders (and whisper.cpp's GGML backends); they leave engines alone,
# except the explicit aliases below.
ENCODER_ACCELS: tuple[str, ...] = ("vulkan", "vaapi", "qsv", "amf", "metal", "videotoolbox")
# hardware.accel value -> the model backend it means: "metal" (the Apple GPU) runs ONNX models through CoreML.
ACCEL_MODEL_BACKEND: dict[str, str] = {"metal": "coreml"}
ACCELS = ["auto", "cpu", *(b for b in MODEL_BACKENDS if b != "cpu"), *ENCODER_ACCELS]


def model_backend(accel: str) -> str:
    """The model-runtime backend a ``hardware.accel`` value (or engine backend) names: ``metal`` -> ``coreml``."""
    return ACCEL_MODEL_BACKEND.get(accel, accel)


# What each stage can run on, fastest first. "encode"/"decode" are ffmpeg; "asr" is whisper.cpp / faster-whisper;
# "onnx" is ONNX Runtime execution providers (matting, OCR, detection); "torch" is PyTorch devices (plugins).
STAGE_BACKENDS: dict[str, dict[str, list[str]]] = {
    "transcribe": {"whisper.cpp": ["cuda", "vulkan", "metal", "rocm", "cpu"], "faster-whisper": ["cuda", "cpu"]},
    "render": {
        "encode": ["cuda", "videotoolbox", "qsv", "vaapi", "amf", "cpu"],
        "decode": ["cuda", "videotoolbox", "qsv", "vaapi", "cpu"],
    },
    "shorts": {"encode": ["cuda", "videotoolbox", "qsv", "vaapi", "amf", "cpu"]},
    "picture": {"onnx": ["cuda", "rocm", "directml", "coreml", "openvino", "cpu"], "torch": ["cuda", "rocm", "mps", "cpu"]},
    "thumbnails": {"onnx": ["cuda", "rocm", "directml", "coreml", "openvino", "cpu"]},
    "scan": {"onnx": ["cuda", "rocm", "directml", "coreml", "openvino", "cpu"]},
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


def encoder_probe_file() -> Path:
    """The working-encoder probe result, in the user cache folder (``util.user_cache_dir``)."""
    return user_cache_dir() / "encoder_probe.json"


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
    from .compute import available_cores  # noqa: PLC0415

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
    for mod in ("faster_whisper", "onnxruntime", "mediapipe", "torch", "rapidocr", "googleapiclient", "anthropic", "pyloudnorm"):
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
    devices = gpu_devices()
    return {
        "gpu_devices": devices,
        "device_hints": device_hints(devices),
        "os": sysname,
        "machine": mach,
        "cpu_count": available_cores(),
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


# GPU device nodes the hardware encoders open: VAAPI / QSV through a DRM render node, NVENC through the NVIDIA nodes.
GPU_DEVICE_GLOBS: tuple[str, ...] = ("/dev/dri/renderD*", "/dev/nvidia*")
PROBE_TTL_S = 7 * 86400.0  # the encoder probe is redone at least weekly (drivers and groups change under it)
_wall = time.time  # the probe cache's clock (tests replace it)


def _dev_access(path: str) -> bool:
    return os.access(path, os.R_OK | os.W_OK)


def _group_ids() -> list[int]:
    try:
        return sorted(set(os.getgroups()) | {os.getegid()})
    except (OSError, AttributeError):  # not on Unix
        return []


def _is_char_device(path: str) -> bool:
    """A character device node (a GPU node), not a directory such as /dev/nvidia-caps or a stray file."""
    import stat  # noqa: PLC0415

    try:
        return stat.S_ISCHR(os.stat(path).st_mode)
    except OSError:
        return False


def _dev_group(path: str) -> tuple[str, int | None]:
    """The owning group of a device node: (name, gid); ("", None) when unknown."""
    try:
        gid = os.stat(path).st_gid
    except OSError:
        return "", None
    try:
        import grp  # noqa: PLC0415 - Unix only

        return grp.getgrgid(gid).gr_name, gid
    except (ImportError, KeyError):
        return str(gid), gid


def gpu_devices() -> list[dict]:
    """Each GPU device node (`GPU_DEVICE_GLOBS`) with whether this user may read and write it, its group and whether
    the user is in that group (by the process's group ids: a group added since login counts after the next login)."""
    import glob  # noqa: PLC0415

    groups = set(_group_ids())
    out = []
    for pattern in GPU_DEVICE_GLOBS:
        for path in sorted(glob.glob(pattern)):
            if not _is_char_device(path):
                continue
            name, gid = _dev_group(path)
            out.append({"path": path, "access": _dev_access(path), "group": name, "gid": gid, "in_group": gid in groups})
    return out


def device_hints(devices: list[dict]) -> list[str]:
    """Why a hardware encoder cannot work although its device exists: one line per node this user cannot open."""
    hints = []
    for d in devices:
        if d["access"]:
            continue
        what = "NVENC" if "/nvidia" in d["path"] else "VAAPI / QSV"
        if d["group"] and d["gid"] not in (0, None) and not d["in_group"]:  # never suggest joining root
            hints.append(
                f"{what} unavailable: {d['path']} is not accessible (not in group {d['group']}): "
                f"sudo usermod -aG {d['group']} $USER, then log out and back in"
            )
        else:
            hints.append(f"{what} unavailable: {d['path']} is not accessible; check its permissions (ls -l {d['path']})")
    return hints


def _probe_key(ver: list[str], listed: list[str]) -> str:
    """What the encoder probe result depends on: the ffmpeg build, the listed encoders, the render node, which GPU
    device nodes this user can open, and the user's groups."""
    devs = [[d["path"], d["access"]] for d in gpu_devices()]
    return json.dumps([ver, listed, render_node(), devs, _group_ids()])


def working_encoders(listed: list[str]) -> dict[str, bool]:
    """Probe each listed hardware encoder with a 0.2 s test encode (listing != working). Cached per ffmpeg build, GPU
    device access and group ids (`_probe_key`), for at most `PROBE_TTL_S`."""
    ver = _cmd(["ffmpeg", "-version"]).splitlines()[:1]
    key = _probe_key(ver, listed)
    cf = encoder_probe_file()
    try:
        c = json.loads(cf.read_text())
        saved = c.get("saved_at")
        fresh = isinstance(saved, (int, float)) and 0 <= _wall() - saved < PROBE_TTL_S
        if c.get("key") == key and fresh:
            return c["result"]
    except (OSError, ValueError, AttributeError):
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
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps({"key": key, "saved_at": _wall(), "result": res}))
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


ENCODES = ["auto", "cpu", "cuda", "vaapi", "qsv", "amf", "videotoolbox"]  # hardware.encode values


def delivery_encoder(encode: str, accel: str, codec: str = "h264", caps: dict | None = None) -> tuple[str, str]:
    """(accel, encoder) for the delivery encode: ``hardware.encode`` apart from ``hardware.accel`` (ADR 0020, finding
    23). A named encoder is used when it works (else CPU, like `pick_encoder`). ``auto`` takes the best *working* local
    encoder from the probe cache whatever ``accel`` says; an encoder-only ``accel`` (vaapi, qsv, amf, videotoolbox: the
    hardware profiles) is tried first, a model backend (cuda for a remote worker) is not a wish for its encoder."""
    if encode and encode != "auto":
        got = pick_encoder(encode, codec, caps)
        if got[0] != encode:
            from .util import log  # noqa: PLC0415

            log(f"hardware.encode = {encode}: its {codec} encoder failed this machine's probe; encoding with {got[1]}")
        return got
    caps = caps if caps is not None else detect()
    working = caps.get("ffmpeg", {}).get("working_encoders", {})
    order = list(STAGE_BACKENDS["render"]["encode"])
    if accel in ENCODER_ACCELS and accel in ENCODERS:
        order = [accel, *[a for a in order if a != accel]]
    for a in order:
        enc = ENCODERS.get(a, {}).get(codec)
        if enc and (a == "cpu" or working.get(enc)):
            return a, enc
    return "cpu", ENCODERS["cpu"].get(codec, "libx264")


def ort_providers(pref: str, caps: dict | None = None) -> list[str]:
    caps = caps if caps is not None else detect(probe_encoders=False)
    order = STAGE_BACKENDS["picture"]["onnx"] if pref == "auto" else [pref, "cpu"]
    return ort_provider_names(order, caps.get("onnxruntime_providers", []))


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


# --- memory-aware workers, ONNX sessions, per-stage plan (DESIGN 8.7, 13) ---------------------------------------


def _read_int(path: str) -> int | None:
    try:
        txt = Path(path).read_text().strip()
        return int(txt) if txt.isdigit() else None
    except (OSError, ValueError):
        return None


def cgroup_limit_gb(proc_cgroup: str | None = None, root: str | None = None) -> tuple[float, str] | None:
    """The memory limit of this process's cgroup v2 in GB and the file it comes from, or None (no limit, not Linux,
    no cgroup v2): the path from ``proc_cgroup`` (``/proc/self/cgroup``, its ``0::<path>`` line), then ``memory.max``
    and ``memory.high`` at that path under ``root`` (``/sys/fs/cgroup``) and at every parent up to ``root``, the
    lowest value that is not ``max``. Under cgroup v1, ``memory/<path>/memory.limit_in_bytes`` for the process's own
    ``N:memory:<path>`` line and its parents counts too."""
    proc_cgroup = proc_cgroup or PROC_CGROUP
    base = Path(root or CGROUP_ROOT)
    rel, rel_v1 = "", ""
    try:
        for line in Path(proc_cgroup).read_text().splitlines():
            if line.startswith("0::"):
                rel = line[3:].strip()
            parts_v1 = line.split(":", 2)
            if len(parts_v1) == 3 and "memory" in parts_v1[1].split(","):
                rel_v1 = parts_v1[2].strip()
    except OSError:
        rel, rel_v1 = "", ""
    parts = [p for p in rel.split("/") if p and p not in (".", "..")]
    found: list[tuple[int, str]] = []
    for depth in range(len(parts), -1, -1):
        d = base.joinpath(*parts[:depth])
        for name in ("memory.max", "memory.high"):
            v = _read_int(str(d / name))
            if v:
                found.append((v, str(d / name)))
    v1_parts = [p for p in rel_v1.split("/") if p and p not in (".", "..")]
    for depth in range(len(v1_parts), -1, -1):  # cgroup v1: the process's own memory cgroup, then its parents
        v1 = base.joinpath("memory", *v1_parts[:depth], "memory.limit_in_bytes")
        v = _read_int(str(v1))
        if v and v < 1 << 60:  # v1 reports "no limit" as a huge number
            found.append((v, str(v1)))
    if not found:
        return None
    v, where = min(found)
    return v / 1024**3, where


PROC_CGROUP = "/proc/self/cgroup"
CGROUP_ROOT = "/sys/fs/cgroup"
PROC_MEMINFO = "/proc/meminfo"


def mem_headroom_bytes(meminfo: str | None = None, proc_cgroup: str | None = None, root: str | None = None) -> int:
    """Memory this process could still take now, in bytes: ``MemAvailable`` (``/proc/meminfo``), lowered to its
    cgroup's headroom (the limit `cgroup_limit_gb` finds minus ``memory.current``, or ``memory.usage_in_bytes`` under
    cgroup v1) when that is less. Without ``/proc/meminfo`` (not Linux): half the RAM it may use."""
    avail: int | None = None
    try:
        for line in Path(meminfo or PROC_MEMINFO).read_text().splitlines():
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        avail = None
    if avail is None:
        return int(0.5 * total_ram_gb(root) * 1024**3)
    lim = cgroup_limit_gb(proc_cgroup, root)
    if lim is not None:
        where = Path(lim[1])
        limit = _read_int(str(where)) or int(lim[0] * 1024**3)
        used = _read_int(str(where.parent / "memory.current")) or _read_int(str(where.parent / "memory.usage_in_bytes"))
        avail = min(avail, max(0, limit - (used or 0)))
    return avail


def total_ram_gb(cgroup_root: str | None = None) -> float:
    """RAM this process may use in GB: physical RAM, capped by its cgroup's limit (`cgroup_limit_gb`); 8 GB, logged,
    when unknown."""
    return memory_source(cgroup_root)[0]


def memory_source(cgroup_root: str | None = None) -> tuple[float, str]:
    """``(GB, where it comes from)``: ``"host RAM"`` or ``"cgroup <file>"`` when the cgroup limit is lower."""
    sysname = platform.system()
    host: float | None = None
    try:
        if sysname == "Windows":
            import ctypes  # noqa: PLC0415

            class _Mem(ctypes.Structure):
                _fields_ = [  # noqa: RUF012
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _Mem()
            st.dwLength = ctypes.sizeof(_Mem)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                host = st.ullTotalPhys / 1024**3
        elif sysname == "Darwin":
            out = _cmd(["sysctl", "-n", "hw.memsize"]).strip()
            host = int(out) / 1024**3 if out.isdigit() else None
        else:
            host = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (OSError, ValueError, AttributeError):
        host = None
    if host is None:
        log("hardware: could not detect physical RAM; assuming 8 GB (set hardware.max_memory_gb to override)")
        host = 8.0
    if sysname == "Linux":
        lim = cgroup_limit_gb(None, cgroup_root)
        if lim is not None and lim[0] < host:
            return lim[0], f"cgroup {lim[1]}"
    return host, "host RAM"


def max_memory_gb(configured: float | None = 0, total_gb: float | None = None) -> float:
    """`hardware.max_memory_gb`; 0 or unset means 60 % of the RAM this process may use (`total_ram_gb`: physical RAM,
    or its cgroup's ``memory.max`` / ``memory.high`` when lower)."""
    if configured and configured > 0:
        return float(configured)
    return 0.6 * (total_gb if total_gb is not None else total_ram_gb())


def workers_for(mem_gb: float, max_memory_gb: float, cpu_count: int) -> int:
    """clamp(floor(max_memory_gb / mem_gb), 1, cpu_count): never zero, never more than the CPUs."""
    cpus = max(1, int(cpu_count))
    if mem_gb <= 0:
        return cpus
    fit = max_memory_gb // mem_gb
    return max(1, cpus if fit >= cpus else int(fit))


# model backend -> ONNX Runtime execution providers, best first (the one place this mapping lives; mps is torch only)
BACKEND_PROVIDERS: dict[str, tuple[str, ...]] = {
    "cuda": ("CUDAExecutionProvider",),
    "rocm": ("MIGraphXExecutionProvider", "ROCMExecutionProvider"),
    "coreml": ("CoreMLExecutionProvider",),
    "directml": ("DmlExecutionProvider",),
    "openvino": ("OpenVINOExecutionProvider",),
    "mps": (),
    "cpu": ("CPUExecutionProvider",),
}
assert set(BACKEND_PROVIDERS) == set(MODEL_BACKENDS)


def ort_backend_available(backend: str) -> bool:
    """onnxruntime is installed and offers an execution provider for ``backend`` (CPU: always)."""
    if importlib.util.find_spec("onnxruntime") is None:
        return False
    b = model_backend(backend)
    if b == "cpu":
        return True
    import onnxruntime as ort  # noqa: PLC0415

    return bool(set(BACKEND_PROVIDERS.get(b, ())) & set(ort.get_available_providers()))


def ort_provider_names(backends: list[str], available: list[str]) -> list[str]:
    """Map backends to execution providers; drop unavailable ones (logged); CPU is always last."""
    out: list[str] = []
    for b in backends:
        names = BACKEND_PROVIDERS.get(model_backend(b), (b,))  # a full provider name passes through
        got = [n for n in names if n in available and n != "CPUExecutionProvider"]
        if not got and b != "cpu" and not b.endswith("ExecutionProvider"):
            log(f"hardware: onnxruntime has no provider for backend {b}; dropped")
        out += [n for n in got if n not in out]
    return out + ["CPUExecutionProvider"]


def _env_share(default: float = 0.05) -> float:
    try:
        v = float(os.environ.get("RUSHES_ORT_MAX_CPU_SHARE") or default)
    except ValueError:
        v = default
    return min(1.0, max(0.0, v))


class _CpuShareGuard:
    """A GPU onnxruntime session whose second run (past warm-up) is profiled: onnxruntime can list the GPU provider
    first and still place nodes it cannot run there on the CPU. Their names and share of that run's time are logged;
    above ``RUSHES_ORT_MAX_CPU_SHARE`` (default 0.05) the session is ``unavailable`` (``RUSHES_ORT_CPU_NODES=1``: no
    limit), and with every node on the CPU it always is. Everything else is the session's own."""

    CHECK_RUN = 2

    def __init__(self, sess, model: str, gpu: list[str]) -> None:  # noqa: ANN001
        self._sess, self._model, self._gpu = sess, model, gpu
        self._runs = 0

    def __getattr__(self, k: str):  # noqa: ANN204
        return getattr(self._sess, k)

    def __del__(self) -> None:
        if self._runs < self.CHECK_RUN:  # never checked: stop profiling and drop the file it wrote
            with contextlib.suppress(Exception):
                Path(self._sess.end_profiling()).unlink(missing_ok=True)

    def run(self, *a, **k):  # noqa: ANN002, ANN003, ANN201
        out = self._sess.run(*a, **k)
        self._after_run()
        return out

    def run_with_iobinding(self, *a, **k):  # noqa: ANN002, ANN003, ANN201
        """Keep the GPU-node guard active when an engine uses ONNX Runtime I/O binding."""
        out = self._sess.run_with_iobinding(*a, **k)
        self._after_run()
        return out

    def _after_run(self) -> None:
        self._runs += 1
        if self._runs == self.CHECK_RUN:
            self._check()

    def _check(self) -> None:
        from .engines.ports import EngineError  # noqa: PLC0415 - engines import hardware

        try:
            path = Path(self._sess.end_profiling())
            events = json.loads(path.read_text())
            path.unlink(missing_ok=True)
        except (OSError, ValueError, AttributeError) as e:
            log(f"hardware: could not read the onnxruntime profile of {self._model}: {e}")
            return
        runs = [e for e in events if e.get("cat") == "Session" and e.get("name") == "model_run"]
        if not runs:
            return
        last = runs[-1]
        t0, t1 = last["ts"], last["ts"] + last["dur"]
        nodes = [
            e for e in events
            if e.get("cat") == "Node" and t0 <= e.get("ts", -1) <= t1 and "provider" in (e.get("args") or {})
        ]  # fmt: skip
        cpu = [e for e in nodes if e["args"]["provider"] == "CPUExecutionProvider"]
        if not cpu:
            return
        share = sum(e.get("dur", 0) for e in cpu) / max(1, last["dur"])
        cpu.sort(key=lambda e: -e.get("dur", 0))
        names = ", ".join(str(e["name"]).removesuffix("_kernel_time") for e in cpu[:12])
        more = f" and {len(cpu) - 12} more" if len(cpu) > 12 else ""
        what = f"{len(cpu)} of {len(nodes)} nodes of {self._model} ran on the CPU, {100 * share:.1f} % of a run: {names}{more}"
        log(f"hardware: {what}")
        if len(cpu) == len(nodes):
            raise EngineError("unavailable", f"onnxruntime ran every node of {self._model} on the CPU, not on {', '.join(self._gpu)}",
                              fix="install the GPU runtime the provider needs (e.g. onnxruntime-gpu[cuda,cudnn]), or set "
                              'hardware.accel = "cpu"')  # fmt: skip
        limit = _env_share()
        nolimit = os.environ.get("RUSHES_ORT_CPU_NODES", "") in ("1", "true", "yes")
        if not nolimit and share > limit:
            raise EngineError(
                "unavailable",
                f"{what} (more than {100 * limit:g} %)",
                fix="use a GPU runtime that supports these operators, raise RUSHES_ORT_MAX_CPU_SHARE, or set "
                "RUSHES_ORT_CPU_NODES=1 for no limit",
            )


def ort_session(
    model: Path,
    providers: list[str],
    *,
    low_memory: bool = False,
    threads: int = 0,
    graph_optimization: str | None = None,
    provider_options: dict[str, dict[str, object]] | None = None,
    prepend_providers: list[str] | None = None,
):  # noqa: ANN201
    """An ONNX Runtime session with the CPU memory arena disabled (about 0.4 GB saved per worker).

    ``low_memory`` (big vision models such as BiRefNet): no memory pattern pre-planning and no graph optimisation
    (fused graphs keep larger intermediates alive; measured on BiRefNet portrait at 1024 px on CPU: peak 8.2 GB with
    full optimisation, 7.6 GB without, about 15 % slower), one inter-op thread. ``threads`` caps intra-op threads
    (0 = onnxruntime's default).

    When a GPU backend is asked for, the session must really run on one of its providers: onnxruntime silently builds a
    CPU session when the provider is not compiled in or its libraries (CUDA, cuDNN) fail to load, and that is raised
    as ``EngineError("unavailable")`` so the engine falls back to its next backend explicitly, with the fallback
    recorded, instead of reporting a CPU run as a GPU one. A GPU session also checks where its nodes ran
    (`_CpuShareGuard`): a few on the CPU are logged by name, too much CPU time (``RUSHES_ORT_MAX_CPU_SHARE``) or every
    node on the CPU is ``unavailable``."""
    import tempfile  # noqa: PLC0415

    import onnxruntime as ort  # noqa: PLC0415 - optional extra

    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    if low_memory:
        opts.enable_mem_pattern = False
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.inter_op_num_threads = 1
    if graph_optimization == "all":
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    elif graph_optimization not in (None, "disabled"):
        raise ValueError(f"unknown ONNX Runtime graph optimization {graph_optimization!r}")
    if threads > 0:
        opts.intra_op_num_threads = int(threads)
    available = ort.get_available_providers()
    names = [n for n in (prepend_providers or []) if n in available]
    names += [n for n in ort_provider_names(providers, available) if n not in names]
    gpu = [n for n in names if n != "CPUExecutionProvider"]
    wanted = [b for b in providers if model_backend(b) != "cpu" and b != "CPUExecutionProvider"]
    if wanted and gpu:  # profile the first runs to see where the nodes went (`_CpuShareGuard`)
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(tempfile.gettempdir()) / f"rushes-ort-{os.getpid()}-{Path(model).stem}")
    kwargs: dict[str, object] = {"sess_options": opts, "providers": names}
    if provider_options:
        kwargs["provider_options"] = [provider_options.get(name, {}) for name in names]
    sess = ort.InferenceSession(str(model), **kwargs)
    if wanted:
        active = list(sess.get_providers() or [])
        if not active or active[0] not in gpu:
            from .engines.ports import EngineError  # noqa: PLC0415 - engines import hardware

            asked = ", ".join(gpu) or f"a provider for {', '.join(wanted)}"
            raise EngineError(
                "unavailable",
                f"onnxruntime runs {model.name} on {active[0] if active else 'nothing'} instead of {asked}",
                fix="install the GPU runtime the provider needs (e.g. onnxruntime-gpu[cuda,cudnn]), or set "
                'hardware.accel = "cpu"',
            )
        return _CpuShareGuard(sess, model.name, gpu)
    return sess


# Environment variables that choose which GPUs a runtime sees; ONNX Runtime uses the first visible one (device 0).
_VISIBLE_DEVICES = {"cuda": ("CUDA_VISIBLE_DEVICES",), "rocm": ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")}


def ort_device(backend: str) -> str:
    """The GPU an ONNX Runtime session on ``backend`` runs on, as ``nvidia-smi -i`` / ``rocm-smi -d`` take it.

    `ort_session` sets no ``device_id``, so ONNX Runtime uses device 0 of the visible devices: the first entry of
    ``CUDA_VISIBLE_DEVICES`` (``HIP_VISIBLE_DEVICES`` / ``ROCR_VISIBLE_DEVICES`` on ROCm) when set, else device 0. The
    vendor tools number devices in PCI bus order; CUDA does too with ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` (on a machine with
    two different GPUs, set it so both agree)."""
    for var in _VISIBLE_DEVICES.get(model_backend(backend), ()):
        first = (os.environ.get(var) or "").split(",")[0].strip()
        if first:
            return first
    return "0"


# backend -> GB (None = unknown) that `gpu_vram_gb` answers instead of asking this machine's tools: a remote worker's
# device memory while an engine's resolver picks a model for that worker (`assume_device_memory`).
_ASSUMED_VRAM: contextvars.ContextVar[dict[str, float | None] | None] = contextvars.ContextVar("rushes_vram", default=None)


@contextlib.contextmanager
def assume_device_memory(backend: str, gb: float | None) -> Iterator[None]:
    """Inside the block, `gpu_vram_gb(backend)` is ``gb`` (None: unknown) instead of this machine's GPU memory, so an
    engine resolver (``model = "auto"``) chooses for another machine's GPU, a remote worker's, from its health."""
    cur = dict(_ASSUMED_VRAM.get() or {})
    cur[model_backend(backend)] = gb
    tok = _ASSUMED_VRAM.set(cur)
    try:
        yield
    finally:
        _ASSUMED_VRAM.reset(tok)


def assumed_device_memory(backend: str) -> bool:
    """True inside `assume_device_memory` for ``backend``: the GPU in question is another machine's, not one of ours."""
    assumed = _ASSUMED_VRAM.get()
    return assumed is not None and model_backend(backend) in assumed


def gpu_vram_gb(backend: str) -> float | None:
    """Total memory in GB of the GPU a model backend runs on (`ort_device`; cuda: nvidia-smi, rocm: rocm-smi); None when
    unknown (CPU, other backends, tools missing). Total, not free: free memory changes from run to run, and a model
    choice must not. Best effort, never raises. Inside `assume_device_memory` it answers the assumed value."""
    b = model_backend(backend)
    assumed = _ASSUMED_VRAM.get()
    if assumed is not None and b in assumed:
        return assumed[b]
    dev = ort_device(b)
    try:
        if b == "cuda" and which("nvidia-smi"):
            out = _cmd(["nvidia-smi", "-i", dev, "--query-gpu=memory.total", "--format=csv,noheader,nounits"])
            vals = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", out)]
            return vals[0] / 1024 if vals else None
        if b == "rocm" and which("rocm-smi"):
            cards = json.loads(_cmd(["rocm-smi", "-d", dev, "--showmeminfo", "vram", "--json"]) or "{}")
            for c in cards.values():
                tot = c.get("VRAM Total Memory (B)") if isinstance(c, dict) else None
                if tot is not None:
                    return float(tot) / 1024**3
            return None
    except (ValueError, TypeError, AttributeError):
        return None
    return None


def gpu_memory_mib(backend: str) -> tuple[int, int] | None:
    """``(free, total)`` MiB of the GPU a model backend runs on right now (`ort_device`; cuda: nvidia-smi), or None when
    unknown (CPU, other backends, no tool). Unlike `gpu_vram_gb` this is free memory, which other programs change from
    moment to moment: a remote worker sizes a job's inference batch with it, never a model choice or a cache key. On a
    Windows (WDDM) desktop GPU the free figure is what is left after the owner's apps (browser, chat, games). Best
    effort, never raises."""
    if model_backend(backend) != "cuda" or not which("nvidia-smi"):
        return None
    out = _cmd(["nvidia-smi", "-i", ort_device(backend), "--query-gpu=memory.free,memory.total",
                "--format=csv,noheader,nounits"], timeout=5)  # fmt: skip
    vals = re.findall(r"\d+(?:\.\d+)?", out.splitlines()[0] if out.strip() else "")
    if len(vals) < 2:
        return None
    return int(float(vals[0])), int(float(vals[1]))


def available_backends(caps: dict) -> list[str]:
    """Model-runtime backends the detected onnxruntime providers offer, best first, CPU last."""
    have = set(caps.get("onnxruntime_providers", []))
    out = [b for b in STAGE_BACKENDS["picture"]["onnx"] if b != "cpu" and have & set(BACKEND_PROVIDERS.get(b, ()))]
    return out + ["cpu"]


# Backends no runner has confirmed yet (DESIGN 19, Hardware verification); everything else here has a real run behind it.
UNTESTED_BACKENDS = frozenset({"cuda", "rocm", "coreml", "directml", "openvino", "mps"})
# Engine id -> what is slow on CPU (DESIGN 13 budgets).
SLOW_ON_CPU = {
    "matte/birefnet": "about 6.5 s a frame with general-lite (about 200x real time at 30 fps, measured at 1080p); "
    "a GPU backend avoids this, matte/mediapipe is about 0.25 s a frame"
}
# Families whose engines are not registered yet: engine and memory placeholders only (none left: matte has engines).
PLACEHOLDER_FAMILIES: dict[str, dict] = {}


def stage_plan(profile, caps: dict, remote=None) -> dict[str, dict]:  # noqa: ANN001
    """Per family: the engine id and backend this machine would use, workers and warnings (DESIGN 8.7).

    ``remote`` (a `rushes.engines.remote.RemoteStatus` from `doctor_probe`): when its state is ``ok``, a family the
    worker would run shows ``remote:<backend>`` with a ``remote`` block (worker address, GPU name, GPU memory) and an
    ``estimate`` from the DESIGN 13 budgets instead of the CPU warning; otherwise the local plan."""
    from .contract import RushesError  # noqa: PLC0415
    from .engines import PORTS  # noqa: PLC0415
    from .engines.ports import device_label, required_models  # noqa: PLC0415
    from .engines.select import plan_family  # noqa: PLC0415

    cap_mem = max_memory_gb(profile.get("hardware.max_memory_gb", 0))
    from .compute import available_cores  # noqa: PLC0415

    cpus = int(caps.get("cpu_count") or available_cores())
    worker = remote if remote is not None and remote.state == "ok" and remote.client is not None else None
    order = None
    if worker is not None:
        # Remote transport is not stage output code, so keep it out of the static stage fingerprint graph.
        rm = importlib.import_module("rushes.engines.remote")

        accel = profile.get("hardware.accel", "auto") or "auto"
        opts = {
            "remote": profile.get("hardware.remote", "auto") or "auto",
            "families": profile.get("hardware.remote_families") or None,
        }

        def order(eng, backends):  # noqa: ANN001, ANN202
            return rm.plan_backends(eng, backends, accel, worker.client, **opts)

    plan: dict[str, dict] = {}
    for fam, prt in PORTS.items():
        if not prt.core or not prt.engines():
            continue
        try:
            offered = (lambda e, o=order: any(b.startswith("remote:") for b in o(e, ()))) if order else None
            eid, backends, man = plan_family(prt, profile, caps, offered)
            eng = prt.engines()[eid]
            if order is not None:
                backends = order(eng, backends)
            section = {k[len(fam) + 7 :]: v for k, v in profile.values.items() if k.startswith(f"{fam}.params.")}
            props = (man.params_schema or {}).get("properties") or {}
            params = {**man.param_defaults(), **{k: v for k, v in section.items() if k in props}}
            planned_engine = rm.RemoteEngine(eng, worker.client) if backends[0].startswith("remote:") else eng
            resolved, why = getattr(planned_engine, "resolve_params", lambda p, b: (p, ""))(params, backends[0])
            model_ids = required_models(planned_engine, resolved, backends[0])
            remote_warning = ""
            if backends[0].startswith("remote:") and model_ids:
                advertised = (worker.engines.get(eid) or {}).get("models")
                missing = [model for model in model_ids if isinstance(advertised, list) and model not in advertised]
                if missing:
                    fix = "; ".join(f"rushes models fetch {model}" for model in missing)
                    remote_warning = (
                        f"remote worker lacks model {', '.join(missing)}; run on the worker: {fix}; local lane planned"
                    )
                    backends = tuple(b for b in backends if not b.startswith("remote:"))
                    if not backends:
                        eid, backends, man = plan_family(prt, profile, caps)
                        eng = prt.engines()[eid]
                        props = (man.params_schema or {}).get("properties") or {}
                        params = {**man.param_defaults(), **{k: v for k, v in section.items() if k in props}}
                    planned_engine = eng
                    resolved, why = getattr(eng, "resolve_params", lambda p, b: (p, ""))(params, backends[0])
                    model_ids = required_models(eng, resolved, backends[0])
            plan[fam] = _entry(eid, backends[0], man.mem_gb, cap_mem, cpus)
            if backends[0].startswith("remote:"):
                plan[fam] |= _remote_entry(eid, backends[0], worker)
            plan[fam]["lane"] = device_label(planned_engine, backends[0])
            plan[fam]["model"] = (
                str(profile.get("transcribe.model", "small") or "small")
                if eid == "asr/faster-whisper"
                else model_ids[0]
                if len(model_ids) == 1
                else ", ".join(model_ids)
                if model_ids
                else "none"
            )
            if remote_warning:
                plan[fam]["warnings"].append(remote_warning)
            if model_ids and not backends[0].startswith("remote:"):
                from .models import model_path  # noqa: PLC0415

                for model in model_ids:
                    try:
                        model_path(model)
                    except RushesError:
                        plan[fam]["warnings"].append(f"model {model} is not downloaded: rushes models fetch {model}")
            if why:
                plan[fam]["params"] = {k: v for k, v in resolved.items() if params.get(k) != v}
                plan[fam]["why"] = why
        except RushesError as e:
            plan[fam] = {"engine": None, "backend": None, "workers": 0, "warnings": [f"{fam}: {e}"]}
    for fam, ph in PLACEHOLDER_FAMILIES.items():
        if fam in plan or (fam in PORTS and PORTS[fam].engines()):
            continue
        choice = profile.get(f"{fam}.engine", "auto") or "auto"
        eid = ph["engine"] if choice == "auto" else (choice if "/" in choice else f"{fam}/{choice}")
        accel = profile.get("hardware.accel", "auto") or "auto"
        avail = available_backends(caps)
        backend = avail[0] if accel == "auto" else (accel if accel in avail else "cpu")
        plan[fam] = _entry(eid, backend, ph["mem_gb"], cap_mem, cpus)
    return plan


# DESIGN 13 budget classes, as doctor names them.
_CLASS_NAMES = {"cpu": "CPU", "igpu": "integrated GPU", "dgpu": "discrete GPU"}


def _remote_entry(engine_id: str, backend: str, worker) -> dict:  # noqa: ANN001
    """The plan fields of a family the remote worker runs: where, on what GPU, and how fast at its budget."""
    from .engines.budgets import BUDGETS  # noqa: PLC0415

    b = backend.removeprefix("remote:")
    mem = worker.device_memory_gb.get(b)
    out: dict = {
        "workers": 1,  # the worker runs one job at a time
        "remote": {
            "worker": worker.worker,
            "machine": worker.machine,
            "device_memory_gb": mem if isinstance(mem, (int, float)) and not isinstance(mem, bool) else None,
        },
    }
    cls = "cpu" if b == "cpu" else ("dgpu" if b in ("cuda", "directml") else "igpu")
    rtf = (BUDGETS.get(engine_id) or {}).get(cls)
    if rtf is not None:
        out["estimate"] = {
            "rtf": rtf,
            "class": cls,
            "text": f"about {rtf:g}x real time (DESIGN 13 budget for a {_CLASS_NAMES[cls]}; not measured here)",
        }
    return out


def _entry(engine_id: str, backend: str, mem_gb: float, cap_mem: float, cpus: int) -> dict:
    warnings: list[str] = []
    if backend == "cpu" and engine_id in SLOW_ON_CPU:
        warnings.append(f"{engine_id} on CPU: {SLOW_ON_CPU[engine_id]}")
    if backend in UNTESTED_BACKENDS:
        warnings.append(f"{engine_id} on {backend}: implemented, untested (no runner has confirmed this backend yet)")
    return {"engine": engine_id, "backend": backend, "workers": workers_for(mem_gb, cap_mem, cpus), "warnings": warnings}
