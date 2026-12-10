#!/usr/bin/env python3
"""Synthetic 4K bokeh/skin micro-benchmark (not a test).

Run under reduced scheduler priority, for example:

    nice -n 10 env PYTHONPATH=src python scripts/bench_bokeh.py --frames 12

The reference rows retain bokeh/2 and skin/4.  The current rows exercise bokeh/3's planar-YUV composite and skin/5's
capped-resolution correction field.  At most 60 frames are accepted so an accidental reference run stays bounded.
"""

from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from threading import Lock

import numpy as np

from rushes.frame_pool import ordered_frame_pipeline, ordered_frame_pool
from rushes.picture.bokeh import (
    band_range_luma,
    composite_yuv,
    composite_yuv_backgrounds,
    edge_composite_reference,
    layered_blur,
)
from rushes.picture.plate import resize
from rushes.picture.skin import (
    retouch_layer,
    retouch_layer_prepare,
    retouch_layer_reference,
    retouch_layer_render,
    retouch_layer_resolve,
)
from rushes.picture.yuv import _resize, join_planes, layout, rgb_to_yuv, splice, yuv_to_rgb, yuv_to_rgb_resized


@dataclass
class Scene:
    rgb: np.ndarray
    plate: np.ndarray
    alpha: np.ndarray
    base: tuple[np.ndarray, np.ndarray, np.ndarray]
    blurred: np.ndarray
    skin: np.ndarray


def scene(width: int, height: int, work_width: int) -> Scene:
    rng = np.random.default_rng(20261209)
    yy, xx = np.ogrid[:height, :width]
    bg = np.empty((height, width, 3), np.float32)
    bg[..., 0] = 0.18 + 0.30 * xx / width + 0.08 * yy / height
    bg[..., 1] = 0.24 + 0.22 * xx / width
    bg[..., 2] = 0.42 - 0.16 * yy / height
    bg += rng.normal(0.0, 0.006, bg.shape).astype(np.float32)
    bg = np.clip(bg, 0.0, 1.0)
    d = ((xx - 0.5 * width) / (0.14 * width)) ** 2 + ((yy - 0.52 * height) / (0.42 * height)) ** 2
    alpha = np.clip((1.04 - d) * 12.0, 0.0, 1.0).astype(np.float32)
    subject = np.empty_like(bg)
    subject[..., 0], subject[..., 1], subject[..., 2] = 0.62, 0.34, 0.24
    rgb = alpha[..., None] * subject + (1.0 - alpha[..., None]) * bg
    lay = layout("yuv420p")
    assert lay is not None
    base = rgb_to_yuv(rgb, "bt709", "tv", lay)
    work = (work_width, round(work_width * height / width))
    plate = resize(bg, work)
    blurred = layered_blur(plate, None, 0.8 * 0.0125 * work_width)
    skin = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
    return Scene(rgb, plate, alpha, base, blurred, skin)


def timed(rows: dict[str, float], name: str, fn):  # noqa: ANN001, ANN202
    start = time.perf_counter()
    result = fn()
    rows[name] += time.perf_counter() - start
    return result


def report(title: str, rows: dict[str, float], frames: int) -> None:
    print(f"\n{title}")
    for name, seconds in rows.items():
        print(f"  {name:24s} {seconds:8.3f} s  {frames / seconds:8.2f} fps")
    total = sum(rows.values())
    print(f"  {'serial step total':24s} {total:8.3f} s  {frames / total:8.2f} fps")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=int, default=6, help="synthetic frames per path (1..60; default: 6)")
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--work-width", type=int, default=960)
    ap.add_argument("--threads", type=int, default=min(6, os.cpu_count() or 1))
    args = ap.parse_args()
    if not 1 <= args.frames <= 60:
        ap.error("--frames must be between 1 and 60")
    if min(args.width, args.height, args.work_width, args.threads) < 1:
        ap.error("dimensions and --threads must be positive")
    try:
        import cv2  # type: ignore[import-not-found]

        cv2.setNumThreads(1)  # frame workers provide the parallelism; avoid nested pools
    except ImportError:
        pass

    s = scene(args.width, args.height, args.work_width)
    lay = layout("yuv420p")
    assert lay is not None
    size = (args.width, args.height)
    work = (args.work_width, round(args.work_width * args.height / args.width))
    old: dict[str, float] = defaultdict(float)
    new: dict[str, float] = defaultdict(float)
    backgrounds = composite_yuv_backgrounds(s.blurred, s.plate, size, "bt709", "tv", lay)

    # Warm dynamic imports and library thread pools before measuring.
    yuv_to_rgb_resized(*s.base, "bt709", "tv", lay, work)
    composite_yuv(s.base, s.alpha, s.blurred, s.plate, size, "bt709", "tv", lay, keep=s.alpha >= 1.0)
    for _ in range(args.frames):
        rgb = timed(old, "YUV -> full RGB", lambda: yuv_to_rgb(*s.base, "bt709", "tv", lay))
        small = timed(old, "downsample RGB", lambda rgb=rgb: resize(rgb, work))
        blur = timed(old, "disc blur", lambda small=small: layered_blur(small, None, 0.8 * 0.0125 * args.work_width))
        full_blur = timed(old, "upsample blurred RGB", lambda blur=blur: resize(blur, size))
        full_plate = timed(old, "upsample plate RGB", lambda: resize(s.plate, size))
        out, _ = timed(
            old,
            "bokeh/2 edge",
            lambda rgb=rgb, full_blur=full_blur, full_plate=full_plate: edge_composite_reference(
                rgb, s.alpha, full_blur, full_plate
            ),
        )
        timed(
            old,
            "RGB -> YUV + splice",
            lambda out=out: splice(rgb_to_yuv(out, "bt709", "tv", lay), s.base, s.alpha >= 1.0, lay),
        )

    for _ in range(args.frames):
        timed(new, "YUV -> 960px RGB", lambda: yuv_to_rgb_resized(*s.base, "bt709", "tv", lay, work))
        planes = timed(
            new,
            "bokeh/3 YUV composite",
            lambda: composite_yuv(
                s.base,
                s.alpha,
                s.blurred,
                s.plate,
                size,
                "bt709",
                "tv",
                lay,
                keep=s.alpha >= 1.0,
                backgrounds=backgrounds,
            ),
        )
        timed(
            new,
            "edge-band QA",
            lambda planes=planes: band_range_luma(
                (_resize(planes[0], work, area=True) - 16) / 219,
                resize(s.alpha, work),
                s.blurred @ np.array([0.2126, 0.7152, 0.0722], np.float32),
                (_resize(s.base[0], work, area=True) - 16) / 219,
            ),
        )
        timed(new, "pack raw planes", lambda planes=planes: len(join_planes(*planes)))

    report("bokeh/2 reference", old, args.frames)
    report("bokeh/3 current", new, args.frames)

    lock = Lock()
    cpu: dict[str, float] = defaultdict(float)

    def current_frame(_: int) -> int:
        local: dict[str, float] = defaultdict(float)
        planes = timed(
            local,
            "composite",
            lambda: composite_yuv(
                s.base,
                s.alpha,
                s.blurred,
                s.plate,
                size,
                "bt709",
                "tv",
                lay,
                keep=s.alpha >= 1.0,
                backgrounds=backgrounds,
            ),
        )
        timed(
            local,
            "QA",
            lambda: band_range_luma(
                (_resize(planes[0], work, area=True) - 16) / 219,
                resize(s.alpha, work),
                s.blurred @ np.array([0.2126, 0.7152, 0.0722], np.float32),
                (_resize(s.base[0], work, area=True) - 16) / 219,
            ),
        )
        n = timed(local, "pack", lambda: len(join_planes(*planes)))
        with lock:
            for key, value in local.items():
                cpu[key] += value
        return n

    start = time.perf_counter()
    list(ordered_frame_pool(range(args.frames), current_frame, workers=args.threads, thread_name_prefix="bokeh-bench"))
    wall = time.perf_counter() - start
    print(f"\nbokeh/3 ordered frame pool ({args.threads} threads)")
    print(f"  wall                     {wall:8.3f} s  {args.frames / wall:8.2f} fps")
    for name, seconds in cpu.items():
        print(f"  summed {name:17s} {seconds:8.3f} CPU-s")

    face_w = args.width / 4
    yy, xx = np.ogrid[: args.height, : args.width]
    mask = np.clip(1.0 - ((xx - args.width / 2) / (face_w / 2)) ** 2 - ((yy - args.height / 2) / (face_w * 0.75)) ** 2, 0, 1)
    mask = np.dstack([mask, mask]).astype(np.float32)
    skin_rows: dict[str, float] = defaultdict(float)
    for _ in range(args.frames):
        timed(skin_rows, "skin/4 reference", lambda: retouch_layer_reference(s.skin, mask, face_w, 0.5, 0.7))
        timed(skin_rows, "skin/5 current", lambda: retouch_layer(s.skin, mask, face_w, 0.5, 0.7))
    print("\nskin retouch")
    for name, seconds in skin_rows.items():
        print(f"  {name:24s} {seconds:8.3f} s  {args.frames / seconds:8.2f} fps")

    start = time.perf_counter()
    state = None

    def resolve_skin(item):  # noqa: ANN001, ANN202
        nonlocal state
        item, state = retouch_layer_resolve(item, prev=state, carry=0.5)
        return item

    pooled = ordered_frame_pipeline(
        range(args.frames),
        lambda _: retouch_layer_prepare(s.skin, mask, face_w, 0.5, 0.7),
        resolve_skin,
        retouch_layer_render,
        workers=args.threads,
        thread_name_prefix="skin-bench",
    )
    list(pooled)
    wall = time.perf_counter() - start
    print(f"\nskin/5 ordered frame pool ({args.threads} threads)")
    print(f"  wall                     {wall:8.3f} s  {args.frames / wall:8.2f} fps")


if __name__ == "__main__":
    main()
