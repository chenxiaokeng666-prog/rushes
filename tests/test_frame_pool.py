"""Bounded ordered frame work shared by the skin and bokeh stages."""

from __future__ import annotations

import time

import numpy as np

from rushes.frame_pool import frame_pool_pending, ordered_frame_pipeline, ordered_frame_pool


def test_ordered_frame_pool_preserves_source_order():
    def finish_out_of_order(i: int) -> int:
        time.sleep((7 - i) * 0.001)
        return i

    got = list(ordered_frame_pool(range(8), finish_out_of_order, workers=4, thread_name_prefix="test-order"))
    assert got == list(range(8))


def test_ordered_frame_pool_bounds_live_source_items():
    workers = 3
    live = peak = 0

    def source():  # noqa: ANN202
        nonlocal live, peak
        for i in range(30):
            live += 1
            peak = max(peak, live)
            yield i

    for i in ordered_frame_pool(source(), lambda value: value, workers=workers, thread_name_prefix="test-bound"):
        assert i >= 0
        live -= 1
    assert live == 0
    assert peak <= workers * 2


def test_ordered_frame_pool_accepts_a_smaller_byte_derived_bound():
    workers = 6
    budget = 512 * 2**20
    assert frame_pool_pending(20 * 2**20, budget, workers=workers) == 12
    assert frame_pool_pending(400 * 2**20, budget, workers=workers) == 1

    live = peak = 0

    def source():  # noqa: ANN202
        nonlocal live, peak
        for i in range(10):
            live += 1
            peak = max(peak, live)
            yield i

    for _ in ordered_frame_pool(source(), lambda value: value, workers=workers, max_pending=2):
        live -= 1
    assert live == 0 and peak <= 2


def test_two_phase_frame_pipeline_uses_the_same_memory_bound():
    workers = 2
    live = peak = 0

    def source():  # noqa: ANN202
        nonlocal live, peak
        for i in range(20):
            live += 1
            peak = max(peak, live)
            yield i

    results = ordered_frame_pipeline(source(), lambda i: i, lambda i: i, lambda i: i, workers=workers)
    for _ in results:
        live -= 1
    assert live == 0
    assert peak <= workers * 2


def test_pooled_skin_is_bit_identical_to_serial_on_synthetic_frames():
    from rushes.picture.skin import (
        retouch_layer,
        retouch_layer_prepare,
        retouch_layer_render,
        retouch_layer_resolve,
    )

    height, width, face_w = 180, 320, 150.0
    yy, xx = np.ogrid[:height, :width]
    mask = np.clip(
        1 - ((xx - width / 2) / (face_w / 2)) ** 2 - ((yy - height / 2) / (face_w * 0.65)) ** 2,
        0,
        1,
    ).astype(np.float32)
    mask = np.dstack([mask, mask])
    rng = np.random.default_rng(41)
    frames = [rng.integers(40, 220, (height, width, 3), dtype=np.uint8) for _ in range(7)]

    serial, state = [], None
    for frame in frames:
        out, layer, box, state = retouch_layer(frame, mask, face_w, 0.5, 0.7, prev=state, carry=0.5)
        serial.append((out, layer, box))

    state = None

    def resolve(item):  # noqa: ANN001, ANN202
        nonlocal state
        item, state = retouch_layer_resolve(item, prev=state, carry=0.5)
        return item

    pooled = list(
        ordered_frame_pipeline(
            frames,
            lambda frame: retouch_layer_prepare(frame, mask, face_w, 0.5, 0.7),
            resolve,
            retouch_layer_render,
            workers=3,
            thread_name_prefix="test-skin",
        )
    )

    assert [item[2] for item in pooled] == [item[2] for item in serial]
    for (out_a, layer_a, _), (out_b, layer_b, _) in zip(serial, pooled, strict=True):
        assert np.array_equal(out_a, out_b)
        assert np.array_equal(layer_a, layer_b)
