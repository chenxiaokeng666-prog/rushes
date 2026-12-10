import { describe, expect, it } from 'vitest';
import fc from 'fast-check';
import {
  BASELINE_MAX,
  BASELINE_MIN,
  baselineOf,
  cameraPlaces,
  clampCentre,
  bandCrossing,
  clampView,
  gripX,
  CORNERS4,
  cropRect,
  dragBaseline,
  dragCentre,
  earliestStage,
  framingOf,
  nearest,
  nudgeBaseline,
  panBy,
  pinchScale,
  placeBox,
  SCALE_MAX,
  zoomAt,
  ZOOM_MAX,
} from '../../src/lib/arrange';

const cam = { x: 0.755, y: 0.6, w: 0.22, h: 0.375 };
const unit = fc.double({ min: 0, max: 1, noNaN: true });

describe('camera: snap to any of the four corners (camoverlay.corner)', () => {
  it('offers four corners when serve takes camoverlay.corner, else only where it is', () => {
    expect(cameraPlaces(true, cam)).toEqual(CORNERS4);
    expect(cameraPlaces(false, cam)).toEqual(['bottom-right']);
    expect(cameraPlaces(false, { ...cam, x: 0.02, y: 0.02 })).toEqual(['top-left']);
  });
  it('snaps a drop anywhere to the nearest corner, inside the frame', () => {
    fc.assert(
      fc.property(fc.double({ min: 0, max: 1 - cam.w, noNaN: true }), fc.double({ min: 0, max: 1 - cam.h, noNaN: true }), (x, y) => {
        fc.pre(Math.abs(x + cam.w / 2 - 0.5) > 1e-9 && Math.abs(y + cam.h / 2 - 0.5) > 1e-9); // not on a tie
        const p = nearest({ ...cam, x, y }, CORNERS4, 0.025);
        const b = placeBox(cam, p, 0.025);
        const left = x + cam.w / 2 < 0.5;
        const top = y + cam.h / 2 < 0.5;
        return p === `${top ? 'top' : 'bottom'}-${left ? 'left' : 'right'}` && b.x >= 0 && b.y >= 0 && b.x + b.w <= 1 && b.y + b.h <= 1;
      }),
    );
  });
});

describe('captions band: drag vertically to set captions.position', () => {
  it('reads the baseline the captions use (the most common one)', () => {
    const c = (b: number) => ({ placement: { baseline: b } });
    expect(baselineOf([c(0.915), c(0.915), c(0.8)])).toBe(0.915);
    expect(baselineOf([])).toBe(0.915); // the base profile's captions.position
    expect(baselineOf([{}, { placement: {} }])).toBe(0.915);
  });
  it('follows the finger and stays within the profile range', () => {
    expect(dragBaseline(0.9, -0.2)).toBeCloseTo(0.7, 6);
    expect(dragBaseline(0.9, 0.5)).toBe(BASELINE_MAX);
    expect(dragBaseline(0.2, -0.5)).toBe(BASELINE_MIN);
    fc.assert(fc.property(unit, fc.double({ min: -2, max: 2, noNaN: true }), (b, dy) => {
      const v = dragBaseline(b, dy);
      return v >= BASELINE_MIN && v <= BASELINE_MAX && Math.abs(Math.round(v * 1000) - v * 1000) < 1e-6;
    }));
  });
  it('arrow keys nudge it by a hundredth (a tenth with Shift)', () => {
    expect(nudgeBaseline(0.9, -1)).toBeCloseTo(0.89, 6);
    expect(nudgeBaseline(0.9, 1, true)).toBe(BASELINE_MAX);
    expect(nudgeBaseline(0.5, -1, true)).toBeCloseTo(0.4, 6);
  });
});

describe('punch-in framing: drag the crop, pinch its scale', () => {
  const m = { scale0: 1.18, scale1: 1.18, centre: [[0.5, 0.42], [0.5, 0.42]] as [number, number][] };
  it('reads the framing of a move (its end) and draws the crop', () => {
    expect(framingOf(m)).toEqual({ cx: 0.5, cy: 0.42, scale: 1.18 });
    expect(framingOf({ scale0: 1, scale1: 1.1 })).toEqual({ cx: 0.5, cy: 0.5, scale: 1.1 });
    const r = cropRect({ cx: 0.5, cy: 0.5, scale: 2 });
    expect(r).toEqual({ x: 0.25, y: 0.25, w: 0.5, h: 0.5 });
  });
  it('keeps the crop inside the picture whatever the drag', () => {
    fc.assert(fc.property(unit, unit, fc.double({ min: 1, max: SCALE_MAX, noNaN: true }), fc.double({ min: -2, max: 2, noNaN: true }), fc.double({ min: -2, max: 2, noNaN: true }), (cx, cy, s, dx, dy) => {
      const f = dragCentre({ cx, cy, scale: s }, dx, dy);
      const r = cropRect(f);
      return r.x >= -1e-9 && r.y >= -1e-9 && r.x + r.w <= 1 + 1e-9 && r.y + r.h <= 1 + 1e-9;
    }));
    expect(clampCentre(0, 1, 2)).toEqual([0.25, 0.75]);
    expect(clampCentre(0.3, 0.3, 1)).toEqual([0.5, 0.5]);
  });
  it('clamps a pinch to 1..max scale and re-centres the crop to fit', () => {
    const f = { cx: 0.9, cy: 0.1, scale: 2 };
    expect(pinchScale(f, 0.1).scale).toBe(1);
    expect(pinchScale(f, 0.1)).toMatchObject({ cx: 0.5, cy: 0.5 });
    expect(pinchScale(f, 10).scale).toBe(SCALE_MAX);
    expect(pinchScale(f, 10, 1.5).scale).toBe(1.5); // the source's headroom caps it lower
    expect(pinchScale({ cx: 0.5, cy: 0.5, scale: 1.2 }, 1.25).scale).toBeCloseTo(1.5, 6);
    fc.assert(fc.property(fc.double({ min: 0.01, max: 100, noNaN: true }), (k) => {
      const s = pinchScale(f, k).scale;
      return s >= 1 && s <= SCALE_MAX;
    }));
  });
});

describe('preview zoom: pinch to zoom, two fingers to pan', () => {
  it('zooms about the pinch centre and keeps that point still', () => {
    const v = zoomAt({ z: 1, x: 0, y: 0 }, 2, 0.5, 0.5);
    expect(v).toEqual({ z: 2, x: -0.5, y: -0.5 });
    const w = zoomAt({ z: 1, x: 0, y: 0 }, 2, 0.25, 0.75);
    expect((0.25 - w.x) / w.z).toBeCloseTo(0.25, 9); // the content point under the fingers stays under them
    expect((0.75 - w.y) / w.z).toBeCloseTo(0.75, 9);
  });
  it('clamps zoom to 1..4 and never shows past the picture edge', () => {
    expect(zoomAt({ z: 1, x: 0, y: 0 }, 0.2, 0.5, 0.5)).toEqual({ z: 1, x: 0, y: 0 });
    expect(zoomAt({ z: 3, x: -1, y: -1 }, 5, 0.5, 0.5).z).toBe(ZOOM_MAX);
    expect(panBy({ z: 2, x: -0.5, y: -0.5 }, 1, 1)).toEqual({ z: 2, x: 0, y: 0 });
    expect(panBy({ z: 2, x: -0.5, y: -0.5 }, -3, 0)).toEqual({ z: 2, x: -1, y: -0.5 });
    fc.assert(fc.property(fc.double({ min: 0.1, max: 10, noNaN: true }), fc.double({ min: -5, max: 5, noNaN: true }), fc.double({ min: -5, max: 5, noNaN: true }), (z, x, y) => {
      const v = clampView({ z, x, y });
      return v.z >= 1 && v.z <= ZOOM_MAX && v.x <= 0 && v.y <= 0 && v.x >= 1 - v.z - 1e-9 && v.y >= 1 - v.z - 1e-9;
    }));
  });
});

describe('re-run from the earliest stage a change touches', () => {
  it('orders by the pipeline', () => {
    expect(earliestStage(['captions', 'camoverlay', 'graphics'])).toBe('camoverlay');
    expect(earliestStage(['captions', 'moves'])).toBe('moves');
    expect(earliestStage([undefined, 'nope'])).toBeNull();
    expect(earliestStage([])).toBeNull();
  });
});

describe('the captions grip keeps clear of the boxes on its row', () => {
  it('sits in the widest free span', () => {
    const lower = { x: 0.04, y: 0.74, w: 0.36, h: 0.14 };
    const cam = { x: 0.75, y: 0.6, w: 0.22, h: 0.37 };
    const x = gripX([lower, cam], [0.8, 0.98], 0.2);
    expect(x).toBeCloseTo((0.4 + 0.75) / 2, 6);
    expect(gripX([], [0.8, 0.98], 0.2)).toBeCloseTo(0.5, 6);
    expect(gripX([{ x: 0.04, y: 0.1, w: 0.9, h: 0.1 }], [0.8, 0.98], 0.2)).toBeCloseTo(0.5, 6); // not on the row
  });
  it('never overlaps a box when it fits', () => {
    fc.assert(
      fc.property(
        fc.array(fc.tuple(fc.double({ min: 0, max: 0.9, noNaN: true }), fc.double({ min: 0.05, max: 0.4, noNaN: true })), { maxLength: 3 }),
        fc.double({ min: 0.05, max: 0.3, noNaN: true }),
        (xs, w) => {
          const bs = xs.map(([x, w]) => ({ x, y: 0.8, w, h: 0.1 }));
          const c = gripX(bs, [0.8, 0.9], w);
          const free = bs.every((b) => c + w / 2 <= b.x + 1e-9 || c - w / 2 >= b.x + b.w - 1e-9);
          if (c !== 0.5) expect(free).toBe(true); // 0.5 only when nothing fits
        },
      ),
    );
  });
});

describe('the captions band shows what it crosses', () => {
  it('lists the boxes overlapping its rows', () => {
    const lower = { x: 0.04, y: 0.74, w: 0.36, h: 0.14, id: 'lt' };
    const cam = { x: 0.755, y: 0.6, w: 0.22, h: 0.375, id: 'cam' };
    expect(bandCrossing([lower, cam], 0.72, 0.775).map((b) => b.id)).toEqual(['lt', 'cam']);
    expect(bandCrossing([lower, cam], 0.3, 0.355)).toEqual([]);
    expect(bandCrossing([{ ...cam, x: 0.97 }], 0.72, 0.775)).toEqual([]); // outside the band's width
  });
});
