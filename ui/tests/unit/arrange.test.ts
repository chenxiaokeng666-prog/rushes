import { describe, expect, it } from 'vitest';
import fc from 'fast-check';
import { arrangeable, CORNERS, CORNERS4, nearest, PLACES, placeBox, resized, SIZE_MAX, SIZE_MIN, step } from '../../src/lib/arrange';

const lt = { x: 0.04, y: 0.74, w: 0.36, h: 0.14 };

describe('arrange (drag-to-place)', () => {
  it('knows what feedback can place', () => {
    expect(arrangeable('graphic:lower-third:4a7c19e2b0')).toEqual({ kind: 'graphic', places: PLACES });
    expect(arrangeable('overlay:camoverlay:9b3e2d7a41', 'camoverlay')).toEqual({ kind: 'camera', places: CORNERS4 });
    const cam = { x: 0.755, y: 0.6, w: 0.22, h: 0.375 };
    expect(arrangeable('overlay:camoverlay:9b3e2d7a41', 'camoverlay', { camCorner: false, box: cam })).toEqual({ kind: 'camera', places: ['bottom-right'] });
    expect(arrangeable('overlay:pip:1234567890', 'picture')).toBeNull();
    expect(arrangeable('caption:1234567890')).toBeNull();
  });
  it('places a box at each anchor inside the frame and finds it again', () => {
    for (const p of PLACES) {
      const b = placeBox(lt, p);
      expect(b.x).toBeGreaterThanOrEqual(0);
      expect(b.x + b.w).toBeLessThanOrEqual(1);
      expect(b.y + b.h).toBeLessThanOrEqual(1);
      expect(nearest(b, PLACES)).toBe(p);
    }
    expect(placeBox(lt, 'top-right')).toMatchObject({ x: 0.6, y: 0.04 });
    expect(nearest(lt, PLACES)).toBe('bottom-left');
  });
  it('snaps any drop to the nearest allowed place', () => {
    fc.assert(
      fc.property(fc.double({ min: 0, max: 0.64, noNaN: true }), fc.double({ min: 0, max: 0.86, noNaN: true }), (x, y) => {
        const p = nearest({ ...lt, x, y }, PLACES);
        const d = (q: string) => { const b = placeBox(lt, q); return (b.x - x) ** 2 + (b.y - y) ** 2; };
        return PLACES.every((q) => d(p) <= d(q) + 1e-12);
      }),
    );
    expect(nearest({ ...lt, x: 0.1, y: 0.1 }, CORNERS)).toBe('bottom-left');
    expect(nearest({ ...lt, x: 0.6, y: 0.1 }, CORNERS)).toBe('bottom-right');
  });
  it('steps between places with arrow keys and stops at an edge', () => {
    expect(step('bottom-left', PLACES, 1, 0, lt)).toBe('bottom-center');
    expect(step('bottom-center', PLACES, 1, 0, lt)).toBe('bottom-right');
    expect(step('bottom-right', PLACES, 1, 0, lt)).toBe('bottom-right');
    expect(step('bottom-left', PLACES, 0, -1, lt)).toBe('center');
    expect(step('bottom-left', CORNERS, 0, -1, lt)).toBe('bottom-left');
    expect(step('bottom-left', CORNERS, 1, 0, lt)).toBe('bottom-right');
  });
  it('resizes the camera within camoverlay.size bounds, keeping its aspect', () => {
    const cam = { x: 0.755, y: 0.6, w: 0.22, h: 0.375 };
    expect(resized(cam, 0.33).h / 0.33).toBeCloseTo(cam.h / cam.w, 6);
    expect(resized(cam, 2).w).toBe(SIZE_MAX);
    expect(resized(cam, 0).w).toBe(SIZE_MIN);
  });
});
