// Drag-to-place (#20): a graphic snaps to one of the feedback `place` anchors (rushes.feedback/1: the graphics stage
// tries that anchor first), the camera overlay to a bottom corner (camoverlay places itself in a bottom corner).
// Boxes are frame fractions, as the review pack gives them. Pure functions: the view only tracks pointers.
import type { Box } from './types';

export const PLACES = ['top-left', 'top-center', 'top-right', 'center', 'bottom-left', 'bottom-center', 'bottom-right'] as const;
export type Place = (typeof PLACES)[number];
export const CORNERS = ['bottom-left', 'bottom-right'] as const;
export type Corner = (typeof CORNERS)[number];

/** What a box can be moved to, and the change that says so; null when nothing in feedback can place it. */
export type Arrangeable = { kind: 'graphic'; places: readonly Place[] } | { kind: 'camera'; places: readonly Corner[] };

export function arrangeable(id: string, owner?: string): Arrangeable | null {
  if (id.startsWith('graphic:')) return { kind: 'graphic', places: PLACES };
  if (id.startsWith('overlay:') && owner === 'camoverlay') return { kind: 'camera', places: CORNERS };
  return null;
}

const MARGIN = { graphic: 0.04, camera: 0.025 };
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** The box placed at an anchor, keeping its size. */
export function placeBox(b: Box, place: string, margin = MARGIN.graphic): Box {
  const [v, h] = place === 'center' ? ['middle', 'center'] : place.split('-');
  const x = h === 'left' ? margin : h === 'right' ? 1 - margin - b.w : (1 - b.w) / 2;
  const y = v === 'top' ? margin : v === 'bottom' ? 1 - margin - b.h : (1 - b.h) / 2;
  return { ...b, x: clamp(x, 0, 1 - b.w), y: clamp(y, 0, 1 - b.h) };
}

/** The anchor nearest to where the box is now (by its centre). */
export function nearest<P extends string>(b: Box, places: readonly P[], margin = MARGIN.graphic): P {
  let best = places[0];
  let d = Infinity;
  for (const p of places) {
    const q = placeBox(b, p, margin);
    const dd = (q.x - b.x) ** 2 + (q.y - b.y) ** 2;
    if (dd < d) [best, d] = [p, dd];
  }
  return best;
}

/** The next anchor in a direction (arrow keys), or the same one at an edge. */
export function step<P extends string>(from: P, places: readonly P[], dx: number, dy: number, b: Box, margin = MARGIN.graphic): P {
  const at = placeBox(b, from, margin);
  let best = from;
  let d = Infinity;
  for (const p of places) {
    if (p === from) continue;
    const q = placeBox(b, p, margin);
    const mx = q.x - at.x;
    const my = q.y - at.y;
    if ((dx && Math.sign(mx) !== dx) || (dy && Math.sign(my) !== dy) || (dx && Math.abs(mx) < 1e-6) || (dy && Math.abs(my) < 1e-6)) continue;
    const dd = (dx ? 0 : mx ** 2 * 4) + (dy ? 0 : my ** 2 * 4) + mx ** 2 + my ** 2;
    if (dd < d) [best, d] = [p, dd];
  }
  return best;
}

export const marginFor = (a: Arrangeable) => MARGIN[a.kind];

/** camoverlay.size is the overlay's width as a share of the frame width (rushes.picture.camoverlay.corner_size). */
export const SIZE_MIN = 0.08;
export const SIZE_MAX = 0.45;
export function resized(b: Box, w: number): Box {
  const nw = clamp(w, SIZE_MIN, SIZE_MAX);
  const k = nw / b.w;
  return { ...b, w: nw, h: clamp(b.h * k, 0.02, 1) };
}

export const placeLabel = (p: string) => p.replace('-', ' ');
