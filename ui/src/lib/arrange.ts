// Direct manipulation of the video (#20): the gesture maths, pure functions; the view only tracks pointers.
// - a graphic snaps to one of the feedback `place` anchors (rushes.feedback/1: the graphics stage tries it first);
// - the camera overlay snaps to a corner (`camoverlay.corner`, all four once serve takes the key: capabilities.cam_corner);
// - the captions band moves vertically (`captions.position`, the baseline as a share of the frame height);
// - a camera move's crop is dragged and pinched (a `move:` change: params {centre, scale});
// - the preview itself zooms and pans (a view only, never an edit).
// Boxes are frame fractions, as the review pack gives them.
import type { Box } from './types';

export const PLACES = ['top-left', 'top-center', 'top-right', 'center', 'bottom-left', 'bottom-center', 'bottom-right'] as const;
export type Place = (typeof PLACES)[number];
export const CORNERS = ['bottom-left', 'bottom-right'] as const;
export const CORNERS4 = ['top-left', 'top-right', 'bottom-left', 'bottom-right'] as const;
export type Corner = (typeof CORNERS4)[number];

/** What a box can be moved to, and the change that says so; null when nothing in feedback can place it. */
export type Arrangeable = { kind: 'graphic'; places: readonly Place[] } | { kind: 'camera'; places: readonly Corner[] };

/** Where the camera may go: every corner when serve takes camoverlay.corner (capabilities.cam_corner), else only the
 * corner it is in (it can still be resized; camoverlay.size is a reviewed key). */
export function cameraPlaces(camCorner: boolean, box: Box): readonly Corner[] {
  return camCorner ? CORNERS4 : [nearest(box, CORNERS4, MARGIN_CAMERA)];
}

export function arrangeable(id: string, owner?: string, opts: { camCorner?: boolean; box?: Box } = {}): Arrangeable | null {
  if (id.startsWith('graphic:')) return { kind: 'graphic', places: PLACES };
  if (id.startsWith('overlay:') && owner === 'camoverlay')
    return { kind: 'camera', places: opts.box ? cameraPlaces(opts.camCorner ?? true, opts.box) : CORNERS4 };
  return null;
}

const MARGIN_CAMERA = 0.025;
const MARGIN = { graphic: 0.04, camera: MARGIN_CAMERA };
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

const r3 = (v: number) => Math.round(v * 1000) / 1000;

// ---- the captions band (captions.position: the last line's baseline, a share of the frame height from the top)
export const BASELINE_MIN = 0.1;
export const BASELINE_MAX = 0.98;
export const BASELINE_DEFAULT = 0.915; // the base profile's captions.position

/** The baseline the captions sit on now: the most common one in the pack's placements. */
export function baselineOf(captions: { placement?: { baseline?: number } | null }[]): number {
  const n = new Map<number, number>();
  for (const c of captions) {
    const b = c.placement?.baseline;
    if (typeof b === 'number' && Number.isFinite(b)) n.set(b, (n.get(b) ?? 0) + 1);
  }
  let best = BASELINE_DEFAULT;
  let k = 0;
  for (const [b, c] of n) if (c > k) [best, k] = [b, c];
  return best;
}
/** The baseline after a vertical drag of `dy` (a share of the frame height), rounded to 3 places and kept in range. */
export const dragBaseline = (from: number, dy: number): number => clamp(r3(from + dy), BASELINE_MIN, BASELINE_MAX);
/** Arrow keys: a hundredth per press, a tenth with Shift. */
export const nudgeBaseline = (from: number, dir: -1 | 1, big = false): number => dragBaseline(from, dir * (big ? 0.1 : 0.01));

/** The boxes the captions band crosses: those overlapping its rows [top, bottom] within its width [lo, hi] (all
 *  fractions of the picture). The studio shows the clash; where the captions really land is the captions stage's
 *  call (it moves a cue that would cover an overlay). */
export function bandCrossing<B extends { x: number; y: number; w: number; h: number }>(boxes: readonly B[], top: number, bottom: number, lo = 0.04, hi = 0.96): B[] {
  return boxes.filter((b) => b.y < bottom && b.y + b.h > top && b.x < hi && b.x + b.w > lo);
}

/** Where the captions band's grip goes across the picture (0-1, its centre): the middle of the widest free span of
 *  the band's row, so it never lands on a lower third or the camera beside it. `row` is the grip's [top, bottom] and
 *  `w` its width, as fractions of the picture; a box only blocks when it overlaps that row. */
export function gripX(boxes: readonly { x: number; y: number; w: number; h: number }[], row: readonly [number, number], w: number, lo = 0.04, hi = 0.96): number {
  const cuts = boxes
    .filter(({ y, h }) => y < row[1] && y + h > row[0])
    .map(({ x, w: bw }) => [Math.max(lo, x), Math.min(hi, x + bw)] as const)
    .filter(([a, b]) => b > a)
    .sort((a, b) => a[0] - b[0]);
  let best: [number, number] = [lo, lo];
  let at = lo;
  for (const [a, b] of [...cuts, [hi, hi] as const]) {
    if (a - at > best[1] - best[0]) best = [at, a];
    at = Math.max(at, b);
  }
  const mid = (best[0] + best[1]) / 2;
  return best[1] - best[0] < w ? 0.5 : mid; // nowhere fits: the middle, as before
}

// ---- a camera move's framing (rushes.feedback: a move: change with params {centre: [x, y], scale})
export const SCALE_MIN = 1;
export const SCALE_MAX = 3; // rushes.feedback.MOVE_SCALE_MAX; the moves stage caps it again by the source's headroom
export interface Framing {
  cx: number;
  cy: number;
  scale: number;
}
/** The framing a move ends on (a punch-in holds it). */
export function framingOf(m: { scale0: number; scale1: number; centre?: number[][] | null }): Framing {
  const c = m.centre?.[1] ?? m.centre?.[0] ?? [0.5, 0.5];
  return { cx: c[0], cy: c[1], scale: m.scale1 };
}
/** rushes.render.camera.clamp_centre: the nearest centre whose 1/s crop lies inside the picture. */
export function clampCentre(cx: number, cy: number, s: number): [number, number] {
  const h = 0.5 / Math.max(1, s);
  return [clamp(cx, h, 1 - h), clamp(cy, h, 1 - h)];
}
/** The crop rectangle of a framing (frame fractions; the crop keeps the frame's aspect). */
export function cropRect(f: Framing): Box {
  const w = 1 / Math.max(1, f.scale);
  const [cx, cy] = clampCentre(f.cx, f.cy, f.scale);
  return { x: cx - w / 2, y: cy - w / 2, w, h: w };
}
const r4 = (v: number) => Math.round(v * 10000) / 10000;
function framed(cx: number, cy: number, s: number): Framing {
  const [x, y] = clampCentre(cx, cy, s);
  return { cx: r4(x), cy: r4(y), scale: r4(s) };
}
/** The crop moved by (dx, dy) frame fractions: the centre follows, the crop stays inside the picture. */
export const dragCentre = (f: Framing, dx: number, dy: number): Framing => framed(f.cx + dx, f.cy + dy, f.scale);
/** The crop scaled by k (a pinch, the wheel, +/-), within 1..max (max: SCALE_MAX, or lower for the headroom). */
export function pinchScale(f: Framing, k: number, max = SCALE_MAX): Framing {
  const s = clamp(f.scale * k, SCALE_MIN, Math.min(SCALE_MAX, max));
  return framed(f.cx, f.cy, s);
}

// ---- the preview's own zoom and pan (a view: never written anywhere)
export const ZOOM_MAX = 4;
/** z: zoom (1 = fit); x, y: where the content's top-left sits, as a share of the stage (0 or below). */
export interface View {
  z: number;
  x: number;
  y: number;
}
export const FIT: View = { z: 1, x: 0, y: 0 };
export function clampView(v: View): View {
  const z = clamp(v.z, 1, ZOOM_MAX);
  return { z, x: clamp(v.x, 1 - z, 0), y: clamp(v.y, 1 - z, 0) };
}
/** Zoom by k about the stage point (px, py) (shares of the stage): that point of the picture stays under the fingers. */
export function zoomAt(v: View, k: number, px: number, py: number): View {
  const z = clamp(v.z * k, 1, ZOOM_MAX);
  const ux = (px - v.x) / v.z;
  const uy = (py - v.y) / v.z;
  return clampView({ z, x: px - z * ux, y: py - z * uy });
}
/** Pan by (dx, dy) shares of the stage (two fingers, or a drag on the zoomed picture). */
export const panBy = (v: View, dx: number, dy: number): View => clampView({ z: v.z, x: v.x + dx, y: v.y + dy });

// ---- "re-run from <stage>": the earliest stage the changes touch, in pipeline order (rushes.pipeline.STAGE_NAMES)
export const STAGES = ['ingest', 'analyze', 'transcribe', 'retakes', 'plan', 'cut', 'scan', 'picture', 'broll', 'audio', 'matte', 'skin', 'bokeh', 'moves', 'camoverlay', 'graphics', 'captions', 'sfx', 'render', 'qa', 'package', 'thumbnails', 'shorts'];
export function earliestStage(stages: (string | undefined)[]): string | null {
  let best = -1;
  for (const s of stages) {
    const i = s ? STAGES.indexOf(s) : -1;
    if (i >= 0 && (best < 0 || i < best)) best = i;
  }
  return best >= 0 ? STAGES[best] : null;
}
