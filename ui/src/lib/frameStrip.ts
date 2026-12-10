// The live scrub (#22): frames a run has rendered so far, kept by output time, so the user can scrub back through
// them while the render runs and jump to the newest ("Live"). Pure helpers; the store is frames.svelte.ts.

export interface KeptFrame {
  /** Event seq of the frame (orders frames of one output time). */
  seq: number;
  /** Output time in seconds the frame shows. */
  t_out: number;
  /** Image URL: a kept frame on the server (frame_history), or a blob captured when the frame arrived. */
  src: string;
  /** True when `src` is a blob URL this page made (revoke it when dropped). */
  blob: boolean;
}

/** Most frames kept per stage; the oldest go first (a 480 px live frame is about 30 KB). */
export const KEEP_MAX = 900;

/** Insert by output time; a frame at the same output time replaces the older one (a re-rendered window). */
export function insertFrame(list: KeptFrame[], f: KeptFrame): { list: KeptFrame[]; dropped: KeptFrame[] } {
  const dropped: KeptFrame[] = [];
  const out = list.filter((x) => {
    if (Math.abs(x.t_out - f.t_out) < 1e-3) {
      dropped.push(x);
      return false;
    }
    return true;
  });
  let i = out.length;
  while (i > 0 && out[i - 1].t_out > f.t_out) i--;
  out.splice(i, 0, f);
  while (out.length > KEEP_MAX) {
    // Thin the oldest-arrived frame, never the newest one.
    let j = 0;
    for (let k = 1; k < out.length; k++) if (out[k].seq < out[j].seq) j = k;
    if (out[j] === f) break;
    dropped.push(...out.splice(j, 1));
  }
  return { list: out, dropped };
}

/** The frame to show for output time t: the last one at or before t, else the first after it. */
export function nearestFrame(list: KeptFrame[], t: number): KeptFrame | null {
  if (!list.length) return null;
  let best: KeptFrame | null = null;
  for (const f of list) {
    if (f.t_out <= t + 1e-6) best = f;
    else break;
  }
  return best ?? list[0];
}

/** The newest frame by arrival (the live edge). */
export function newestFrame(list: KeptFrame[]): KeptFrame | null {
  let best: KeptFrame | null = null;
  for (const f of list) if (!best || f.seq > best.seq) best = f;
  return best;
}

/** Step to the previous (-1) or next (+1) kept frame from output time t. */
export function stepFrame(list: KeptFrame[], t: number, dir: -1 | 1): KeptFrame | null {
  if (!list.length) return null;
  if (dir > 0) return list.find((f) => f.t_out > t + 1e-6) ?? list[list.length - 1];
  for (let i = list.length - 1; i >= 0; i--) if (list[i].t_out < t - 1e-6) return list[i];
  return list[0];
}

/** Rendered spans for the scrub track: output time is covered up to the furthest frame, with a gap where none landed
 * within `gap` seconds of each other (windows render in order, so this is usually one span). */
export function renderedSpans(list: KeptFrame[], gap: number): [number, number][] {
  const spans: [number, number][] = [];
  for (const f of list) {
    const last = spans[spans.length - 1];
    if (last && f.t_out - last[1] <= gap) last[1] = f.t_out;
    else spans.push([f.t_out, f.t_out]);
  }
  return spans;
}
