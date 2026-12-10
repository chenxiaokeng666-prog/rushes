// Which run of a take to lead with (#16), and how a run that stopped half-way is described (#18).
// A take folder holds one run folder per profile (`_rushes/<profile>`); several can exist side by side.
import type { Status, TakeRun } from './types';

/** A take's run row as listed by GET /api/takes, with `updated` (serve sends it since GUI3; older servers do not). */
export type RunRow = TakeRun & { updated?: number | null };

/** Newest time a run folder records: serve's `updated` when present, else the latest stage time in its status. */
export function runTime(row: RunRow, status?: Status | null): number | null {
  if (typeof row.updated === 'number') return row.updated;
  let best: number | null = null;
  for (const st of Object.values(status?.stages ?? {})) {
    const t = st.at ? Date.parse(st.at) / 1000 : NaN;
    if (!Number.isNaN(t) && (best === null || t > best)) best = t;
  }
  return best;
}

/** Runs in the order to show them: the running one first, then newest first; unknown times keep serve's order. */
export function orderRuns(rows: RunRow[], times: Record<string, number | null | undefined> = {}): RunRow[] {
  return rows
    .map((r, i) => ({ r, i, t: times[r.profile] ?? runTime(r) }))
    .sort((a, b) => Number(!!b.r.running) - Number(!!a.r.running) || (b.t ?? -Infinity) - (a.t ?? -Infinity) || a.i - b.i)
    .map((x) => x.r);
}

/** The run a take view should open on: the running run, else the newest. */
export function leadRun(rows: RunRow[], times: Record<string, number | null | undefined> = {}): RunRow | undefined {
  return orderRuns(rows, times)[0];
}

export interface Interrupted {
  stage: string;
  at: number | null;
  /** Stages that finished before it stopped (kept: a resumed run takes them from the cache). */
  done: number;
}

/**
 * A run that stopped before it finished without a stage failing on its own: the stage it was on is recorded as
 * failed with kind "interrupted" (Ctrl-C, a cancel, or `rushes serve` stopping, which cancels its runs).
 */
export function interrupted(status: Status | null | undefined): Interrupted | null {
  const stages = Object.entries(status?.stages ?? {});
  const hit = stages.find(([, s]) => s.status === 'failed' && (s.kind === 'interrupted' || s.error === 'interrupted'));
  if (!hit) return null;
  const at = hit[1].at ? Date.parse(hit[1].at) / 1000 : NaN;
  return { stage: hit[0], at: Number.isNaN(at) ? null : at, done: stages.filter(([, s]) => s.status === 'done').length };
}

const STATUS_TEXT: Record<string, string> = { done: 'Finished', failed: 'Stopped', partial: 'Part done', none: 'Not run' };
export const runStatusText = (row: RunRow): string => (row.running ? 'Running' : (STATUS_TEXT[row.status] ?? row.status));

/** "just now", "5 min ago", "3 h ago", "2 days ago", or a date. */
export function ago(t: number | null | undefined, now = Date.now() / 1000): string {
  if (t == null) return '';
  const d = Math.max(0, now - t);
  if (d < 60) return 'just now';
  if (d < 3600) return `${Math.round(d / 60)} min ago`;
  if (d < 86400) return `${Math.round(d / 3600)} h ago`;
  if (d < 7 * 86400) return `${Math.round(d / 86400)} day${Math.round(d / 86400) === 1 ? '' : 's'} ago`;
  return new Date(t * 1000).toISOString().slice(0, 10);
}
