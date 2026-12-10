import { describe, expect, it } from 'vitest';
import { ago, interrupted, leadRun, orderRuns, runTime, type RunRow } from '../../src/lib/runs';

const row = (profile: string, extra: Partial<RunRow> = {}): RunRow => ({ profile, outdir: '', status: 'partial', master: false, draft: false, running: null, ...extra });

describe('runs (#16, #18)', () => {
  it('leads with the running run, then the newest', () => {
    const old = row('screen-tutorial', { status: 'failed', updated: 100 });
    const live = row('walkthrough', { running: 'r1', updated: 50 });
    const fresh = row('talking-head', { updated: 200 });
    expect(leadRun([old, live, fresh])?.profile).toBe('walkthrough');
    expect(leadRun([old, fresh])?.profile).toBe('talking-head');
    expect(orderRuns([old, fresh]).map((r) => r.profile)).toEqual(['talking-head', 'screen-tutorial']);
  });

  it('falls back to stage times from status, and keeps serve order when nothing is known', () => {
    const a = row('a');
    const b = row('b');
    expect(leadRun([a, b])?.profile).toBe('a');
    expect(leadRun([a, b], { b: 10, a: 5 })?.profile).toBe('b');
    expect(runTime(a, { schema: 's', take: 't', profile: 'a', stages: { x: { status: 'done', at: '2026-12-08T17:00:00Z' }, y: { status: 'done', at: '2026-12-09T17:00:00Z' } } })).toBe(Date.parse('2026-12-09T17:00:00Z') / 1000);
  });

  it('recognises a run stopped half-way (kind interrupted) and counts the kept stages', () => {
    const st = { schema: 's', take: 't', profile: 'p', stages: { a: { status: 'done' }, b: { status: 'done' }, matte: { status: 'failed', kind: 'interrupted', error: 'interrupted', at: '2026-12-08T17:21:04Z' } } };
    expect(interrupted(st)).toEqual({ stage: 'matte', at: Date.parse('2026-12-08T17:21:04Z') / 1000, done: 2 });
    expect(interrupted({ ...st, stages: { a: { status: 'failed', kind: 'stage_failed' } } })).toBeNull();
    expect(interrupted(null)).toBeNull();
  });

  it('says how long ago', () => {
    expect(ago(1000, 1030)).toBe('just now');
    expect(ago(1000, 1000 + 300)).toBe('5 min ago');
    expect(ago(1000, 1000 + 7200)).toBe('2 h ago');
    expect(ago(1000, 1000 + 86400)).toBe('1 day ago');
    expect(ago(null)).toBe('');
  });
});
