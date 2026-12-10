import { describe, expect, it } from 'vitest';
import { lanes, laneKind, laneLabel, reduceAll, waitsList, waitText, withSchedStatus } from '../../src/lib/runModel';
import { insertFrame, KEEP_MAX, nearestFrame, newestFrame, renderedSpans, stepFrame, type KeptFrame } from '../../src/lib/frameStrip';
import type { RushesEvent } from '../../src/lib/types';

let seq = 0;
const base = () => ({ schema: 'rushes.event/1' as const, seq: seq++, t: 1000 + seq, run: 'r1' });
const runStart = (stages: string[]) => ({ ...base(), type: 'run_start', stage: null, stages, take: 't', outdir: 'o', profile: 'p' }) as RushesEvent;
const start = (stage: string, index: number) => ({ ...base(), type: 'start', stage, layer: 'picture', index, of: 4 }) as RushesEvent;
const ev = (o: Record<string, unknown>) => ({ ...base(), ...o }) as unknown as RushesEvent;

describe('SCHED lanes in the run model', () => {
  it('takes lane and waits_on from progress and considering events', () => {
    const r = reduceAll([
      runStart(['matte', 'bokeh', 'render']),
      start('matte', 0),
      ev({ type: 'progress', stage: 'matte', fraction: 0.4, lane: 'worker-5080', waits_on: [] }),
      ev({ type: 'considering', stage: 'bokeh', question: 'where', candidates: [], lane: 'worker-5080', waits_on: 'matte' }),
      ev({ type: 'considering', stage: 'render', question: 'where', candidates: [], lane: 'local-vaapi', waits_on: ['captions', 'bokeh'] }),
    ]);
    expect(r.stages.matte.lane).toBe('worker-5080');
    expect(r.stages.matte.waits_on).toEqual([]);
    expect(r.stages.bokeh.lane).toBe('worker-5080');
    expect(r.stages.bokeh.waits_on).toEqual(['matte']);
    expect(r.stages.render.waits_on).toEqual(['captions', 'bokeh']);
    // An agent `considering` with no SCHED fields leaves the stage alone.
    const r2 = reduceAll([runStart(['matte']), ev({ type: 'considering', stage: 'matte', question: 'q', candidates: [] })]);
    expect(r2.stages.matte.lane).toBeNull();
  });

  it('fills lanes and waits from run state, the stream winning; nothing when absent', () => {
    const r = reduceAll([runStart(['matte', 'bokeh']), start('matte', 0), ev({ type: 'progress', stage: 'matte', lane: 'worker-5080' })]);
    const v = withSchedStatus(r, { matte: { status: 'done', lane: 'local-cpu' }, bokeh: { status: 'done', lane: 'worker-5080', waits_on: ['matte'] } });
    expect(v.stages.matte.lane).toBe('worker-5080');
    expect(v.stages.bokeh.lane).toBe('worker-5080');
    expect(v.stages.bokeh.waits_on).toEqual(['matte']);
    expect(withSchedStatus(r, { matte: { status: 'done' } })).toBe(r);
    expect(withSchedStatus(r, null)).toBe(r);
  });

  it('groups stages by lane in machine order, with running and queued stages', () => {
    const r = withSchedStatus(
      reduceAll([runStart(['ingest', 'matte', 'bokeh', 'render']), start('ingest', 0), ev({ type: 'done', stage: 'ingest', secs: 1, cache: 'miss' }), start('matte', 1), ev({ type: 'progress', stage: 'matte', fraction: 0.5, lane: 'worker-5080' })]),
      { ingest: { lane: 'local-cpu' }, bokeh: { lane: 'worker-5080', waits_on: ['matte'] }, render: { lane: 'local-vaapi', waits_on: ['bokeh'] } },
    );
    const rows = lanes(r);
    expect(rows.map((x) => x.id)).toEqual(['local-cpu', 'local-vaapi', 'worker-5080']);
    expect(rows[0].done).toBe(1);
    expect(rows[2].running.map((s) => s.name)).toEqual(['matte']);
    expect(rows[2].queued.map((s) => s.name)).toEqual(['bokeh']);
    expect(waitText('bokeh', r)).toBe('for bokeh');
    expect(waitText('worker-5080 busy', r)).toBe('worker-5080 busy');
    expect(lanes(reduceAll([runStart(['matte'])]))).toEqual([]);
  });

  it('labels lanes for people', () => {
    expect(laneLabel('local-cpu')).toBe('local CPU');
    expect(laneLabel('local-vaapi')).toBe('local VAAPI');
    expect(laneLabel('worker-5080')).toBe('5080 worker');
    expect(laneKind('worker-5080')).toBe('remote');
    expect(laneKind('local-vaapi')).toBe('gpu');
    expect(laneKind('local-cpu')).toBe('cpu');
    expect(waitsList(null)).toEqual([]);
    expect(waitsList('matte')).toEqual(['matte']);
  });
});

const f = (seq: number, t_out: number): KeptFrame => ({ seq, t_out, src: `f${seq}`, blob: false });

describe('live scrub frames', () => {
  it('keeps frames by output time; the same output time is replaced', () => {
    let list: KeptFrame[] = [];
    for (const x of [f(1, 5), f(2, 1), f(3, 9)]) list = insertFrame(list, x).list;
    expect(list.map((x) => x.t_out)).toEqual([1, 5, 9]);
    const r = insertFrame(list, f(4, 5));
    expect(r.list.map((x) => x.seq)).toEqual([2, 4, 3]);
    expect(r.dropped.map((x) => x.seq)).toEqual([1]);
  });

  it('drops the oldest-arrived frames past the cap, never the new one', () => {
    let list: KeptFrame[] = [];
    for (let i = 0; i < KEEP_MAX + 5; i++) list = insertFrame(list, f(i, i * 0.5)).list;
    expect(list.length).toBe(KEEP_MAX);
    expect(list[0].seq).toBe(5);
    expect(newestFrame(list)?.seq).toBe(KEEP_MAX + 4);
  });

  it('finds the frame for a time, steps between frames, and spans what is rendered', () => {
    const list = [f(1, 1), f(2, 5), f(3, 9), f(4, 30)];
    expect(nearestFrame(list, 6)?.t_out).toBe(5);
    expect(nearestFrame(list, 0.2)?.t_out).toBe(1);
    expect(nearestFrame([], 3)).toBeNull();
    expect(stepFrame(list, 5, 1)?.t_out).toBe(9);
    expect(stepFrame(list, 5, -1)?.t_out).toBe(1);
    expect(stepFrame(list, 30, 1)?.t_out).toBe(30);
    expect(renderedSpans(list, 5)).toEqual([
      [1, 9],
      [30, 30],
    ]);
  });
});
