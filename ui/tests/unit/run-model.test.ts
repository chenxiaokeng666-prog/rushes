import { describe, expect, it } from 'vitest';
import { emptyRun, reduce, reduceAll, runEta, headline, deviceLabel, leadStage, overallProgress, stageEta, stageSpeed, withSchedStatus } from '../../src/lib/runModel';
import type { RushesEvent } from '../../src/lib/types';

let seq = 0;
const base = (run = 'r1') => ({ schema: 'rushes.event/1' as const, seq: seq++, t: 1000 + seq, run });
const start = (stages: string[], run = 'r1', deps?: Record<string, string[]>, mode?: string): RushesEvent => ({
  ...base(run), type: 'run_start', stage: null, stages, deps, mode, take: 'take', outdir: 'out', profile: 'talking-head',
});
const st = (stage: string, index: number, of: number, layer = 'picture'): RushesEvent => ({ ...base(), type: 'start', stage, layer, index, of });
const done = (stage: string, secs = 1, cache: 'hit' | 'miss' | 'skip' = 'miss'): RushesEvent => ({ ...base(), type: 'done', stage, secs, cache });

describe('run model', () => {
  it('folds a run into stage states in order', () => {
    seq = 0;
    const s = reduceAll([start(['ingest', 'cut', 'matte']), st('ingest', 0, 3, 'source'), done('ingest', 2), st('cut', 1, 3, 'words')]);
    expect(s.order).toEqual(['ingest', 'cut', 'matte']);
    expect(s.stages.ingest.status).toBe('done');
    expect(s.stages.ingest.secs).toBe(2);
    expect(s.stages.cut.status).toBe('running');
    expect(s.stages.cut.layer).toBe('words');
    expect(s.stages.matte.status).toBe('waiting');
    expect(s.current).toBe('cut');
    expect(s.doneCount).toBe(1);
  });

  it('a new run_start resets the model (the socket stays open across runs)', () => {
    seq = 0;
    let s = reduceAll([start(['a', 'b']), st('a', 0, 2), done('a')]);
    s = reduce(s, start(['b'], 'r2'));
    expect(s.run).toBe('r2');
    expect(s.order).toEqual(['b']);
    expect(s.stages.a).toBeUndefined();
    expect(s.doneCount).toBe(0);
  });

  it('ignores events of another run id without a run_start', () => {
    seq = 0;
    const s = reduceAll([start(['a']), { ...st('a', 0, 1), run: 'other' }]);
    expect(s.stages.a.status).toBe('waiting');
  });

  it('progress, previews, frames, device and gates land on their stage', () => {
    seq = 0;
    const s = reduceAll([
      start(['matte', 'qa']),
      st('matte', 0, 2),
      { ...base(), type: 'device', stage: 'matte', backend: 'remote:worker', engine: 'matte/birefnet' },
      { ...base(), type: 'progress', stage: 'matte', piece: 2, pieces: 8, frames: 300, fps: 14.2, eta_s: 76 },
      { ...base(), type: 'frame', stage: 'matte', path: 'work/live/matte.jpg', kind: 'matte', t_out: 16.1 },
      done('matte', 30),
      st('qa', 1, 2, 'gate'),
      { ...base(), type: 'gate', stage: 'qa', gate: 'loudness', ok: true, warn_only: false },
      { ...base(), type: 'gate', stage: 'qa', gate: 'pause_floor', ok: false, warn_only: true },
      { ...base(), type: 'preview', stage: 'qa', path: 'out/contact.jpg', kind: 'image' },
    ]);
    const m = s.stages.matte;
    expect(m.piece).toBe(2);
    expect(m.pieces).toBe(8);
    expect(m.fps).toBe(14.2);
    expect(m.backend).toBe('remote:worker');
    expect(m.engine).toBe('matte/birefnet');
    expect(m.frame?.path).toBe('work/live/matte.jpg');
    expect(m.frame?.seq).toBeGreaterThan(0);
    expect(m.fraction).toBe(1);
  });

  it('done sets fraction to 1 and records cache', () => {
    seq = 0;
    const s = reduceAll([start(['a']), st('a', 0, 1), done('a', 3, 'hit')]);
    expect(s.stages.a.fraction).toBe(1);
    expect(s.stages.a.cache).toBe('hit');
  });

  it('gates, previews and the latest frame are tracked', () => {
    seq = 0;
    const s = reduceAll([
      start(['qa']),
      st('qa', 0, 1, 'gate'),
      { ...base(), type: 'gate', stage: 'qa', gate: 'loudness', ok: true, warn_only: false },
      { ...base(), type: 'gate', stage: 'qa', gate: 'pause_floor', ok: false, warn_only: true },
      { ...base(), type: 'preview', stage: 'qa', path: 'out/contact.jpg', kind: 'image' },
    ]);
    expect(s.gates.map((g) => g.gate)).toEqual(['loudness', 'pause_floor']);
    expect(s.gates[1].warn_only).toBe(true);
    expect(s.previews).toEqual([{ stage: 'qa', path: 'out/contact.jpg', kind: 'image', seq: expect.any(Number) }]);
    expect(s.stages.qa.previews).toHaveLength(1);
  });

  it('error and run_end finish the run', () => {
    seq = 0;
    const s = reduceAll([
      start(['a', 'b']),
      st('a', 0, 2),
      { ...base(), type: 'error', stage: 'a', kind: 'interrupted', message: 'stopped', fix: 'run again' },
      { ...base(), type: 'run_end', stage: null, ok: false, failed: 'a', secs: 4 },
    ]);
    expect(s.stages.a.status).toBe('failed');
    expect(s.stages.a.error?.kind).toBe('interrupted');
    expect(s.ended).toBe(true);
    expect(s.ok).toBe(false);
    expect(s.failed).toBe('a');
    expect(s.current).toBeNull();
  });

  it('a stage without fraction gets one from piece of pieces', () => {
    seq = 0;
    const s = reduceAll([start(['a']), st('a', 0, 1), { ...base(), type: 'progress', stage: 'a', piece: 0, pieces: 4 }]);
    expect(s.stages.a.fraction).toBeCloseTo(0.25);
  });

  it('ETA adds the remaining stages last known durations to the current stage ETA', () => {
    seq = 0;
    const s = reduceAll([start(['a', 'b', 'c']), st('a', 0, 3), { ...base(), type: 'progress', stage: 'a', fraction: 0.5, eta_s: 10 }]);
    expect(runEta(s, { b: 5, c: 7 })).toBe(22);
    expect(runEta(s, { b: 5 })).toBe(20);
    expect(runEta(emptyRun(), {})).toBeNull();
  });

  it('ETA follows the emitted DAG critical path through matte, camoverlay and render', () => {
    seq = 0;
    const stages = ['matte', 'skin', 'bokeh', 'camoverlay', 'graphics', 'captions', 'render', 'qa', 'package', 'thumbnails', 'shorts'];
    const deps = {
      matte: [], skin: ['matte'], bokeh: ['matte'], camoverlay: ['matte'], graphics: [], captions: [],
      render: ['matte', 'skin', 'bokeh', 'camoverlay', 'graphics', 'captions'],
      qa: ['matte', 'skin', 'bokeh', 'camoverlay', 'graphics', 'captions', 'render'],
      package: ['matte', 'skin', 'bokeh', 'camoverlay', 'graphics', 'captions', 'render'],
      thumbnails: ['matte', 'skin', 'bokeh', 'camoverlay', 'graphics', 'captions', 'render'],
      shorts: ['matte', 'skin', 'bokeh', 'camoverlay', 'graphics', 'captions', 'render'],
    };
    const s = reduceAll([
      start(stages, 'r1', deps, 'dag'),
      st('matte', 0, stages.length),
      { ...base(), type: 'progress', stage: 'matte', eta_s: 10, waits_on: ['work/picture.json'] } as RushesEvent,
    ]);
    expect(s.deps).toEqual(deps);
    expect(runEta(s, {
      skin: 6, bokeh: 7, camoverlay: 15, graphics: 20, captions: 5, render: 12,
      qa: 4, package: 2, thumbnails: 3, shorts: 6,
    })).toBe(43);
  });

  it('takes the DAG from status when an older run_start omitted it', () => {
    seq = 0;
    const r = reduceAll([start(['matte', 'camoverlay', 'render']), st('matte', 0, 3), { ...base(), type: 'progress', stage: 'matte', eta_s: 10 }]);
    const s = withSchedStatus(r, null, { matte: [], camoverlay: ['matte'], render: ['camoverlay'] }, 'dag');
    expect(s.mode).toBe('dag');
    expect(s.deps).toEqual({ matte: [], camoverlay: ['matte'], render: ['camoverlay'] });
    expect(runEta(s, { camoverlay: 5, render: 7 })).toBe(22);
  });

  it.each([
    ['serial', 'serial'],
    ['unknown', 'future-mode'],
  ])('ETA accumulates all remaining stages for %s schedule mode', (_case, mode) => {
    seq = 0;
    const deps = { a: [], b: [], c: ['a', 'b'] };
    const s = reduceAll([
      start(['a', 'b', 'c'], 'r1', deps, mode),
      st('a', 0, 3),
      { ...base(), type: 'progress', stage: 'a', eta_s: 12 },
      st('b', 1, 3),
      { ...base(), type: 'progress', stage: 'b', eta_s: 5 },
    ]);
    expect(s.mode).toBe(mode);
    expect(runEta(s, { c: 7 })).toBe(22);
  });

  it('ETA uses expected cost when a running or waiting stage has no history', () => {
    seq = 0;
    const deps = { root: [], after: ['root'] };
    const s = reduceAll([start(['root', 'after'], 'r1', deps), st('root', 0, 2)]);
    expect(runEta(s, { after: 5 })).toBe(10);
    const live = reduce(s, { ...base(), type: 'progress', stage: 'root', eta_s: 10 });
    expect(runEta(live, {})).toBe(18);
  });

  it('derives live stage speed and ETA from fraction and elapsed time when no frames are reported', () => {
    seq = 0;
    const s = reduceAll([start(['scan']), st('scan', 0, 1), { ...base(), type: 'progress', stage: 'scan', fraction: 0.25 }]);
    const scan = s.stages.scan;
    const now = scan.started! + 10;
    expect(stageSpeed(scan, {}, now)).toBe('2.5%/s');
    expect(stageEta(scan, {}, now)).toBe(30);
  });

  it('shows a cold-start throughput estimate before the first progress event', () => {
    seq = 0;
    const s = reduceAll([start(['render']), st('render', 0, 1)]);
    const render = s.stages.render;
    expect(stageSpeed(render, {}, render.started!)).toBe('~3.3%/s');
    expect(stageEta(render, {}, render.started!)).toBe(30);
    expect(runEta(s, {})).toBe(30);
  });

  it('ETA does not increase only because time passes during a known stage', () => {
    seq = 0;
    const first = reduceAll([start(['root']), st('root', 0, 1), { ...base(), type: 'progress', stage: 'root', eta_s: 12 }]);
    const initial = runEta(first, {});
    const later = reduce(first, { ...base(), t: (first.lastT ?? 0) + 4, type: 'device', stage: 'root', backend: 'cpu' });
    expect(initial).toBe(12);
    expect(runEta(later, {})).toBe(8);
    expect(runEta(later, {})).toBeLessThanOrEqual(initial!);
  });

  it('keeps the longest parallel stage in front and weights progress by expected time', () => {
    seq = 0;
    const s = reduceAll([
      start(['matte', 'thumbnails', 'qa'], 'r1', { matte: [], thumbnails: [], qa: ['matte', 'thumbnails'] }, 'dag'),
      st('matte', 0, 3),
      { ...base(), type: 'progress', stage: 'matte', fraction: 0.25, fps: 2.4, eta_s: 300 },
      st('thumbnails', 1, 3),
      { ...base(), type: 'progress', stage: 'thumbnails', fraction: 0.8, eta_s: 5 },
    ]);
    expect(s.current).toBe('matte');
    expect(leadStage(s, { matte: 400, thumbnails: 10 })?.name).toBe('matte');
    expect(runEta(s, { matte: 400, thumbnails: 10, qa: 20 })).toBe(318);
    expect(overallProgress(s, { matte: 400, thumbnails: 10, qa: 20 })).toBeCloseTo((100 + 8) / 430);
    const after = reduce(s, done('thumbnails', 4));
    expect(after.current).toBe('matte');
  });

  it('plain headlines and device labels', () => {
    expect(headline('matte')).toBe('Matting the speaker');
    expect(headline('unknown-stage')).toBe('Running unknown-stage');
    expect(deviceLabel('remote:pc-5080')).toEqual({ kind: 'remote', name: 'pc-5080' });
    expect(deviceLabel('gpu:Radeon 890M')).toEqual({ kind: 'gpu', name: 'Radeon 890M' });
    expect(deviceLabel('cpu')).toEqual({ kind: 'cpu', name: 'CPU' });
    expect(deviceLabel(undefined)).toEqual({ kind: 'cpu', name: 'CPU' });
    expect(deviceLabel('worker-5080')).toEqual({ kind: 'remote', name: '5080 worker' });
  });
});

describe('run model and other event types', () => {
  it('agent events do not create stages', () => {
    seq = 0;
    const s = reduceAll([start(['a']), { ...base(), type: 'now', stage: 'zzz', text: 'x' } as unknown as RushesEvent]);
    expect(s.order).toEqual(['a']);
  });
});

describe('withStatus', () => {
  it('fills the stepper with the stages a partial run left out, from rushes status', async () => {
    const { reduceAll, withStatus } = await import('../../src/lib/runModel');
    const r = reduceAll([
      { schema: 'rushes.event/1', type: 'run_start', seq: 0, t: 1, run: 'x', take: 't', profile: 'p', stages: ['render'] },
      { schema: 'rushes.event/1', type: 'start', seq: 1, t: 2, run: 'x', stage: 'render', layer: 'picture', index: 0, of: 1 },
    ] as never);
    const v = withStatus(r, { ingest: { status: 'done', secs: 1 }, render: { status: 'failed' }, qa: { status: 'failed' } });
    expect(v.order).toEqual(['ingest', 'render', 'qa']);
    expect(v.stages.ingest.status).toBe('done');
    expect(v.stages.ingest.cache).toBe('hit');
    expect(v.stages.render.status).toBe('running');
    expect(v.stages.qa.status).toBe('failed');
    expect(v.doneCount).toBe(1);
    expect(withStatus(r, null)).toBe(r);
  });

  it('merges the full status DAG into a one-stage re-run graph', async () => {
    const { reduceAll, withStatus, withSchedStatus } = await import('../../src/lib/runModel');
    const rerun = reduceAll([
      { schema: 'rushes.event/1', type: 'run_start', seq: 0, t: 1, run: 'x', take: 't', profile: 'p', stages: ['render'], mode: 'dag', deps: { render: [] } },
    ] as never);
    const full = withStatus(rerun, { ingest: { status: 'done' }, cut: { status: 'done' }, render: { status: 'done' } });
    const view = withSchedStatus(full, null, { ingest: [], cut: ['ingest'], render: ['cut'] }, 'dag');
    expect(view.order).toEqual(['ingest', 'cut', 'render']);
    expect(view.deps).toEqual({ ingest: [], cut: ['ingest'], render: ['cut'] });
    expect(view.doneCount).toBe(2);
  });
});

describe('in-piece progress (D2-progress)', () => {
  it('keeps the piece count and message through piece-null events and never runs backwards', async () => {
    const { reduceAll } = await import('../../src/lib/runModel');
    const base = { schema: 'rushes.event/1', run: 'x', stage: 'matte' };
    const r = reduceAll([
      { ...base, type: 'run_start', seq: 0, t: 1, take: 't', profile: 'p', stages: ['matte'], stage: undefined },
      { ...base, type: 'start', seq: 1, t: 1, layer: 'picture', index: 0, of: 1 },
      { ...base, type: 'progress', seq: 2, t: 2, fraction: 0.25, piece: 0, pieces: 4, frames: 200, message: 'piece 1' },
      { ...base, type: 'progress', seq: 3, t: 3, fraction: 0.3, piece: null, pieces: null, frames: 240, fps: 30, eta_s: 9, message: null },
      { ...base, type: 'progress', seq: 4, t: 4, fraction: 0.28, piece: null, pieces: null, frames: 230, fps: 29, eta_s: 9, message: null },
    ] as never);
    const st = r.stages.matte;
    expect(st.pieces).toBe(4);
    expect(st.piece).toBe(0);
    expect(st.message).toBe('piece 1');
    expect(st.fraction).toBe(0.3);
    expect(st.frames).toBe(240);
    expect(st.fps).toBe(29);
  });
});

describe('events the model does not know', () => {
  it('ignores unknown types, keeps extra fields harmless (lane, waits_on) and never takes an unknown layer', () => {
    seq = 0;
    const evs = [
      start(['matte', 'render']),
      { ...base(), type: 'mystery', stage: 'matte', payload: { a: 1 } } as unknown as RushesEvent,
      { ...st('matte', 0, 2), layer: 'x);background:url(//evil)' } as unknown as RushesEvent,
      { ...base(), type: 'progress', stage: 'matte', fraction: 0.5, lane: 'local-cpu', waits_on: ['transcribe'] } as unknown as RushesEvent,
      { ...base(), type: 'considering', stage: 'render', lane: '5080', waits_on: 'matte', question: 'q', candidates: 'nope' } as unknown as RushesEvent,
    ];
    const s = reduceAll(evs);
    expect(s.order).toEqual(['matte', 'render']);
    expect(s.stages.matte.status).toBe('running');
    expect(s.stages.matte.layer).toBe('picture');
    expect(s.stages.matte.fraction).toBe(0.5);
    expect(s.stages.render.status).toBe('waiting');
  });
});

describe('notice events', () => {
  it('lists each degraded stage once with its fix, and logs it', () => {
    seq = 0;
    const n = (message: string, kind = 'warning'): RushesEvent =>
      ({ ...base(), type: 'notice', stage: 'moves', kind, message, fix: 'rushes run t --only analyze' }) as RushesEvent;
    const s = reduceAll([start(['moves']), st('moves', 0, 1), n('no face track'), n('no face track'), n('slow path', 'other'), { ...base(), type: 'notice', stage: 'moves', message: 7 } as unknown as RushesEvent]);
    expect(s.notices.map((x) => [x.kind, x.message, x.fix])).toEqual([
      ['warning', 'no face track', 'rushes run t --only analyze'],
      ['notice', 'slow path', 'rushes run t --only analyze'],
    ]);
    expect(s.log[0].text).toBe('notice: slow path');
    expect(s.stages.moves.status).toBe('running');
  });
});
