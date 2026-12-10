import { describe, expect, it } from 'vitest';
import { agentReduce, emptyAgent } from '../../src/lib/agentModel';

let seq = 0;
const e = (type: string, extra: Record<string, unknown> = {}) => ({ schema: 'rushes.event/1', type, seq: seq++, t: seq, run: 'r', stage: 'cut', ...extra });
const fold = (evs: { type: string }[]) => evs.reduce(agentReduce, emptyAgent());

describe('agent model', () => {
  it('tracks now, next, preparing and waiting', () => {
    const s = fold([
      e('run_start', { stage: null }),
      e('preparing', { text: 'loading the depth model' }),
      e('next', { text: 'bokeh', reason: 'the matte is ready' }),
      e('now', { text: 'loading the depth model' }),
      e('waiting', { on: 'gpu', text: 'the remote worker is busy' }),
    ]);
    expect(s.seen).toBe(true);
    expect(s.now?.text).toBe('loading the depth model');
    expect(s.preparing).toEqual([]);
    expect(s.next).toEqual([{ text: 'bokeh', reason: 'the matte is ready' }]);
    expect(s.waiting).toEqual({ on: 'gpu', text: 'the remote worker is busy' });
  });

  it('a decision closes what it was considering and keeps the newest first', () => {
    const s = fold([
      e('run_start', { stage: null }),
      e('considering', { id: 'c1', question: 'Which thumbnail frame?', criteria: ['face', 'sharpness'], candidates: [{ id: 'a', label: 'frame 120', score: 0.8 }, { id: 'b', label: 'frame 900', score: 0.7 }] }),
      e('decided', { of: 'c1', choice: 'frame 120', why: 'eyes open, sharper', rejected: [{ label: 'frame 900', why: 'motion blur' }], confidence: 0.8, decision: 'cut:abc' }),
      e('decided', { choice: 'keep sentence 4', why: 'no retake flag' }),
    ]);
    expect(s.considering).toBeNull();
    expect(s.decisions.map((d) => d.choice)).toEqual(['keep sentence 4', 'frame 120']);
    expect(s.decisions[1].decision).toBe('cut:abc');
    expect(s.decisions[1].rejected[0].label).toBe('frame 900');
  });

  it('uncertain items become questions until resolved; a new run resets', () => {
    let s = fold([e('run_start', { stage: null }), e('uncertain', { id: 'u1', question: 'Keep the cough at 0:12?', default: 'cut it', options: ['cut it', 'keep it'] })]);
    expect(s.uncertain).toHaveLength(1);
    expect(s.uncertain[0].default).toBe('cut it');
    s = agentReduce(s, e('resolved', { id: 'u1' }));
    expect(s.uncertain).toHaveLength(0);
    s = agentReduce(s, e('now', { text: 'x' }));
    s = agentReduce(s, { ...e('run_start', { stage: null }), run: 'r2' });
    expect(s.now).toBeNull();
    expect(s.seen).toBe(false);
  });

  it('ignores ordinary pipeline events', () => {
    const s = fold([e('run_start', { stage: null }), e('start'), e('progress'), e('done')]);
    expect(s.seen).toBe(false);
  });

  it('does not turn a scheduler input wait into waiting on the user', () => {
    const s = fold([e('run_start', { stage: null }), e('now', { text: 'Matting the speaker', stage: 'matte' }), e('waiting', { stage: 'render', waits_on: ['matte'] })]);
    expect(s.waiting).toBeNull();
    expect(s.now?.stage).toBe('matte');
  });
});

describe('agent after the run', () => {
  it('run_end leaves the agent waiting for the review, unless a waiting event says otherwise', () => {
    let a = agentReduce(emptyAgent(), { type: 'run_start', run: 'r' });
    a = agentReduce(a, { type: 'now', run: 'r', text: 'Rendering the master', stage: 'render', t: 1, seq: 1 } as never);
    const ended = agentReduce(a, { type: 'run_end', run: 'r', ok: true } as never);
    expect(ended.now).toBeNull();
    expect(ended.waiting?.text).toBe('Waiting for your review');
    const told = agentReduce(agentReduce(a, { type: 'waiting', run: 'r', on: 'user', text: 'Sign off the look' } as never), { type: 'run_end', run: 'r', ok: true } as never);
    expect(told.waiting?.text).toBe('Sign off the look');
  });
});

describe("serve's own considering / decided (events.py)", () => {
  const b = { run: 'r', t: 1, stage: 'moves' };
  it('reads message, candidates with parallel scores, chosen, reason and decision_id', () => {
    let s = agentReduce(emptyAgent(), { ...b, seq: 0, type: 'run_start' } as never);
    s = agentReduce(s, { ...b, seq: 1, type: 'considering', message: 'punch-in at 12.40 s', candidates: [{ scale: 1, score: 0.27 }, { scale: 1.12, score: 0.73 }, 5, null], criteria: ['headroom', 3], scores: [0.27, 0.73, 0.1] } as never);
    expect(s.considering).toMatchObject({ question: 'punch-in at 12.40 s', criteria: ['headroom'] });
    expect(s.considering!.candidates.map((c) => [c.label, c.score])).toEqual([['scale 1', 0.27], ['scale 1.12', 0.73], ['5', 0.1]]);
    s = agentReduce(s, { ...b, seq: 2, type: 'decided', message: 'punch-in at 12.40 s', reason: 'covers the jump cut', chosen: { kind: 'punch-in', scale0: 1, scale1: 1.12 }, rejected: [{ scale: 1, score: 0.27 }], confidence: 0.865, decision_id: 'move:5c1e0a9b2d', candidates: null, scores: null } as never);
    expect(s.considering).toBeNull();
    expect(s.decisions[0]).toMatchObject({ choice: 'punch-in at 12.40 s: kind punch-in · scale0 1 · scale1 1.12', why: 'covers the jump cut', decision: 'move:5c1e0a9b2d', confidence: 0.865, rejected: [{ label: 'scale 1' }] });
  });
  it('chosen null means every option was rejected', () => {
    const s = agentReduce(emptyAgent(), { ...b, seq: 3, type: 'decided', message: 'jump cut at 4.00 s', reason: 'no face on one side', chosen: null } as never);
    expect(s.decisions[0].choice).toBe('jump cut at 4.00 s: none of them');
  });
});
