import { describe, expect, it } from 'vitest';
import fc from 'fast-check';
import pack from '../../mock/fixtures/root/sample-take/_rushes/talking-head/work/draft/review.json';
import {
  addNote, currentIndex, decisions, emptyFeedback, fromFeedback, nextToSign, outdated, removeNote, signoffView,
  tally, toFeedback, vote,
} from '../../src/lib/reviewModel';
import type { ReviewPack, SignoffGroup } from '../../src/lib/types';

const P = pack as unknown as ReviewPack;

describe('decision list', () => {
  const list = decisions(P);

  it('holds every entry of the pack once, sorted by output time', () => {
    const n = P.cuts.length + P.removed.length + P.chapters.length + P.captions.length + P.graphics.length + P.overlays.length;
    expect(list).toHaveLength(n);
    expect(new Set(list.map((d) => d.id)).size).toBe(n);
    for (let i = 1; i < list.length; i++) expect(list[i].t0).toBeGreaterThanOrEqual(list[i - 1].t0);
  });

  it('places a removed sentence where it was cut out', () => {
    const r = P.removed[0];
    const d = list.find((x) => x.id === r.id)!;
    const after = [...P.cuts].sort((a, b) => a.out0 - b.out0).find((c) => c.src0 >= r.src1 - 1e-6);
    expect(d.t0).toBe(after ? after.out0 : P.runtime);
    expect(d.t1).toBe(d.t0);
  });

  it('the playhead picks the innermost decision that contains it', () => {
    const cap = list.find((d) => d.kind === 'caption')!;
    const mid = (cap.t0 + cap.t1) / 2;
    expect(list[currentIndex(list, mid)].kind).toBe('caption');
    expect(list[currentIndex(list, mid, new Set(['cut']))].kind).toBe('cut');
    expect(currentIndex(list, P.runtime + 10)).toBe(-1);
  });

  it('property: for any time inside the runtime, the current decision contains it', () => {
    fc.assert(
      fc.property(fc.double({ min: 0, max: P.runtime - 0.001, noNaN: true }), (t) => {
        const i = currentIndex(list, t);
        if (i < 0) return true;
        const d = list[i];
        return d.t0 <= t + 1e-6 && t < Math.max(d.t1, d.t0 + 0.25);
      }),
    );
  });
});

describe('feedback', () => {
  const list = decisions(P);
  const [a, b] = list;

  it('votes toggle, notes sort, and the file shape is rushes.feedback/1', () => {
    let s = emptyFeedback();
    s = vote(s, a, 'approve');
    s = vote(s, b, 'reject');
    s = vote(s, b, 'reject'); // toggled off
    s = addNote(s, 12.3456, '  tighten this  ');
    s = addNote(s, 2, 'lower third too long');
    s = addNote(s, 5, '   ');
    expect(s.dirty).toBe(true);
    const fb = toFeedback(s);
    expect(fb.schema).toBe('rushes.feedback/1');
    expect(fb.decisions).toEqual([{ id: a.id, rev: a.rev, action: 'approve' }]);
    expect(fb.notes).toEqual([
      { t: 2, text: 'lower third too long' },
      { t: 12.346, text: 'tighten this' },
    ]);
    expect(toFeedback(removeNote(s, 0)).notes).toHaveLength(1);
    expect(tally(s, list)).toEqual({ approved: 1, rejected: 0, open: list.length - 1 });
  });

  it('round-trips and flags a vote on an older rev', () => {
    const s = fromFeedback({ decisions: [{ id: a.id, rev: 'deadbeef', action: 'reject' }], notes: [] });
    expect(s.votes[a.id].action).toBe('reject');
    expect(outdated(s, a)).toBe(true);
    expect(outdated(vote(emptyFeedback(), a, 'approve'), a)).toBe(false);
  });
});

describe('sign-off', () => {
  const g = (group: 'cut' | 'look' | 'package', state: SignoffGroup['state'], can_sign: boolean): SignoffGroup => ({
    group, state, can_sign, stages: [], missing: [], changed: [], drafts_changed: [], at: null, note: '', sample: '',
  });
  it('maps R5 states and finds the next group', () => {
    expect(signoffView(g('cut', 'unsigned', true))).toBe('missing');
    expect(signoffView(g('cut', 'stale', true))).toBe('stale');
    expect(nextToSign([g('cut', 'signed', true), g('look', 'stale', true), g('package', 'unsigned', false)])?.group).toBe('look');
    expect(nextToSign([g('cut', 'signed', true), g('look', 'unsigned', false)])).toBeNull();
  });
});

describe('trims and camera moves (W1, MV1)', () => {
  const p = {
    ...(pack as unknown as ReviewPack),
    trims: [
      { id: 'trim:0123456789', rev: 'aaaaaaaa', n: 1, stale: false, reason: 'filler', text: 'um', action: 'cut', why: null, src0: 1.0, src1: 1.3 },
      { id: 'trim:9876543210', rev: 'bbbbbbbb', n: 2, stale: false, reason: 'repeat', text: 'the the', action: 'kept', why: 'emphasis', src0: 99, src1: 99.4 },
      { id: 'trim:bad', rev: 'cccccccc', n: 3, stale: false, src0: 'x' },
    ],
    moves: [{ id: 'move:5c1e0a9b2d', rev: 'dddddddd', n: 1, stale: false, kind: 'punch-in', out0: 12.4, out1: 13.4, scale0: 1, scale1: 1.12, reason: 'covers the jump cut' }],
  } as unknown as ReviewPack;
  const list = decisions(p);
  it('places a trim at its output time, read-only, and a move as a votable decision', () => {
    const tr = list.filter((d) => d.kind === 'trim');
    expect(tr.map((d) => d.id)).toEqual(['trim:0123456789', 'trim:9876543210']);
    expect(tr[0].t0).toBeCloseTo(0.7, 5); // the first piece starts at src 0.3, out 0
    expect(tr[0].text).toBe('Cut filler: “um”');
    expect(tr[1].text).toBe('Kept repeat: “the the” (emphasis)');
    expect(tr.every((d) => !d.votable)).toBe(true);
    const mv = list.find((d) => d.kind === 'move')!;
    expect(mv).toMatchObject({ t0: 12.4, t1: 13.4, label: 'Camera punch in', votable: true });
    expect(mv.text).toBe('1.00→1.12x · covers the jump cut');
  });
  it('a move vote is valid feedback; trims never count as open', () => {
    const fb = vote(emptyFeedback(), list.find((d) => d.kind === 'move')!, 'reject');
    expect(toFeedback(fb).decisions).toEqual([{ id: 'move:5c1e0a9b2d', rev: 'dddddddd', action: 'reject' }]);
    expect(tally(emptyFeedback(), list).open).toBe(list.filter((d) => d.kind !== 'trim').length);
  });
});
