import { describe, expect, it } from 'vitest';
import { changesFrom, isDecisionChange, plainText, PROPOSED, withChanges, type Change } from '../../src/lib/changes';

const base = { schema: 'rushes.feedback/1' as const, decisions: [{ id: 'caption:aaaaaaa', action: 'approve' as const }], notes: [{ t: 1, text: 'hi' }] };

describe('changes to rushes.feedback/1', () => {
  const changes: Change[] = [
    { id: 'graphic:link-card:abcdef12', rev: '0011aabb', label: 'link card to top-left', fb: { place: 'top-left' } },
    { id: 'overlay:camera:abcdef12', label: 'camera smaller', fb: { params: { size: 0.18 } } },
    { id: 'caption:aaaaaaa', label: 'caption text', fb: { text: 'Hello' } },
    { id: 'cut:1234567', label: 'piece 2 start +0.20 s', t: 3.21049, stage: 'cut' },
    { id: 'captions-band', label: 'captions band to 80% height', t: 4, set: ['captions.position=0.8', 'captions.place=off'] },
    { id: 'direction:x', label: 'direction: tighter intro' },
    { id: 'caption:bbbbbbb', label: 'caption timing', fb: { place: 'center' } },
  ];
  const f = withChanges(base, changes);

  it('writes decision changes only where apply takes them, the rest as notes or text for the agent', () => {
    expect(f.decisions).toEqual([
      { id: 'caption:aaaaaaa', action: 'change', text: 'Hello', note: 'caption text' },
      { id: 'graphic:link-card:abcdef12', rev: '0011aabb', action: 'change', place: 'top-left', note: 'link card to top-left' },
      { id: 'overlay:camera:abcdef12', action: 'change', params: { size: 0.18 }, note: 'camera smaller' },
    ]);
    expect(f.notes).toEqual([
      { t: 1, text: 'hi' },
      { t: 3.21, text: `${PROPOSED}piece 2 start +0.20 s` },
      { t: 4, text: `${PROPOSED}captions band to 80% height [set captions.position=0.8 captions.place=off]` },
    ]);
    expect(f.text).toBe(`${PROPOSED}direction: tighter intro\n${PROPOSED}caption timing`);
    expect(isDecisionChange(changes[6])).toBe(false);
    for (const d of f.decisions ?? []) expect(Object.keys(d).every((k) => ['id', 'rev', 'action', 'text', 'title', 'params', 'hold', 'place', 'note'].includes(k))).toBe(true);
  });

  it('reads them back as changes, with the set values, and keeps plain text apart', () => {
    const back = changesFrom({ ...f, text: `my own words\n${f.text}` });
    expect(back.map((c) => c.label)).toEqual([
      'caption text',
      'link card to top-left',
      'camera smaller',
      'piece 2 start +0.20 s',
      'captions band to 80% height',
      'direction: tighter intro',
      'caption timing',
    ]);
    expect(back.find((c) => c.label.startsWith('captions band'))?.set).toEqual(['captions.position=0.8', 'captions.place=off']);
    expect(back[1].fb).toEqual({ place: 'top-left' });
    expect(plainText({ ...f, text: `my own words\n${f.text}` })).toBe('my own words');
  });
});
