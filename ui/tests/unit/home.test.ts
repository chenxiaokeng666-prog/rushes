import { describe, expect, it } from 'vitest';
import { fmtBytes, projectState, statusProgress, takeNameProblem } from '../../src/lib/home';
import { hashFor, parseHash } from '../../src/lib/app.svelte';
import type { RunRow } from '../../src/lib/runs';

const row = (o: Partial<RunRow>): RunRow => ({ profile: 'talking-head', outdir: 'x', status: 'none', master: false, draft: false, running: null, ...o });

describe('home: project state and next action', () => {
  it('no footage, footage, running with progress, needs review, done, stopped', () => {
    expect(projectState(0, undefined)).toMatchObject({ kind: 'empty', action: { id: 'add' } });
    expect(projectState(2, undefined)).toMatchObject({ kind: 'new', label: 'Not started', action: { id: 'start' } });
    const st = { schema: 's', take: 't', profile: 'p', stages: { a: { status: 'done' }, b: { status: 'skipped' }, c: { status: 'running' }, d: { status: 'pending' } } };
    expect(projectState(1, row({ running: 'r1', status: 'partial' }), st)).toMatchObject({ kind: 'running', label: 'Running 50%', progress: 0.5, action: { id: 'watch' } });
    expect(projectState(1, row({ running: 'r1' }))).toMatchObject({ label: 'Running', progress: null });
    expect(projectState(1, row({ status: 'partial', draft: true }))).toMatchObject({ kind: 'review', label: 'Needs review', action: { id: 'review' } });
    expect(projectState(1, row({ status: 'done', master: true }))).toMatchObject({ kind: 'done', action: { id: 'open', label: 'Open video' } });
    expect(projectState(1, row({ status: 'failed', draft: true }))).toMatchObject({ kind: 'stopped', action: { id: 'resume' } });
    expect(projectState(1, row({ status: 'failed' }))).toMatchObject({ kind: 'stopped', label: 'Stopped', action: { id: 'resume' } });
    expect(projectState(1, row({ status: 'partial' }))).toMatchObject({ kind: 'stopped', label: 'Part done' });
  });
  it('progress needs stages', () => {
    expect(statusProgress(null)).toBeNull();
    expect(statusProgress({ schema: '', take: '', profile: '', stages: {} })).toBeNull();
  });
});

describe('home: take names follow the server rule', () => {
  it.each([
    ['my video', ''],
    ['take_01.v2', ''],
    ['', 'Give the project a name.'],
    ['../x', 'Start with a letter or a digit.'],
    ['.hidden', 'Start with a letter or a digit.'],
    ['_rushes', 'Start with a letter or a digit.'],
    ['a/b', 'Use letters, digits, spaces, dots, dashes and underscores only.'],
    ['a\\b', 'Use letters, digits, spaces, dots, dashes and underscores only.'],
    ['x.', 'Do not end with a dot or a space.'],
    ['x ', 'Do not end with a dot or a space.'],
    ['Profiles', '"Profiles" is reserved; pick another name.'],
    ['CON', 'That name is reserved on Windows; pick another.'],
    ['com1.take', 'That name is reserved on Windows; pick another.'],
    ['console', ''],
    ['a'.repeat(129), 'Use at most 128 characters.'],
  ])('%j', (name, problem) => expect(takeNameProblem(name)).toBe(problem));
  it('sizes read plainly', () => {
    expect(fmtBytes(512)).toBe('512 B');
    expect(fmtBytes(1536)).toBe('1.5 KB');
    expect(fmtBytes(5 * 1024 ** 3)).toBe('5.0 GB');
  });
});

describe('routes: the new project flow', () => {
  it('round-trips #/new and #/new/<take>', () => {
    expect(parseHash('#/new')).toMatchObject({ view: 'new', take: null });
    expect(parseHash('#/new/my%20video')).toMatchObject({ view: 'new', take: 'my video' });
    expect(hashFor({ view: 'new', take: 'my video' })).toBe('#/new/my%20video');
    expect(hashFor({ view: 'new', take: null })).toBe('#/new');
  });
});
