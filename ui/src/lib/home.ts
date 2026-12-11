// The home page's model: what state a project (a take folder) is in, and the one next action that fits it.
import type { Status } from './types';
import type { RunRow } from './runs';

export type ProjectKind = 'empty' | 'new' | 'running' | 'review' | 'done' | 'stopped';

export interface ProjectState {
  kind: ProjectKind;
  /** Short status text for the badge. */
  label: string;
  /** 0..1 while a run is going and its status is known. */
  progress: number | null;
  /** The primary next action. */
  action: { id: 'add' | 'start' | 'watch' | 'review' | 'open' | 'resume'; label: string };
}

/** Share of the run's stages that finished, from `rushes status` (null when it lists none). */
export function statusProgress(st: Status | null | undefined): number | null {
  const all = Object.values(st?.stages ?? {});
  if (!all.length) return null;
  const done = all.filter((s) => s.status === 'done' || s.status === 'skipped').length;
  return Math.min(1, done / all.length);
}

export function projectState(files: number, run: RunRow | undefined, status?: Status | null): ProjectState {
  if (run?.running) {
    const p = statusProgress(status);
    return { kind: 'running', label: p === null ? 'Running' : `Running ${Math.round(p * 100)}%`, progress: p, action: { id: 'watch', label: 'Watch progress' } };
  }
  if (!run || run.status === 'none') {
    if (!files) return { kind: 'empty', label: 'No footage', progress: null, action: { id: 'add', label: 'Add footage' } };
    return { kind: 'new', label: 'Not started', progress: null, action: { id: 'start', label: 'Start' } };
  }
  if (run.status === 'done' && run.master) return { kind: 'done', label: 'Done', progress: null, action: { id: 'open', label: 'Open video' } };
  if (run.status === 'failed') return { kind: 'stopped', label: 'Stopped', progress: null, action: { id: 'resume', label: 'Resume' } };
  if (run.draft) return { kind: 'review', label: 'Needs review', progress: null, action: { id: 'review', label: 'Review' } };
  return { kind: 'stopped', label: run.status === 'failed' ? 'Stopped' : 'Part done', progress: null, action: { id: 'resume', label: 'Resume' } };
}

/** The same rule the server applies to a new take folder's name (guard.safe_name with spaces, no trailing dot or
 * space, not a reserved name), so the form can say what is wrong before asking. Empty string when it is fine. */
export function takeNameProblem(name: string): string {
  if (!name) return 'Give the project a name.';
  if (name.length > 128) return 'Use at most 128 characters.';
  if (!/^[A-Za-z0-9]/.test(name)) return 'Start with a letter or a digit.';
  if (!/^[A-Za-z0-9][A-Za-z0-9._ -]*$/.test(name)) return 'Use letters, digits, spaces, dots, dashes and underscores only.';
  if (/[. ]$/.test(name)) return 'Do not end with a dot or a space.';
  if (/^(con|prn|aux|nul|com[1-9]|lpt[1-9]) *(\.|$)/i.test(name)) return 'That name is reserved on Windows; pick another.';
  if (['profiles', 'example'].includes(name.toLowerCase())) return `"${name}" is reserved; pick another name.`;
  return '';
}

/** "my video" from anything typed: a suggestion the user can keep. */
export function suggestTakeName(now = new Date()): string {
  return `video-${now.toISOString().slice(0, 10)}`;
}

export function fmtBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  const u = ['KB', 'MB', 'GB', 'TB'];
  let v = n / 1024;
  let i = 0;
  while (v >= 1024 && i < u.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v < 10 ? v.toFixed(1) : Math.round(v)} ${u[i]}`;
}

declare const __RUSHES_REPO_URL__: string;
const REPO_URL = typeof __RUSHES_REPO_URL__ === 'string' ? __RUSHES_REPO_URL__ : '';
const PACKAGE_URL = 'https://pypi.org/project/rushes/';
const doc = (path: string): string => (REPO_URL ? `${REPO_URL}/blob/main/docs/${path}` : PACKAGE_URL);

export const DOCS_URL = REPO_URL ? `${REPO_URL}/tree/main/docs#readme` : PACKAGE_URL;
export const SIGNOFF_DOCS_URL = doc('how-to/sign-off.md');
export const FIRST_VIDEO_URL = doc('tutorials/first-video.md');
