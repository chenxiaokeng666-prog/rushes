// The review pack (R2) as one decision list in output time, plus the feedback a person gives on it. Pure.
import type { Feedback, FeedbackDecision, FeedbackNote, ReviewPack, SignoffGroup } from './types';
import { DECISION_ID, PROPOSED } from './changes';

export type DecisionKind = 'chapter' | 'cut' | 'removed' | 'trim' | 'graphic' | 'overlay' | 'move' | 'caption';

export interface Decision {
  id: string;
  rev: string;
  kind: DecisionKind;
  /** Output time span; a removed sentence is a point (t0 == t1) where it was cut out. */
  t0: number;
  t1: number;
  label: string;
  text: string;
  stale: boolean;
  /** Whether feedback can approve / reject it (rushes.feedback/1 ids; a word trim is shown, not voted on). */
  votable: boolean;
}

export const KIND_COLOR: Record<DecisionKind, string> = {
  cut: 'var(--c-source)', removed: 'var(--c-safety)', chapter: 'var(--c-derived)', graphic: 'var(--c-derived)',
  overlay: 'var(--c-picture)', caption: 'var(--c-words)', trim: 'var(--c-safety)', move: 'var(--c-picture)',
};

const ORDER: Record<DecisionKind, number> = { chapter: 0, cut: 1, removed: 2, trim: 3, graphic: 4, overlay: 5, move: 6, caption: 7 };

function trim(s: string, n = 140): string {
  const t = s.replace(/\s+/g, ' ').trim();
  return t.length > n ? `${t.slice(0, n - 1)}…` : t;
}

export function decisions(pack: ReviewPack): Decision[] {
  const out: Decision[] = [];
  const cuts = [...pack.cuts].sort((a, b) => a.out0 - b.out0);
  for (const c of cuts)
    out.push({ id: c.id, rev: c.rev, kind: 'cut', t0: c.out0, t1: c.out1, label: `Piece ${c.n}`, text: trim(c.text), stale: c.stale, votable: true });
  for (const r of pack.removed) {
    // Where it was cut out: the output start of the first kept piece after it (the end of the video otherwise).
    const after = cuts.find((c) => c.src0 >= r.src1 - 1e-6);
    const t = after ? after.out0 : pack.runtime;
    out.push({ id: r.id, rev: r.rev, kind: 'removed', t0: t, t1: t, label: 'Removed', text: `${trim(r.text)}${r.reasons.length ? ` — ${r.reasons.join(', ')}` : ''}`, stale: r.stale, votable: true });
  }
  // Trims are in take time: placed where that source time plays in the output (a cut trim, at its junction).
  const outAt = (src: number): number => {
    const c = cuts.find((x) => x.src0 - 1e-6 <= src && src <= x.src1 + 1e-6) ?? cuts.find((x) => x.src0 >= src - 1e-6);
    return c ? Math.max(c.out0, Math.min(c.out1, c.out0 + (src - c.src0))) : pack.runtime;
  };
  for (const tr of Array.isArray(pack.trims) ? pack.trims : []) {
    if (typeof tr?.src0 !== 'number') continue;
    const t = outAt(tr.src0);
    const what = `${tr.action === 'cut' ? 'Cut' : 'Kept'} ${tr.reason || 'trim'}`;
    out.push({ id: tr.id, rev: tr.rev, kind: 'trim', t0: t, t1: t, label: 'Trim', text: trim(`${what}: “${tr.text}”${tr.why ? ` (${tr.why})` : ''}`), stale: !!tr.stale, votable: false });
  }
  for (const m of Array.isArray(pack.moves) ? pack.moves : []) {
    if (typeof m?.out0 !== 'number') continue;
    const zoom = typeof m.scale0 === 'number' && typeof m.scale1 === 'number' ? ` ${m.scale0.toFixed(2)}→${m.scale1.toFixed(2)}x` : '';
    out.push({ id: m.id, rev: m.rev, kind: 'move', t0: m.out0, t1: typeof m.out1 === 'number' ? m.out1 : m.out0, label: `Camera ${String(m.kind).replace(/[-_]+/g, ' ')}`, text: trim(`${zoom.trim()}${m.reason ? `${zoom ? ' · ' : ''}${m.reason}` : ''}`), stale: !!m.stale, votable: true });
  }
  for (const c of pack.chapters)
    out.push({ id: c.id, rev: c.rev, kind: 'chapter', t0: c.t, t1: c.t, label: 'Chapter', text: c.title, stale: c.stale, votable: true });
  for (const g of pack.graphics) {
    const p = Object.values(g.params ?? {}).filter((v) => typeof v === 'string').join(' · ');
    out.push({ id: g.id, rev: g.rev, kind: 'graphic', t0: g.out0, t1: g.out1, label: titleCase(g.kind), text: trim(p || g.template), stale: g.stale, votable: true });
  }
  for (const o of pack.overlays)
    out.push({ id: o.id, rev: o.rev, kind: 'overlay', t0: o.out0, t1: o.out1, label: `${titleCase(o.kind)} overlay`, text: `${o.owner}`, stale: o.stale, votable: true });
  for (const c of pack.captions)
    out.push({ id: c.id, rev: c.rev, kind: 'caption', t0: c.t0, t1: c.t1, label: 'Caption', text: trim(c.text), stale: c.stale, votable: true });
  for (const d of out) if (d.votable) d.votable = DECISION_ID.test(d.id);
  return out.sort((a, b) => a.t0 - b.t0 || ORDER[a.kind] - ORDER[b.kind] || a.id.localeCompare(b.id));
}

function titleCase(s: string): string {
  const t = s.replace(/[-_]+/g, ' ');
  return t.charAt(0).toUpperCase() + t.slice(1);
}

/**
 * The decision the playhead is in: among the spans that contain t, the one that started last (ties: the later in
 * list order, so a caption inside a piece wins over the piece). Points (removed, chapters) count for 0.25 s.
 */
export function currentIndex(list: Decision[], t: number, kinds?: Set<DecisionKind>): number {
  let best = -1;
  for (let i = 0; i < list.length; i++) {
    const d = list[i];
    if (kinds && !kinds.has(d.kind)) continue;
    const end = d.t1 > d.t0 ? d.t1 : d.t0 + 0.25;
    if (d.t0 <= t + 1e-6 && t < end) {
      if (best < 0 || d.t0 >= list[best].t0) best = i;
    }
  }
  return best;
}

// ---- feedback

export interface Vote {
  action: 'approve' | 'reject';
  rev: string;
  note?: string;
}

export interface FeedbackState {
  votes: Record<string, Vote>;
  notes: FeedbackNote[];
  dirty: boolean;
}

export function emptyFeedback(): FeedbackState {
  return { votes: {}, notes: [], dirty: false };
}

/** Toggle: the same action twice clears the vote. */
export function vote(s: FeedbackState, d: Decision, action: 'approve' | 'reject'): FeedbackState {
  const votes = { ...s.votes };
  if (votes[d.id]?.action === action) delete votes[d.id];
  else votes[d.id] = { action, rev: d.rev, note: votes[d.id]?.note };
  return { ...s, votes, dirty: true };
}

export function addNote(s: FeedbackState, t: number, text: string): FeedbackState {
  const clean = text.trim();
  if (!clean) return s;
  const notes = [...s.notes, { t: Math.round(t * 1000) / 1000, text: clean }].sort((a, b) => a.t - b.t);
  return { ...s, notes, dirty: true };
}

export function removeNote(s: FeedbackState, index: number): FeedbackState {
  return { ...s, notes: s.notes.filter((_, i) => i !== index), dirty: true };
}

export function toFeedback(s: FeedbackState): Feedback {
  const decisions: FeedbackDecision[] = Object.entries(s.votes)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([id, v]) => ({ id, ...(v.rev ? { rev: v.rev } : {}), action: v.action, ...(v.note ? { note: v.note } : {}) }));
  return { schema: 'rushes.feedback/1', decisions, notes: s.notes };
}

export function fromFeedback(fb: Feedback | null | undefined): FeedbackState {
  const s = emptyFeedback();
  if (!fb) return s;
  for (const e of fb.decisions ?? []) {
    if (e.action === 'approve' || e.action === 'reject') s.votes[e.id] = { action: e.action, rev: e.rev ?? '', note: e.note };
  }
  s.notes = (fb.notes ?? []).filter((n) => !n.text.startsWith(PROPOSED));
  return s;
}

/** A vote given on an earlier rev of the decision: the decision changed since. */
export function outdated(s: FeedbackState, d: Decision): boolean {
  const v = s.votes[d.id];
  return !!v && !!v.rev && v.rev !== d.rev;
}

export function tally(s: FeedbackState, list: Decision[]): { approved: number; rejected: number; open: number } {
  let approved = 0;
  let rejected = 0;
  list = list.filter((d) => d.votable);
  for (const d of list) {
    const v = s.votes[d.id];
    if (v?.action === 'approve') approved++;
    else if (v?.action === 'reject') rejected++;
  }
  return { approved, rejected, open: list.length - approved - rejected };
}

// ---- sign-off (R5): unsigned is shown as "missing"
export type SignoffView = 'signed' | 'stale' | 'missing';

export function signoffView(g: SignoffGroup): SignoffView {
  return g.state === 'signed' ? 'signed' : g.state === 'stale' ? 'stale' : 'missing';
}

/** The next group to sign: the first that is not signed, if it can be signed now. */
export function nextToSign(groups: SignoffGroup[]): SignoffGroup | null {
  const g = groups.find((x) => x.state !== 'signed');
  return g && g.can_sign ? g : null;
}
