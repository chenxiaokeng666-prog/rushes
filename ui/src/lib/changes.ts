// Proposed changes and how they reach the feedback file (rushes.feedback/1).
//
// The feedback file takes `change` only where `rushes feedback apply` can apply it: a caption's text, a chapter's
// title, a graphic's params / hold / place, an overlay owner's params (safe profile keys), a camera move's framing
// (params centre / scale). Per-take profile values (the captions band's `captions.position`) go in the file's own
// `profile` (reviewed keys only), which apply writes to edits.json. Every other edit the reviewer makes by hand (a cut
// point dragged, a caption shifted, a pick in the agent panel, a direction) is still written down, so the agent
// driving Rushes sees it and can act on it or talk about it: as a note at its output time, or as a line of the free
// text when it has no time. Those lines start with PROPOSED, so a reload turns them back into changes instead of
// plain notes; `[set k=v ...]` on such a line names profile values a run would pass.
import type { ChangeFields, Feedback, FeedbackDecision, FeedbackNote } from './types';

export const PROPOSED = '[proposed] ';
export const DECISION_ID = /^(cut|removed|chapter|caption|move|graphic:[a-z0-9-]+|overlay:[a-z0-9-]+):[0-9a-f]{7,}(-[0-9]+)?$/;

export interface Change {
  id: string;
  rev?: string;
  /** What the reviewer did, in plain words (shown in the pending list, and the note text for the agent). */
  label: string;
  /** Output time it belongs to, when it has one: it becomes a note at that time. */
  t?: number;
  /** Fields a `change` decision carries; only for decision ids whose section takes them. */
  fb?: ChangeFields;
  /** Profile values (SAFE_SET_KEYS) the change needs on the re-run, as `key=value`. */
  set?: string[];
  /** Per-take profile values (SAFE_SET_KEYS) the change writes: the feedback file's `profile`. */
  profile?: Record<string, unknown>;
  /** The earliest stage the change affects (what a re-run starts from). */
  stage?: string;
  /** Anything else the view keeps for itself (undo labels, the dragged value). */
  value?: unknown;
}

const r3 = (v: number) => Math.round(v * 1000) / 1000;
const SECTION_FIELDS: Record<string, (keyof ChangeFields)[]> = {
  caption: ['text'],
  chapter: ['title'],
  graphic: ['params', 'hold', 'place'],
  overlay: ['params'],
  move: ['params'],
};
/** The stage a profile key belongs to (what re-runs when it changes). */
export const stageOfKey = (k: string) => k.split('.', 1)[0];

/** True when the change can be a `change` decision the apply step understands. */
export function isDecisionChange(c: Change): boolean {
  if (!c.fb || !DECISION_ID.test(c.id)) return false;
  const allowed = SECTION_FIELDS[c.id.split(':', 1)[0]] ?? [];
  const given = Object.keys(c.fb) as (keyof ChangeFields)[];
  return given.length > 0 && given.every((f) => allowed.includes(f));
}

function line(c: Change): string {
  return PROPOSED + c.label + (c.set?.length ? ` [set ${c.set.join(' ')}]` : '');
}

/** The feedback file with the changes folded in: decision changes replace a vote on the same id. */
export function withChanges(f: Feedback, changes: Change[]): Feedback {
  const decisions: FeedbackDecision[] = [...(f.decisions ?? [])];
  const notes: FeedbackNote[] = [...(f.notes ?? [])];
  const text: string[] = f.text ? [f.text] : [];
  const profile: Record<string, unknown> = { ...(f.profile ?? {}) };
  for (const c of changes) {
    if (c.profile && Object.keys(c.profile).length) Object.assign(profile, c.profile);
    else if (isDecisionChange(c)) {
      const i = decisions.findIndex((d) => d.id === c.id);
      const d: FeedbackDecision = { id: c.id, ...(c.rev ? { rev: c.rev } : {}), action: 'change', ...c.fb, note: c.label };
      if (i >= 0) decisions[i] = d;
      else decisions.push(d);
    } else if (typeof c.t === 'number') notes.push({ t: r3(Math.max(0, c.t)), text: line(c) });
    else text.push(line(c));
  }
  notes.sort((a, b) => a.t - b.t);
  return { schema: 'rushes.feedback/1', decisions, notes, ...(text.length ? { text: text.join('\n') } : {}), ...(Object.keys(profile).length ? { profile } : {}) };
}

function parse(raw: string): { label: string; set?: string[] } {
  const body = raw.slice(PROPOSED.length);
  const m = body.match(/^(.*) \[set ([^\]]+)\]$/);
  return m ? { label: m[1], set: m[2].split(' ') } : { label: body };
}

/** The changes a saved feedback file holds (the inverse of withChanges for what it wrote). */
export function changesFrom(f: Feedback | null | undefined): Change[] {
  if (!f) return [];
  const out: Change[] = [];
  for (const d of f.decisions ?? []) {
    if (d.action !== 'change') continue;
    const fb: ChangeFields = {};
    for (const k of ['text', 'title', 'params', 'hold', 'place'] as const) if (d[k] !== undefined) (fb as Record<string, unknown>)[k] = d[k];
    out.push({ id: d.id, ...(d.rev ? { rev: d.rev } : {}), label: d.note ?? 'change', fb });
  }
  for (const [k, v] of Object.entries(f.profile ?? {})) out.push({ id: `profile:${k}`, label: `${k} ${String(v)}`, profile: { [k]: v }, stage: stageOfKey(k) });
  (f.notes ?? []).forEach((n, i) => {
    if (n.text.startsWith(PROPOSED)) out.push({ id: `note:${n.t}:${i}`, t: n.t, ...parse(n.text) });
  });
  (f.text ?? '').split('\n').forEach((l, i) => {
    if (l.startsWith(PROPOSED)) out.push({ id: `text:${i}`, ...parse(l) });
  });
  return out;
}

/** Free text the reviewer wrote that is not a proposed change (kept as it was). */
export function plainText(f: Feedback | null | undefined): string {
  return (f?.text ?? '')
    .split('\n')
    .filter((l) => l && !l.startsWith(PROPOSED))
    .join('\n');
}
