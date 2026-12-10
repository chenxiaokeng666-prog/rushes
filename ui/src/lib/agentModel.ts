// The agent's mind, from structured events only (never logs): what it is doing now, what is next, what it prepares,
// what it is deciding between, what it decided and why, what it waits on, and what it is unsure about.
// Event types (planned D1 additions, DESIGN.md "North Star / Agent mind"): now, next, preparing, considering,
// decided, waiting, uncertain. The same fold renders a live run and a finished run's recorded events (the audit view).

export interface Candidate {
  id: string;
  label: string;
  score?: number;
  evidence?: string;
  preview?: string; // run-relative image or audio path
}
export interface Considering {
  id: string;
  question: string;
  criteria: string[];
  candidates: Candidate[];
  stage: string | null;
  t: number;
}
export interface Decided {
  id: string;
  choice: string;
  why: string;
  rejected: { label: string; why?: string }[];
  confidence: number | null;
  decision: string | null; // the R2 decision id it wrote, when it maps to one
  stage: string | null;
  t: number;
}
export interface Uncertain {
  id: string;
  question: string;
  default: string | null;
  options: string[];
  assumption: boolean;
  stage: string | null;
  t: number;
}
export interface AgentView {
  now: { text: string; stage: string | null; t: number } | null;
  next: { text: string; reason: string | null }[];
  preparing: string[];
  considering: Considering | null;
  decisions: Decided[];
  waiting: { on: string; text: string } | null;
  uncertain: Uncertain[];
  seen: boolean; // any agent event at all (else the panel explains it is quiet)
  run: string | null;
}

export function emptyAgent(): AgentView {
  return { now: null, next: [], preparing: [], considering: null, decisions: [], waiting: null, uncertain: [], seen: false, run: null };
}

type Loose = { type: string; run: string; stage: string | null; t: number; seq: number; [k: string]: unknown };
const str = (v: unknown, d = ''): string => (typeof v === 'string' ? v : d);
const obj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);
const num = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined);
// Event payloads come from a file a plugin or another tool may have written: every list is checked item by item.
const strings = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : []);
const items = (v: unknown): { text: string; reason: string | null }[] =>
  Array.isArray(v) ? v.filter(obj).filter((x) => typeof x.text === 'string').map((x) => ({ text: x.text as string, reason: str(x.reason) || null })) : [];
const candidates = (v: unknown): Candidate[] =>
  Array.isArray(v)
    ? v.filter(obj).filter((x) => typeof x.label === 'string').map((x, i) => ({
        id: str(x.id, `o${i}`), label: x.label as string, score: num(x.score), evidence: str(x.evidence) || undefined, preview: str(x.preview) || undefined,
      }))
    : [];
const rejected = (v: unknown): { label: string; why?: string }[] =>
  Array.isArray(v) ? v.filter(obj).filter((x) => typeof x.label === 'string').map((x) => ({ label: x.label as string, ...(typeof x.why === 'string' ? { why: x.why } : {}) })) : [];

/** A stage-defined option (a string, a number or an object such as {scale: 1.08, score: 0.7}) as a short label. */
export function describe(v: unknown): string {
  if (typeof v === 'string') return v;
  if (typeof v === 'number' || typeof v === 'boolean') return String(v);
  if (obj(v)) {
    for (const k of ['label', 'name', 'title', 'text']) if (typeof v[k] === 'string') return v[k] as string;
    const parts = Object.entries(v)
      .filter(([k, x]) => k !== 'score' && (typeof x === 'string' || typeof x === 'number' || typeof x === 'boolean'))
      .map(([k, x]) => `${k.replace(/_/g, ' ')} ${typeof x === 'number' && !Number.isInteger(x) ? x.toFixed(2) : x}`);
    const s = parts.join(' · ');
    return s.length > 80 ? `${s.slice(0, 79)}…` : s;
  }
  return '';
}
// The serve stream (events.py) sends stage-defined options with a parallel `scores` list; plugins may send labelled
// objects ({label, score, evidence, preview}). Both read as candidates.
const options = (v: unknown, scores: unknown): Candidate[] => {
  if (!Array.isArray(v)) return [];
  const sc = Array.isArray(scores) ? scores : [];
  return v.flatMap((x, i) => {
    if (obj(x) && typeof x.label === 'string') return candidates([x]).map((c) => ({ ...c, id: str(x.id, `o${i}`), score: c.score ?? num(sc[i]) }));
    const label = describe(x);
    if (!label) return [];
    return [{ id: `o${i}`, label, score: num(sc[i]) ?? (obj(x) ? num(x.score) : undefined) }];
  });
};
const rejectedAny = (v: unknown): { label: string; why?: string }[] =>
  Array.isArray(v)
    ? v.flatMap((x) => (obj(x) && typeof x.label === 'string' ? rejected([x]) : describe(x) ? [{ label: describe(x), ...(obj(x) && typeof x.why === 'string' ? { why: x.why } : {}) }] : []))
    : [];

export function agentReduce(s: AgentView, ev: { type: string; run?: string }): AgentView {
  const e = ev as Loose;
  if (e.type === 'run_start') return { ...emptyAgent(), run: e.run };
  if (s.run && e.run && e.run !== s.run) return s;
  switch (e.type) {
    case 'now':
      return { ...s, seen: true, now: { text: str(e.text), stage: e.stage, t: e.t }, waiting: null, preparing: s.preparing.filter((p) => p !== str(e.text)) };
    case 'next':
      return { ...s, seen: true, next: Array.isArray(e.items) ? items(e.items) : str(e.text) ? [{ text: str(e.text), reason: str(e.reason) || null }] : s.next };
    case 'preparing':
      return { ...s, seen: true, preparing: [...s.preparing.filter((p) => p !== str(e.text)), str(e.text)].slice(-5) };
    case 'considering':
      return {
        ...s,
        seen: true,
        considering: {
          id: str(e.id, `c${e.seq}`), question: str(e.question) || str(e.message), criteria: strings(e.criteria),
          candidates: options(e.candidates, e.scores), stage: e.stage, t: e.t,
        },
      };
    case 'decided': {
      const d: Decided = {
        id: str(e.id, `d${e.seq}`),
        // serve: message (the subject), chosen (null: every option was rejected), reason, decision_id (e.g. move:…)
        choice: str(e.choice) || (e.chosen == null ? (e.type === 'decided' && 'chosen' in e ? 'none of them' : '') : describe(e.chosen)),
        why: str(e.why) || str(e.reason), rejected: rejectedAny(e.rejected),
        confidence: num(e.confidence) ?? null, decision: str(e.decision) || str(e.decision_id) || null, stage: e.stage, t: e.t,
      };
      if (str(e.message) && !str(e.choice)) d.choice = d.choice ? `${str(e.message)}: ${d.choice}` : str(e.message);
      // A decided closes the open considering (the one it names with `of`, when it names one).
      const closes = s.considering && (!str(e.of) || s.considering.id === str(e.of));
      const considering = closes ? null : s.considering;
      return { ...s, seen: true, considering, decisions: [d, ...s.decisions] };
    }
    case 'waiting': {
      // Scheduler waits carry `waits_on` and mean that a stage is waiting for input files. They are not requests for
      // a person; only an event that explicitly names what the agent is waiting on belongs in this panel.
      const on = str(e.on);
      return on ? { ...s, seen: true, waiting: { on, text: str(e.text) } } : s;
    }
    case 'uncertain':
    case 'assumption':
      return {
        ...s,
        seen: true,
        uncertain: [
          ...s.uncertain.filter((u) => u.id !== str(e.id)),
          {
            id: str(e.id, `u${e.seq}`), question: str(e.question ?? e.text), default: str(e.default) || null,
            options: (e.options as string[]) ?? [], assumption: e.type === 'assumption' || e.assumption === true, stage: e.stage, t: e.t,
          },
        ],
      };
    case 'resolved':
      return { ...s, uncertain: s.uncertain.filter((u) => u.id !== str(e.id)) };
    case 'run_end':
      // The run is over: the agent waits on the user. A `waiting` event after run_end (or one already set by the
      // agent for the review) wins; this is the fallback when none comes.
      return {
        ...s, now: null, next: [], preparing: [], considering: null,
        waiting: s.waiting && s.waiting.on === 'user' ? s.waiting : { on: 'user', text: e.ok === false ? 'Waiting for you: the run stopped' : 'Waiting for your review' },
      };
    default:
      return s;
  }
}
