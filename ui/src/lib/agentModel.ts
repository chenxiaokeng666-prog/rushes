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
          id: str(e.id, `c${e.seq}`), question: str(e.question), criteria: strings(e.criteria),
          candidates: candidates(e.candidates), stage: e.stage, t: e.t,
        },
      };
    case 'decided': {
      const d: Decided = {
        id: str(e.id, `d${e.seq}`), choice: str(e.choice), why: str(e.why), rejected: rejected(e.rejected),
        confidence: typeof e.confidence === 'number' ? e.confidence : null, decision: str(e.decision) || null, stage: e.stage, t: e.t,
      };
      const considering = s.considering && s.considering.id === str(e.of, s.considering.id) ? null : s.considering;
      return { ...s, seen: true, considering, decisions: [d, ...s.decisions] };
    }
    case 'waiting':
      return { ...s, seen: true, waiting: { on: str(e.on, 'user'), text: str(e.text) } };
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
