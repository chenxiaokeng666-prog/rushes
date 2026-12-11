// Folds the rushes.event/1 stream (docs/reference/events.md) into what the run view shows. Pure: no DOM, no I/O.
import type { RushesEvent } from './types';

export type StageStatus = 'waiting' | 'running' | 'done' | 'failed';

export interface StageView {
  name: string;
  status: StageStatus;
  layer: string;
  index: number;
  fraction: number | null;
  piece: number | null;
  pieces: number | null;
  frames: number | null;
  fps: number | null;
  eta_s: number | null;
  eta_updated: number | null;
  message: string | null;
  secs: number | null;
  cache: 'hit' | 'miss' | 'skip' | null;
  backend: string | null;
  engine: string | null;
  started: number | null;
  frame: { path: string; kind: string; t_out: number | null; seq: number } | null;
  previews: { path: string; kind: string; seq: number }[];
  error: { kind: string; message: string; fix: string } | null;
  /** SCHED: the machine lane the stage runs on (`local-cpu`, `local-vaapi`, `worker-5080`), when the API says. */
  lane: string | null;
  /** SCHED: what the stage waits on before it can start (stage names or short reasons); empty when not waiting. */
  waits_on: string[];
  /** Whether the scheduler supplied `waits_on`, including an explicit empty list for a root stage. */
  waits_known: boolean;
}

export interface Gate {
  stage: string;
  gate: string;
  ok: boolean;
  warn_only: boolean;
}

export interface RunView {
  run: string | null;
  take: string | null;
  profile: string | null;
  order: string[];
  /** The server's stage dependency graph. Null means an older server did not report one. */
  deps: Record<string, string[]> | null;
  /** Scheduler mode from run_start, or status for an older event stream. */
  mode: string | null;
  stages: Record<string, StageView>;
  current: string | null;
  doneCount: number;
  gates: Gate[];
  previews: { stage: string; path: string; kind: string; seq: number }[];
  log: { t: number; stage: string | null; text: string }[];
  started: number | null;
  lastT: number | null;
  ended: boolean;
  ok: boolean | null;
  failed: string | null;
  secs: number | null;
  endError: { kind: string; message: string; fix: string } | null;
  /** Stages that went on degraded (notice events), newest last; one per stage and message. */
  notices: { stage: string; kind: string; message: string; fix: string | null; t: number }[];
}

/** The default layer of each stage, used before its `start` event says so. */
export const LAYERS: Record<string, string> = {
  ingest: 'source', analyze: 'source', transcribe: 'words', retakes: 'words', plan: 'words', cut: 'words',
  scan: 'safety', picture: 'picture', audio: 'picture', matte: 'picture', skin: 'picture', bokeh: 'picture',
  camoverlay: 'picture', graphics: 'picture', captions: 'picture', render: 'picture', qa: 'gate', package: 'derived',
  thumbnails: 'derived', shorts: 'derived',
};

/** The layer names the theme has colours for (--c-<layer>); anything else an event says is drawn as picture, so an
 * event never picks an arbitrary CSS variable. */
export const LAYER_NAMES = new Set(['source', 'words', 'safety', 'picture', 'gate', 'derived']);
export const layerOf = (v: unknown): string => (typeof v === 'string' && LAYER_NAMES.has(v) ? v : 'picture');

const LOG_MAX = 200;
const STAGE_EVENTS = new Set(['start', 'progress', 'device', 'frame', 'preview', 'gate', 'done', 'error', 'notice']);

export function emptyRun(): RunView {
  return {
    run: null, take: null, profile: null, order: [], deps: null, mode: null, stages: {}, current: null, doneCount: 0, gates: [], previews: [],
    log: [], started: null, lastT: null, ended: false, ok: null, failed: null, secs: null, endError: null, notices: [],
  };
}

function stage(name: string, index: number): StageView {
  return {
    name, status: 'waiting', layer: layerOf(LAYERS[name]), index, fraction: null, piece: null, pieces: null,
    frames: null, fps: null, eta_s: null, eta_updated: null, message: null, secs: null, cache: null, backend: null, engine: null,
    started: null, frame: null, previews: [], error: null, lane: null, waits_on: [], waits_known: false,
  };
}

function log(s: RunView, ev: RushesEvent, text: string): RunView['log'] {
  const next = [{ t: ev.t, stage: ev.stage, text }, ...s.log];
  return next.length > LOG_MAX ? next.slice(0, LOG_MAX) : next;
}

/** One event in, the next state out (a new object; unchanged parts are shared). */
export function reduce(s: RunView, ev: RushesEvent): RunView {
  if (ev.type === 'run_start') {
    const fresh = emptyRun();
    fresh.run = ev.run;
    fresh.take = ev.take;
    fresh.profile = ev.profile;
    fresh.order = [...ev.stages];
    fresh.deps = dependencyGraph(ev.deps, ev.stages);
    fresh.mode = typeof ev.mode === 'string' ? ev.mode : null;
    fresh.started = ev.t;
    fresh.lastT = ev.t;
    ev.stages.forEach((n, i) => (fresh.stages[n] = stage(n, i)));
    fresh.log = [{ t: ev.t, stage: null, text: `run started (${ev.stages.length} stages)` }];
    return fresh;
  }
  if (s.run !== null && ev.run !== s.run) return s;
  const next: RunView = { ...s, lastT: ev.t };
  if (ev.type === 'run_end') {
    next.ended = true;
    next.ok = ev.ok;
    next.failed = ev.failed;
    next.secs = ev.secs ?? null;
    next.current = null;
    if (ev.kind) next.endError = { kind: ev.kind, message: ev.message ?? '', fix: ev.fix ?? '' };
    next.log = log(s, ev, ev.ok ? `run finished in ${fmtSecs(ev.secs ?? 0)}` : `run stopped${ev.failed ? ` at ${ev.failed}` : ''}`);
    return next;
  }
  const name = ev.stage;
  if (name && (ev as { type: string }).type === 'considering' && s.stages[name] && hasSched(ev)) {
    // A scheduling choice (SCHED): the agent event carries the lane and what the stage waits on.
    next.stages = { ...s.stages, [name]: withSched({ ...s.stages[name] }, ev) };
    return next;
  }
  if (!name || !STAGE_EVENTS.has(ev.type)) return next;
  const prev = s.stages[name] ?? stage(name, s.order.length);
  const st: StageView = { ...prev };
  if (!s.stages[name]) next.order = [...s.order, name];
  next.stages = { ...s.stages, [name]: st };
  if (hasSched(ev)) withSched(st, ev);
  switch (ev.type) {
    case 'start':
      st.status = 'running';
      st.layer = layerOf(ev.layer);
      st.index = ev.index;
      st.started = ev.t;
      st.fraction = 0;
      next.log = log(s, ev, `start (${ev.index + 1} of ${ev.of})`);
      break;
    case 'progress':
      // In-piece progress (D2-progress) has piece/pieces/message null: keep the last piece count and message;
      // a non-null piece means that piece just finished. Fraction and frames only grow within a stage.
      if (ev.piece != null) st.piece = ev.piece;
      if (ev.pieces != null) st.pieces = ev.pieces;
      if (ev.fraction != null) st.fraction = Math.max(st.fraction ?? 0, ev.fraction);
      else if (ev.piece != null && ev.pieces) st.fraction = Math.max(st.fraction ?? 0, (ev.piece + 1) / ev.pieces);
      if (ev.frames != null) st.frames = Math.max(st.frames ?? 0, ev.frames);
      if (ev.fps != null) st.fps = ev.fps;
      if (ev.eta_s != null) {
        st.eta_s = ev.eta_s;
        st.eta_updated = ev.t;
      }
      if (ev.message != null) st.message = ev.message;
      if (ev.piece != null && ev.pieces) next.log = log(s, ev, `piece ${ev.piece + 1}/${ev.pieces}`);
      break;
    case 'device':
      st.backend = ev.backend;
      if (ev.engine) st.engine = ev.engine;
      next.log = log(s, ev, `on ${ev.backend}${ev.engine ? ` (${ev.engine})` : ''}`);
      break;
    case 'frame':
      st.frame = { path: ev.path, kind: ev.kind, t_out: ev.t_out ?? null, seq: ev.seq };
      break;
    case 'preview': {
      const p = { path: ev.path, kind: ev.kind, seq: ev.seq };
      st.previews = [...st.previews, p];
      next.previews = [...s.previews, { stage: name, ...p }];
      next.log = log(s, ev, `preview ${ev.path}`);
      break;
    }
    case 'gate':
      next.gates = [...s.gates, { stage: name, gate: ev.gate, ok: ev.ok, warn_only: ev.warn_only }];
      if (!ev.ok) next.log = log(s, ev, `gate ${ev.gate} ${ev.warn_only ? 'warns' : 'failed'}`);
      break;
    case 'done':
      st.status = 'done';
      st.secs = ev.secs;
      st.cache = ev.cache;
      st.fraction = 1;
      st.eta_s = 0;
      st.eta_updated = ev.t;
      next.doneCount = s.doneCount + (prev.status === 'done' ? 0 : 1);
      next.log = log(s, ev, ev.cache === 'hit' ? 'cached' : ev.cache === 'skip' ? 'skipped' : `done in ${fmtSecs(ev.secs)}`);
      break;
    case 'notice': {
      if (typeof ev.message !== 'string') break;
      const kind = ev.kind === 'warning' ? 'warning' : 'notice';
      const fix = typeof ev.fix === 'string' && ev.fix ? ev.fix : null;
      const keep = s.notices.filter((n) => !(n.stage === name && n.message === ev.message));
      next.notices = [...keep, { stage: name, kind, message: ev.message, fix, t: ev.t }].slice(-20);
      next.log = log(s, ev, `${kind}: ${ev.message}`);
      break;
    }
    case 'error':
      st.status = 'failed';
      st.error = { kind: ev.kind, message: ev.message, fix: ev.fix };
      if (ev.secs !== undefined) st.secs = ev.secs;
      next.log = log(s, ev, `${ev.kind}: ${ev.message}`);
      break;
  }
  // Parallel stages can start and finish in any order. Keep `current` on the running stage with the most work left,
  // rather than whichever stage most recently emitted a start event.
  next.current = leadStage(next)?.name ?? null;
  return next;
}

export function reduceAll(events: RushesEvent[], s: RunView = emptyRun()): RunView {
  return events.reduce(reduce, s);
}

// Cold-start costs keep the first run useful; a stage's duration from the previous run wins as soon as one exists.
// These are deliberately coarse estimates rather than promises: elapsed progress continuously replaces them.
const EXPECTED_COST_S: Record<string, number> = {
  ingest: 3, analyze: 12, transcribe: 20, retakes: 3, plan: 3, cut: 4, scan: 10,
  picture: 3, broll: 5, layout: 4, audio: 10, matte: 24, skin: 18, bokeh: 18, moves: 3,
  camoverlay: 10, graphics: 8, chapterstrip: 3, captions: 5, sfx: 3, render: 30, qa: 10,
  package: 3, thumbnails: 10, shorts: 18,
};

function expectedSeconds(st: StageView, lastSecs: Record<string, number>): number {
  const historic = lastSecs[st.name] ?? st.secs;
  if (historic != null && Number.isFinite(historic) && historic > 0) return historic;
  if (EXPECTED_COST_S[st.name] != null) return EXPECTED_COST_S[st.name];
  const known = Object.values(lastSecs).filter((v) => Number.isFinite(v) && v > 0).sort((a, b) => a - b);
  return known.length ? known[Math.floor(known.length / 2)] : 8;
}

/** Seconds left in one stage, using server ETA, observed fraction, then run history / expected cost. */
export function stageEta(st: StageView, lastSecs: Record<string, number>, now: number): number | null {
  if (st.status === 'done') return 0;
  if (st.status === 'waiting') return expectedSeconds(st, lastSecs);
  if (st.status !== 'running') return null;
  if (st.eta_s != null && Number.isFinite(st.eta_s)) {
    return Math.max(0, st.eta_s - Math.max(0, now - (st.eta_updated ?? now)));
  }
  const elapsed = Math.max(0, now - (st.started ?? now));
  const fraction = st.fraction == null ? null : Math.max(0, Math.min(1, st.fraction));
  if (fraction != null && fraction > 0) return Math.max(0, elapsed * (1 - fraction) / fraction);
  const expected = expectedSeconds(st, lastSecs);
  return Math.max(1, expected - elapsed, elapsed * 0.5);
}

/** Live throughput label. Frames win; stages without frames report observed or estimated percent per second. */
export function stageSpeed(st: StageView, lastSecs: Record<string, number>, now: number): string | null {
  if (st.status !== 'running') return null;
  if (st.fps != null && Number.isFinite(st.fps) && st.fps > 0) return `${st.fps.toFixed(1)} fps`;
  const elapsed = Math.max(0, now - (st.started ?? now));
  if (st.frames != null && st.frames > 0 && elapsed > 0) return `${(st.frames / elapsed).toFixed(1)} fps`;
  const observed = st.fraction != null && st.fraction > 0 && elapsed > 0 ? 100 * st.fraction / elapsed : null;
  const rate = observed ?? 100 / expectedSeconds(st, lastSecs);
  const shown = rate < 0.1 ? '<0.1' : rate < 10 ? rate.toFixed(1) : Math.round(rate).toString();
  return `${observed == null ? '~' : ''}${shown}%/s`;
}

function remaining(st: StageView, now: number, lastSecs: Record<string, number>): number {
  return stageEta(st, lastSecs, now) ?? 0;
}

/** The running stage with the most work left. With no estimates yet, the one running longest leads. */
export function leadStage(s: RunView, lastSecs: Record<string, number> = {}): StageView | null {
  const running = s.order.map((n) => s.stages[n]).filter((st) => st?.status === 'running');
  if (!running.length) return null;
  const now = s.lastT ?? 0;
  return running.reduce((best, st) => (remaining(st, now, lastSecs) > remaining(best, now, lastSecs) ? st : best));
}

/**
 * Seconds left in the whole run. Explicit DAG schedules use their critical path; serial, absent and unknown modes
 * conservatively add every unfinished stage.
 * History is preferred; expected stage costs make this available on a take's first run too.
 */
export function runEta(s: RunView, lastSecs: Record<string, number>, at?: number): number | null {
  if (!s.run || s.ended) return null;
  const now = at ?? s.lastT ?? 0;
  const unfinished = s.order.filter((n) => s.stages[n].status === 'running' || s.stages[n].status === 'waiting');
  const durations = new Map<string, number>();
  for (const n of unfinished) {
    const secs = stageEta(s.stages[n], lastSecs, now);
    if (secs == null) continue;
    durations.set(n, secs);
  }

  if (s.mode !== 'dag' || s.deps === null) return unfinished.reduce((sum, n) => sum + durations.get(n)!, 0);

  const deps = s.deps;
  const finish = new Map<string, number>();
  const visiting = new Set<string>();
  const completion = (name: string): number | null => {
    if (s.stages[name]?.status === 'done') return 0;
    if (!durations.has(name)) return 0;
    const known = finish.get(name);
    if (known != null) return known;
    if (visiting.has(name)) return null;
    visiting.add(name);
    let dependency = 0;
    for (const parent of deps[name] ?? []) {
      if (!s.stages[parent]) continue;
      const parentDone = completion(parent);
      if (parentDone == null) return null;
      dependency = Math.max(dependency, parentDone);
    }
    visiting.delete(name);
    const value = dependency + durations.get(name)!;
    finish.set(name, value);
    return value;
  };
  let total = 0;
  for (const n of unfinished) {
    const value = completion(n);
    if (value == null) return null;
    total = Math.max(total, value);
  }
  return total;
}

/** Time-weighted run progress; a multi-hour stage no longer counts the same as a one-second stage. */
export function overallProgress(s: RunView, lastSecs: Record<string, number>): number | null {
  if (!s.order.length) return s.run && !s.ended ? null : 0;
  const known = Object.values(lastSecs).filter((v) => Number.isFinite(v) && v > 0);
  const fallback = known.length ? known.reduce((a, b) => a + b, 0) / known.length : 1;
  let total = 0;
  let done = 0;
  for (const n of s.order) {
    const st = s.stages[n];
    const weight = Math.max(0.001, lastSecs[n] ?? st.secs ?? fallback);
    total += weight;
    done += weight * (st.status === 'done' ? 1 : st.status === 'running' ? (st.fraction ?? 0) : 0);
  }
  return total ? Math.min(1, done / total) : 0;
}

const HEADLINES: Record<string, string> = {
  ingest: 'Reading the footage', analyze: 'Looking at the picture', transcribe: 'Transcribing the words',
  retakes: 'Finding retakes', plan: 'Planning the edit', cut: 'Cutting on the words', scan: 'Scanning the screen',
  picture: 'Planning the picture', audio: 'Mixing the sound', matte: 'Matting the speaker', skin: 'Evening the skin',
  bokeh: 'Softening the background', camoverlay: 'Placing the camera', graphics: 'Drawing the graphics',
  captions: 'Placing the captions', render: 'Rendering the video', qa: 'Checking the result',
  package: 'Writing title and description', thumbnails: 'Making thumbnails', shorts: 'Cutting the shorts',
};

export function headline(stage: string): string {
  return HEADLINES[stage] ?? `Running ${stage}`;
}

export function deviceLabel(backend: string | null | undefined): { kind: 'cpu' | 'gpu' | 'remote'; name: string } {
  if (!backend || backend === 'cpu') return { kind: 'cpu', name: 'CPU' };
  const [kind, ...rest] = backend.split(':');
  const name = rest.join(':') || kind;
  if (kind === 'remote') return { kind: 'remote', name };
  if (kind === 'gpu') return { kind: 'gpu', name };
  if (/[-_ ]/.test(backend)) return { kind: laneKind(backend), name: laneLabel(backend) };
  return { kind: 'cpu', name: backend };
}

export function fmtSecs(s: number | null | undefined): string {
  if (s == null || !isFinite(s)) return '';
  if (s < 10) return `${s.toFixed(1)}s`;
  if (s < 60) return `${Math.round(s)}s`;
  const m = Math.floor(s / 60);
  const r = Math.round(s % 60);
  return m >= 60 ? `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, '0')}m` : `${m}:${String(r).padStart(2, '0')}`;
}

/** Media time as m:ss.cc */
export function fmtTime(t: number, cs = false): string {
  if (!isFinite(t) || t < 0) t = 0;
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  return cs ? `${m}:${s.toFixed(2).padStart(5, '0')}` : `${m}:${String(Math.floor(s)).padStart(2, '0')}`;
}

/**
 * The whole pipeline for the stepper: the run's own stages, plus the stages a partial run (`--only`, a re-run)
 * left out, taken from `rushes status` (done / failed from the last time they ran). The run's state wins.
 */
export function withStatus(r: RunView, stages: Record<string, { status: string; secs?: number }> | null | undefined): RunView {
  const names = Object.keys(stages ?? {});
  if (!names.length || names.every((n) => r.stages[n])) return r;
  const order = [...new Set([...names, ...r.order])];
  const out: Record<string, StageView> = {};
  order.forEach((n, i) => {
    const mine = r.stages[n];
    if (mine) {
      out[n] = { ...mine, index: i };
      return;
    }
    const st = stages?.[n];
    const s = stage(n, i);
    if (st?.status === 'done' || st?.status === 'failed') s.status = st.status;
    else if (st?.status === 'skipped') {
      s.status = 'done';
      s.cache = 'skip';
    }
    // A stage present in full status but absent from this run_start was carried through a partial re-run.
    if (s.status === 'done' && !s.cache) s.cache = 'hit';
    if (typeof st?.secs === 'number') s.secs = st.secs;
    out[n] = s;
  });
  return { ...r, order, stages: out, doneCount: order.filter((n) => out[n].status === 'done').length };
}

// ---- SCHED lanes (GUI2). `lane` / `waits_on` arrive on progress and considering events and in run state.

function hasSched(ev: unknown): boolean {
  const e = ev as Record<string, unknown>;
  return 'lane' in e || 'waits_on' in e;
}

/** `waits_on` as a list: the API may send one string, a list, or null (nothing). */
export function waitsList(v: unknown): string[] {
  if (Array.isArray(v)) return v.filter((x): x is string => typeof x === 'string' && x.length > 0);
  return typeof v === 'string' && v ? [v] : [];
}

function withSched(st: StageView, ev: unknown): StageView {
  const e = ev as Record<string, unknown>;
  if (typeof e.lane === 'string' && e.lane) st.lane = e.lane;
  if ('waits_on' in e) {
    st.waits_on = waitsList(e.waits_on);
    st.waits_known = true;
  }
  return st;
}

/** Lane and waits from `rushes status` (run state) for stages the stream has not placed yet; the stream wins. */
export function withSchedStatus(
  r: RunView,
  stages: Record<string, Record<string, unknown>> | null | undefined,
  deps?: unknown,
  mode?: unknown,
): RunView {
  const fromStatus = dependencyGraph(deps, r.order);
  // A stage-only re-run carries a deliberately small graph in run_start. Status describes the whole pipeline;
  // merge the two so the strip still shows the untouched cached branches. Full status wins for shared nodes: a
  // one-stage run_start deliberately has no selected parents, but render still belongs after its full-pipeline needs.
  const statusDeps = fromStatus ? { ...(r.deps ?? {}), ...fromStatus } : r.deps;
  const statusMode = r.mode === null && typeof mode === 'string' ? mode : r.mode;
  if (!stages) return statusDeps === r.deps && statusMode === r.mode ? r : { ...r, deps: statusDeps, mode: statusMode };
  let out: Record<string, StageView> | null = null;
  for (const [n, v] of Object.entries(stages)) {
    const st = r.stages[n];
    if (!st || !v || (!('lane' in v) && !('waits_on' in v))) continue;
    const lane = st.lane ?? (typeof v.lane === 'string' && v.lane ? v.lane : null);
    const hasWaits = 'waits_on' in v;
    const waits = st.status === 'waiting' && hasWaits ? waitsList(v.waits_on) : st.waits_on;
    const waitsKnown = st.waits_known || hasWaits;
    if (lane === st.lane && waits.join('|') === st.waits_on.join('|') && waitsKnown === st.waits_known) continue;
    out ??= { ...r.stages };
    out[n] = { ...st, lane, waits_on: waits, waits_known: waitsKnown };
  }
  return out || statusDeps !== r.deps || statusMode !== r.mode
    ? { ...r, deps: statusDeps, mode: statusMode, stages: out ?? r.stages }
    : r;
}

/** Normalize dependency metadata while preserving null as the older-server fallback signal. */
function dependencyGraph(value: unknown, stages: string[]): Record<string, string[]> | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const raw = value as Record<string, unknown>;
  const graph: Record<string, string[]> = {};
  for (const name of stages) {
    const parents = raw[name];
    graph[name] = Array.isArray(parents) ? parents.filter((x): x is string => typeof x === 'string' && x.length > 0) : [];
  }
  return graph;
}

export interface LaneRow {
  id: string;
  label: string;
  kind: 'cpu' | 'gpu' | 'remote';
  running: StageView[];
  queued: StageView[];
  done: number;
}

const LANE_ORDER = ['cpu', 'vaapi', 'gpu', 'worker', '5080'];

/** A lane id for people: `local-cpu` -> `local CPU`, `local-vaapi` -> `local VAAPI`, `worker-5080` -> `5080 worker`. */
export function laneLabel(id: string): string {
  const parts = id.split(/[-_ ]+/).filter(Boolean);
  const up = (p: string) => (/^(cpu|gpu|vaapi|cuda|rocm|npu|qsv|nvenc)$/i.test(p) ? p.toUpperCase() : p);
  if (parts[0]?.toLowerCase() === 'worker' && parts.length > 1) return `${parts.slice(1).map(up).join(' ')} worker`;
  return parts.map(up).join(' ');
}

export function laneKind(id: string): LaneRow['kind'] {
  const s = id.toLowerCase();
  if (/worker|remote|5080|4090|cuda/.test(s)) return 'remote';
  if (/vaapi|gpu|rocm|qsv|nvenc|npu/.test(s)) return 'gpu';
  return 'cpu';
}

/** Lanes in a stable order (CPU, then the local GPU, then workers), each with its running and queued stages. */
export function lanes(r: RunView): LaneRow[] {
  const by = new Map<string, LaneRow>();
  for (const n of r.order) {
    const st = r.stages[n];
    if (!st?.lane) continue;
    let row = by.get(st.lane);
    if (!row) by.set(st.lane, (row = { id: st.lane, label: laneLabel(st.lane), kind: laneKind(st.lane), running: [], queued: [], done: 0 }));
    if (st.status === 'running') row.running.push(st);
    else if (st.status === 'waiting') row.queued.push(st);
    else if (st.status === 'done') row.done++;
  }
  const rank = (id: string) => {
    const i = LANE_ORDER.findIndex((k) => id.toLowerCase().includes(k));
    return i < 0 ? LANE_ORDER.length : i;
  };
  return [...by.values()].sort((a, b) => rank(a.id) - rank(b.id) || a.id.localeCompare(b.id));
}

/** One wait reason for people: a stage name reads "for <stage>", anything else is shown as sent. */
export function waitText(w: string, r: RunView): string {
  return r.stages[w] ? `for ${w}` : w;
}
