// One take + profile: its live event stream (WebSocket, reconnecting), the run model, and the run data the views
// draw from (status, words, EDL, peaks, the live run). Created by a view, closed when it unmounts.
import { FrameHistory } from './frames.svelte';
import { app } from './app.svelte';
import { changesFrom, plainText, withChanges, type Change } from './changes';
import { emptyRun, reduce, type RunView } from './runModel';
import { agentReduce, emptyAgent, type AgentView } from './agentModel';
import type { Edl, Feedback, Peaks, Run, RushesEvent, Source, Status, Take, WordsOut } from './types';
import { takeSources } from './sources';
import { emptyFeedback, fromFeedback, toFeedback, type FeedbackState } from './reviewModel';
import { ApiError } from './api';

/** norun: serve closed the stream with 4404 (this take never ran with this profile); it reconnects once a run starts.
 *  busy: 1013, too many event sockets; it retries slowly. */
export type Conn = 'connecting' | 'live' | 'retrying' | 'norun' | 'busy' | 'closed';

/** An event the reducers can take: an object with a string type; a run_start must list its stages. */
export function usable(ev: unknown): ev is RushesEvent {
  if (typeof ev !== 'object' || ev === null || Array.isArray(ev)) return false;
  const e = ev as { type?: unknown; stages?: unknown };
  if (typeof e.type !== 'string') return false;
  if (e.type === 'run_start' && !(Array.isArray(e.stages) && e.stages.every((x) => typeof x === 'string'))) return false;
  return true;
}

export class Session {
  run = $state<RunView>(emptyRun());
  agent = $state<AgentView>(emptyAgent());
  conn = $state<Conn>('connecting');
  status = $state<Status | null>(null);
  words = $state<WordsOut | null>(null);
  sources = $state<Source[]>([]);
  edl = $state<Edl | null>(null);
  peaks = $state<Peaks | null>(null);
  /** The waveform: loading, drawn (`peaks`), `none` (the take has no audio), or `later` (an older serve draws it
   * only from the mix). */
  peaksState = $state<'loading' | 'ready' | 'none' | 'later'>('loading');
  active = $state<Run | null>(null);
  lastSecs = $state<Record<string, number>>({});
  loadError = $state<{ status: number; message: string; fix: string } | null>(null);
  /** #22 live scrub: frames each stage rendered so far in this run. */
  readonly frames: FrameHistory;

  // Feedback on the review pack (R3), shared by the review view and the agent panel, with undo / redo.
  fb = $state<FeedbackState>(emptyFeedback());
  /** Proposed changes beyond approve / reject (lib/changes.ts says how each reaches the feedback file). */
  changes = $state<Change[]>([]);
  /** The feedback file's own free text (not proposed changes), kept as it was. */
  private fbText = '';
  fbAvailable = $state<boolean | null>(null);
  private undoStack: { fb: FeedbackState; changes: Session['changes'] }[] = [];
  private redoStack: { fb: FeedbackState; changes: Session['changes'] }[] = [];
  canUndo = $state(false);
  canRedo = $state(false);

  private ws: WebSocket | null = null;
  private closed = false;
  private retry = 0;
  private poll: ReturnType<typeof setInterval> | null = null;
  private pending: RushesEvent[] = [];
  private raf = 0;
  private statusTick = 0;

  constructor(
    readonly take: string,
    readonly profile: string,
  ) {
    this.frames = new FrameHistory(take, profile);
  }

  open(): void {
    this.connect();
    void this.refresh();
    this.poll = setInterval(() => void this.refreshRun(), 2000);
  }

  close(): void {
    this.closed = true;
    this.frames.dispose();
    this.ws?.close();
    if (this.poll) clearInterval(this.poll);
    if (this.raf) cancelAnimationFrame(this.raf);
    this.conn = 'closed';
  }

  private connect(): void {
    if (this.closed || this.loadError) return;
    this.conn = this.retry ? 'retrying' : 'connecting';
    let ws: WebSocket;
    try {
      ws = new WebSocket(app.client.eventsUrl(this.take, this.profile));
    } catch {
      return this.reconnect();
    }
    this.ws = ws;
    ws.onopen = () => {
      this.conn = 'live';
      this.retry = 0;
    };
    ws.onmessage = (m) => {
      let ev: unknown;
      try {
        ev = JSON.parse(String(m.data));
      } catch {
        return;
      }
      if (!usable(ev)) return; // a stray line never drops the rest of the batch
      this.pending.push(ev);
      // Batch a replay burst into one state change per frame.
      if (!this.raf) this.raf = requestAnimationFrame(() => this.flush());
    };
    ws.onclose = (e) => {
      if (this.ws !== ws) return;
      if (e.code === 4404) {
        this.conn = 'norun';
        this.retry = 0;
        return;
      }
      if (e.code === 1013) {
        this.conn = 'busy';
        if (!this.closed) setTimeout(() => this.connect(), 15000);
        return;
      }
      this.reconnect();
    };
  }

  private flush(): void {
    this.raf = 0;
    const batch = this.pending;
    this.pending = [];
    let r = this.run;
    let a = this.agent;
    let ended = false;
    for (const e of batch) {
      try {
        r = reduce(r, e);
        a = agentReduce(a, e);
      } catch {
        continue; // one malformed event is skipped; the rest of the batch still applies
      }
      if (e.type === 'run_start') this.frames.reset(e.run);
      else if (e.type === 'frame') this.frames.onFrame(e);
      if (e.type === 'run_end' || (e.type === 'done' && ['cut', 'render', 'captions'].includes(e.stage))) ended = true;
    }
    this.run = r;
    this.agent = a;
    if (ended) void this.refresh();
  }

  private reconnect(): void {
    if (this.closed || this.loadError) return;
    this.conn = 'retrying';
    const delay = Math.min(8000, 500 * 2 ** this.retry++);
    setTimeout(() => this.connect(), delay);
  }

  async refresh(): Promise<void> {
    const c = app.client;
    const [status, words, edl, peaks, takes] = await Promise.allSettled([
      c.status(this.take, this.profile),
      c.words(this.take, this.profile),
      c.edl(this.take, this.profile),
      c.peaks(this.take, this.profile, 1600),
      c.takes(),
    ]);
    let knownTake: Take | undefined = takes.status === 'fulfilled' ? takes.value.find((x) => x.take === this.take) : undefined;
    // A take folder with no footage yet is not in the take list; a serve with new_take can still tell that it exists.
    if (!knownTake && takes.status === 'fulfilled' && app.caps.new_take) {
      try {
        const f = await c.files(this.take);
        knownTake = { take: this.take, path: f.path, videos: [], sources: [], profiles: [], runs: [] };
      } catch {
        knownTake = undefined;
      }
    }
    if (knownTake) this.sources = takeSources(knownTake);
    else if (takes.status === 'fulfilled') this.failLoad(new ApiError(404, null), `No take called ${this.take}`);
    if (status.status === 'fulfilled') {
      this.status = status.value;
      const secs: Record<string, number> = {};
      for (const [k, v] of Object.entries(status.value.stages ?? {})) if (typeof v.secs === 'number') secs[k] = v.secs;
      this.lastSecs = secs;
      this.loadError = null;
    } else if (status.reason instanceof ApiError && status.reason.status === 400) {
      this.failLoad(status.reason, `No profile called ${this.profile}`);
    } else if (status.reason instanceof ApiError && status.reason.status === 404 && takes.status === 'fulfilled' && !knownTake) {
      this.failLoad(status.reason, `No take called ${this.take}`);
    }
    if (words.status === 'fulfilled') this.words = words.value;
    if (edl.status === 'fulfilled') this.edl = edl.value;
    if (peaks.status === 'fulfilled') {
      this.peaks = peaks.value;
      this.peaksState = 'ready';
    } else if (!this.peaks) {
      const msg = peaks.reason instanceof ApiError ? (peaks.reason.envelope?.error?.message ?? '') : '';
      this.peaksState = /no audio track/i.test(msg) ? 'none' : peaks.reason instanceof ApiError && peaks.reason.status === 404 ? 'later' : 'loading';
    }
    await this.refreshRun();
  }

  private failLoad(e: ApiError, fallback: string): void {
    this.loadError = { status: e.status, message: e.envelope?.error?.message || fallback, fix: e.fix };
    this.conn = 'closed';
    this.ws?.close();
  }

  async refreshRun(): Promise<void> {
    try {
      const runs = await app.client.runs();
      this.active = runs.find((r) => r.take === this.take && r.profile === this.profile && (r.state === 'running' || r.state === 'paused')) ?? null;
      // The stream was refused because nothing had run yet: open it now that a run exists.
      if (this.active && this.conn === 'norun') this.connect();
      // SCHED: run state carries each stage's lane and what it waits on; re-read it now and then while a run goes.
      if (this.active && ++this.statusTick % 3 === 0) {
        try {
          this.status = await app.client.status(this.take, this.profile);
        } catch {
          /* keep the last status */
        }
      }
    } catch {
      /* the socket shows the connection state */
    }
  }

  edit(fn: (fb: FeedbackState, changes: Session['changes']) => { fb: FeedbackState; changes: Session['changes'] }): void {
    this.undoStack.push({ fb: this.fb, changes: this.changes });
    if (this.undoStack.length > 200) this.undoStack.shift();
    this.redoStack = [];
    const next = fn(this.fb, this.changes);
    this.fb = { ...next.fb, dirty: true };
    this.changes = next.changes;
    this.canUndo = true;
    this.canRedo = false;
  }
  undo(): void {
    const prev = this.undoStack.pop();
    if (!prev) return;
    this.redoStack.push({ fb: this.fb, changes: this.changes });
    this.fb = { ...prev.fb, dirty: true };
    this.changes = prev.changes;
    this.canUndo = this.undoStack.length > 0;
    this.canRedo = true;
  }
  redo(): void {
    const next = this.redoStack.pop();
    if (!next) return;
    this.undoStack.push({ fb: this.fb, changes: this.changes });
    this.fb = { ...next.fb, dirty: true };
    this.changes = next.changes;
    this.canUndo = true;
    this.canRedo = this.redoStack.length > 0;
  }

  async loadFeedback(): Promise<void> {
    try {
      const f = await app.client.feedback(this.take, this.profile);
      this.fb = fromFeedback(f);
      this.changes = changesFrom(f);
      this.fbText = plainText(f);
      this.fbAvailable = true;
    } catch (e) {
      this.fbAvailable = e instanceof ApiError && e.notYet ? false : null;
    }
  }

  feedbackFile(): Feedback {
    const f = toFeedback(this.fb);
    return withChanges(this.fbText ? { ...f, text: this.fbText } : f, this.changes);
  }

  async saveFeedback(): Promise<boolean> {
    try {
      await app.client.saveFeedback(this.take, this.profile, this.feedbackFile());
      this.fb = { ...this.fb, dirty: false };
      return true;
    } catch (e) {
      if (e instanceof ApiError && e.notYet) this.fbAvailable = false;
      app.error(e, 'Could not save the feedback');
      return false;
    }
  }

  /** Output duration known so far (EDL runtime, else the peaks' duration). */
  get duration(): number {
    return this.edl?.runtime ?? this.peaks?.duration ?? 0;
  }
}
