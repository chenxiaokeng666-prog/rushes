// Types of the `rushes serve` API (docs/reference/serve-api.yaml) and the run files it returns.

export interface EnvelopeError {
  kind: string;
  message: string;
  fix: string;
  stage?: string | null;
  file?: string | null;
}

export interface Envelope<T = unknown> {
  rushes_json: 1;
  command: string;
  ok: boolean;
  data: T;
  error: EnvelopeError | null;
  warnings: string[];
}

export interface Capabilities {
  feedback: boolean;
  draft: boolean;
  open_folder: boolean;
  /** GUI2 ask, not in serve yet: every live frame of the run kept and listed (frame-strip index), for the live scrub. */
  frame_history?: boolean;
  /** `signoff: true` on run / rerun (hands-on); absent on older serves. */
  signoff: boolean;
}

export interface TakeRun {
  profile: string;
  outdir: string;
  status: string;
  master: boolean;
  draft: boolean;
  running: string | null;
}

export interface Take {
  take: string;
  path: string;
  videos: string[];
  /** Per-source detail when the server knows it (multi-file takes: camera, screen, program). */
  sources?: Source[];
  profiles: string[];
  runs: TakeRun[];
}

export type SourceRole = 'main' | 'cam' | 'screen' | 'program' | 'audio' | 'other';

export interface Source {
  file: string;
  role: SourceRole;
  duration?: number | null;
  width?: number | null;
  height?: number | null;
  fps?: number | null;
  /** ingest: roles from work/ingest.json; name: guessed from the file name before ingest. */
  from?: 'ingest' | 'name';
  size?: number | null;
  audio?: number | null;
  offset?: number | null;
}

export type RunState = 'running' | 'paused' | 'done' | 'failed' | 'cancelled';

export interface Run {
  run_id: string;
  state: RunState;
  take: string;
  profile: string;
  argv?: string[];
  pid?: number | null;
  started?: number;
  ended?: number | null;
  exit_code?: number | null;
  events_run?: string | null;
  last_event?: RushesEvent | null;
  envelope?: Envelope | null;
  stderr_tail?: string;
}

export interface RunRequest {
  profile?: string;
  tier?: 'full' | 'draft';
  /** Draft proxy height (tier draft only; from/to/only/no_signoff are refused with a draft). */
  height?: 480 | 720;
  from?: string;
  to?: string;
  only?: string[];
  set?: string[];
  force?: boolean;
  no_signoff?: boolean;
  /** Hands-on: hold the render for the sign-offs (serve maps it to review.signoff=true; only true is accepted). */
  signoff?: true;
}

export interface StageState {
  status: string;
  at?: string;
  key?: string;
  secs?: number;
  [k: string]: unknown;
}

export interface Status {
  schema: string;
  take: string;
  profile: string;
  stages: Record<string, StageState>;
}

// ---- rushes.event/1 (docs/reference/events.md), plus the D2 `frame` and `device` events.
interface EventBase {
  schema: 'rushes.event/1';
  seq: number;
  t: number;
  run: string;
  stage: string | null;
}
export interface RunStartEvent extends EventBase {
  type: 'run_start';
  stages: string[];
  take: string;
  outdir: string;
  profile: string;
}
export interface StartEvent extends EventBase {
  type: 'start';
  stage: string;
  layer: string;
  index: number;
  of: number;
}
export interface ProgressEvent extends EventBase {
  type: 'progress';
  stage: string;
  fraction?: number;
  piece?: number;
  pieces?: number;
  frames?: number;
  fps?: number;
  eta_s?: number;
  message?: string;
}
export interface PreviewEvent extends EventBase {
  type: 'preview';
  stage: string;
  path: string;
  kind: 'image' | 'video';
  piece?: number;
}
export interface GateEvent extends EventBase {
  type: 'gate';
  stage: string;
  gate: string;
  ok: boolean;
  warn_only: boolean;
}
export interface DoneEvent extends EventBase {
  type: 'done';
  stage: string;
  secs: number;
  cache: 'hit' | 'miss' | 'skip';
  note?: string;
}
export interface ErrorEvent extends EventBase {
  type: 'error';
  stage: string;
  kind: string;
  message: string;
  fix: string;
  secs?: number;
}
export interface RunEndEvent extends EventBase {
  type: 'run_end';
  ok: boolean;
  failed: string | null;
  secs?: number;
  kind?: string;
  message?: string;
  fix?: string;
}
export interface FrameEvent extends EventBase {
  type: 'frame';
  stage: string;
  path: string;
  kind: 'frame' | 'matte' | 'overlay';
  t_out?: number;
  piece?: number;
}
export interface DeviceEvent extends EventBase {
  type: 'device';
  stage: string;
  backend: string;
  engine?: string;
}
/** notice: the stage goes on degraded (a warning or a plain notice), with one command that fixes it. */
export interface NoticeEvent extends EventBase {
  type: 'notice';
  stage: string;
  kind: string;
  message: string;
  fix?: string | null;
}
export type RushesEvent =
  | NoticeEvent
  | RunStartEvent
  | StartEvent
  | ProgressEvent
  | PreviewEvent
  | GateEvent
  | DoneEvent
  | ErrorEvent
  | RunEndEvent
  | FrameEvent
  | DeviceEvent;

// ---- rushes.review_pack/1 (docs/reference/review-pack.md)
export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}
interface EntryBase {
  id: string;
  rev: string;
  n: number;
  anchor: 'take' | 'sentence' | 'end' | 'out';
  key: unknown;
  stale: boolean;
}
export interface CutEntry extends EntryBase {
  rush: string;
  src0: number;
  src1: number;
  out0: number;
  out1: number;
  f0: number;
  f1: number;
  frames: number;
  sids: number[];
  text: string;
}
export interface RemovedEntry extends EntryBase {
  sid: number;
  src0: number;
  src1: number;
  text: string;
  reasons: string[];
}
/** trim: a word-level trim inside a kept sentence (W1): filler, repeat or false start, cut or kept. Take time. */
export interface TrimEntry extends EntryBase {
  rush?: string;
  reason: string;
  text: string;
  action: string;
  why?: string | null;
  src0: number;
  src1: number;
  cut0?: number | null;
  cut1?: number | null;
}
/** move: a camera move the moves stage placed (push-in, punch-in, ken-burns). Output time. */
export interface MoveEntry extends EntryBase {
  kind: string;
  out0: number;
  out1: number;
  scale0: number;
  scale1: number;
  reason: string;
}
export interface ChapterEntry extends EntryBase {
  t: number;
  title: string;
  plan_sid?: number;
  sid?: number;
  src: number | null;
}
export interface CaptionEntry extends EntryBase {
  t0: number;
  t1: number;
  text: string;
  src: number | null;
  placement?: unknown;
}
export interface GraphicEntry extends EntryBase {
  kind: string;
  template: string;
  params: Record<string, unknown>;
  out0: number;
  out1: number;
  f0: number;
  f1: number;
  src: number | null;
  box?: Box;
  clip?: string;
  ref?: string;
}
export interface OverlayEntry extends EntryBase {
  kind: string;
  owner: string;
  out0: number;
  out1: number;
  src0?: number;
  src1?: number;
  box?: Box;
  ref?: string;
}
export interface ReviewPack {
  schema?: string;
  id_scheme: string;
  out_fps: number;
  runtime: number;
  /** Seconds the master carries in front of the edit (held lead-in picture, intro clip); pack times are edit time. */
  master_offset_s?: number;
  source_duration: number;
  counts: Record<string, number>;
  cuts: CutEntry[];
  removed: RemovedEntry[];
  chapters: ChapterEntry[];
  captions: CaptionEntry[];
  graphics: GraphicEntry[];
  overlays: OverlayEntry[];
  trims?: TrimEntry[];
  moves?: MoveEntry[];
  warnings: string[];
  links: { draft: string | null; review: string | null };
  path?: string;
}

// ---- rushes.signoff/1 status (docs/how-to/sign-off.md)
export type SignoffGroupName = 'cut' | 'look' | 'package';
export interface SignoffGroup {
  group: SignoffGroupName;
  stages: string[];
  missing: string[];
  state: 'unsigned' | 'signed' | 'stale';
  changed: string[];
  drafts_changed: string[];
  at: string | null;
  note: string;
  sample: string;
  can_sign: boolean;
}
export interface SignoffStatus {
  path: string;
  enforced: boolean;
  signed: SignoffGroupName | null;
  groups: SignoffGroup[];
}

// ---- rushes.feedback/1 (R3)
// ---- rushes.feedback/1 (<take>/feedback.json; src/rushes/data/schema/artifacts/feedback.json)
/** What a `change` decision may carry: captions take text, chapters title, graphics params / hold / place,
 * overlays params (the owner's profile values, safe keys only). */
export interface ChangeFields {
  text?: string;
  title?: string;
  params?: Record<string, unknown>;
  hold?: number;
  place?: 'top-left' | 'top-right' | 'bottom-left' | 'bottom-right' | 'top-center' | 'bottom-center' | 'center';
}
export interface FeedbackDecision extends ChangeFields {
  id: string;
  rev?: string;
  key?: unknown[];
  action: 'approve' | 'reject' | 'change';
  note?: string;
}
export interface FeedbackNote {
  t: number;
  text: string;
}
export interface Feedback {
  schema?: 'rushes.feedback/1';
  decisions?: FeedbackDecision[];
  notes?: FeedbackNote[];
  text?: string;
}

// ---- data endpoints
export interface WordsOut {
  schema: string;
  words: [number, number, string][];
}
export interface EdlPiece {
  src0: number;
  src1: number;
  out0: number;
  out1: number;
  f0: number;
  f1: number;
  rush: string;
  sids?: number[];
}
export interface Edl {
  schema: string;
  out_fps: number;
  runtime: number;
  pieces: EdlPiece[];
  chapters?: unknown[];
}
export interface Peaks {
  schema: string;
  source: string;
  duration: number;
  rate: number;
  peaks: [number, number][];
}

// ---- GUI2 (#22 live scrub, SCHED lanes). Fields below are not in serve yet: the mock fakes them (MOCK-ONLY), and the
// UI works without them.

/** SCHED: where a stage runs and what it waits on. The API adds `lane` and `waits_on` to progress and considering
 * events and a per-stage field in run state (`rushes status` stages). Values are lane ids such as `local-cpu`,
 * `local-vaapi`, `worker-5080`; `waits_on` lists stage names or short reasons. */
export interface SchedFields {
  lane?: string | null;
  waits_on?: string[] | string | null;
}

/** GUI2 ask (#22): GET /api/takes/{take}/frames?profile=&stage= lists every live frame the current run kept, oldest
 * first (envelope data); each is served at /media/{take}/{profile}/live/{stage}/{k}.jpg. Capability: `frame_history`. */
export interface FrameIndexEntry {
  k: number;
  seq: number;
  t_out: number | null;
  piece?: number | null;
  kind?: string;
}
export interface FrameIndex {
  stage: string;
  frames: FrameIndexEntry[];
}
