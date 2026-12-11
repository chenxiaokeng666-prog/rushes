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
  /** Every live frame of the run kept and listed (GET /frames), for the live scrub. */
  frame_history?: boolean;
  /** GET /outputs and /media/.../file/{name}. */
  outputs?: boolean;
  /** camoverlay.corner is a reviewed key: the studio may pin the camera to any corner. */
  cam_corner?: boolean;
  /** `signoff: true` on run / rerun (hands-on); absent on older serves. */
  signoff: boolean;
  /** POST /api/takes (a new take folder under the root) and GET /api/takes/{take}/files. */
  new_take?: boolean;
  /** PUT /api/takes/{take}/upload/{name}: footage uploaded from the browser. */
  upload?: boolean;
  /** POST /api/takes/example: the bundled CC0 sample take (a source checkout; not in a wheel install). */
  example?: boolean;
  /** /media/{take}/source/{name} (and its poster.jpg): the take's own files, before any run. */
  source_media?: boolean;
}

/** GET /api/profiles (`rushes profile list`, without paths). */
export interface ProfileRow {
  name: string;
  description: string;
}

/** One question of the first-run profile builder (GET /api/profile/questions). */
export interface ProfileQuestion {
  id: string;
  label: string;
  kind: 'text' | 'choice' | 'boolean' | 'colour' | 'file' | string;
  choices: (string | boolean)[];
  default: string | boolean | number | null;
  help: string;
}

export interface NewTake {
  take: string;
  path: string;
  created: boolean;
}

export interface TakeFile {
  name: string;
  size: number;
  mtime: number;
  kind: 'video' | 'audio';
}

export interface TakeFiles {
  take: string;
  path: string;
  files: TakeFile[];
  /** Files in the folder that are not video or audio (they are ignored). */
  other: number;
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
  video_delay_ms?: number | null;
  video_delay_source?: 'measured' | 'override' | 'none';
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
  schedule?: {
    mode?: string | null;
    deps: Record<string, string[]>;
  };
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
  /** Scheduler mode. Unknown or absent values are treated as serial by the UI. */
  mode?: string | null;
  /** The run's dependency graph: each stage maps to the stages that must finish before it can start. */
  deps?: Record<string, string[]> | null;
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
  /** The crop centre at the start and end, [[x0, y0], [x1, y1]] (frame fractions). */
  centre?: [number, number][];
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
  /** Where the captions stage placed the cue: its baseline (share of the height) and box [x, y, w, h]. */
  placement?: { baseline?: number; style?: string; box?: [number, number, number, number] } | null;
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
/** `rushes feedback apply` data (the parts the studio reads). */
export interface FeedbackApplied {
  applied: { id: string; action: string }[];
  conflicts: { id: string; message: string; fix?: string }[];
  changes: { path: string; op: string; value: unknown; source?: string }[];
  edits_changed: boolean;
  next: string | null;
  warnings: string[];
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
  /** Per-take profile values (SAFE_SET_KEYS only), written to edits.json profile by apply. */
  profile?: Record<string, unknown>;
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
  /** The file it was read from (out/master.mp4, work/draft/draft.mp4, work/voice.wav or a file of the take). */
  source: string;
  /** What it shows: the take's own audio before a mix exists, then the draft, then the master (older serves: absent,
   * always the master). */
  from?: 'source' | 'draft' | 'master';
  duration: number;
  rate: number;
  peaks: [number, number][];
}

// ---- GUI2 (#22 live scrub, SCHED lanes). Frame history is in serve (GUI3); the SCHED fields come with SCHED (the
// mock fakes them, MOCK-ONLY), and the UI works without them.

/** SCHED: where a stage runs and what it waits on. The API adds `lane` and `waits_on` to progress and considering
 * events and a per-stage field in run state (`rushes status` stages). Values are lane ids such as `local-cpu`,
 * `local-vaapi`, `worker-5080`; `waits_on` lists stage names or short reasons. */
export interface SchedFields {
  lane?: string | null;
  waits_on?: string[] | string | null;
}

/** #22: GET /api/takes/{take}/frames?profile=&stage= lists every live frame the current run kept, oldest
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
