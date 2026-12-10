// Typed client of `rushes serve` (docs/reference/serve-api.yaml).
// Every URL is relative to the page, so the UI works on 127.0.0.1, on a LAN address and behind a path prefix.
// The session token comes from the page URL (`?t=`); it is sent as a Bearer header on API calls and as `t=` on
// media and WebSocket URLs (serve sets a per-port session cookie and redirects the first load to drop ?t=, which covers those as well).
import type {
  Capabilities,
  Edl,
  Envelope,
  Feedback,
  Peaks,
  ReviewPack,
  Run,
  RunRequest,
  SignoffGroupName,
  SignoffStatus,
  Status,
  Take,
  WordsOut,
  FrameIndex,
  FeedbackApplied,
  NewTake,
  ProfileQuestion,
  ProfileRow,
  TakeFiles,
} from './types';

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly envelope: Envelope | null,
  ) {
    super(envelope?.error?.message ?? `HTTP ${status}`);
    this.name = 'ApiError';
  }
  get kind(): string {
    return this.envelope?.error?.kind ?? (this.status === 0 ? 'network' : 'http');
  }
  get fix(): string {
    return this.envelope?.error?.fix ?? '';
  }
  /** 501: the feature is not in this server's build (an older serve); the UI shows "coming soon". */
  get notYet(): boolean {
    return this.status === 501;
  }
}

export type Fetch = typeof fetch;

export interface ClientOptions {
  /** The page URL the client resolves against (location.href in the app). */
  base: string;
  token?: string | null;
  fetch?: Fetch;
}

const enc = encodeURIComponent;

export function tokenFrom(href: string): string | null {
  try {
    return new URL(href).searchParams.get('t');
  } catch {
    return null;
  }
}

export class Client {
  readonly base: string;
  readonly token: string | null;
  private readonly f: Fetch;

  constructor(opts: ClientOptions) {
    this.base = opts.base;
    this.token = opts.token ?? tokenFrom(opts.base);
    this.f = opts.fetch ?? ((...a) => fetch(...a));
  }

  /** A same-origin URL for a relative path (no leading slash), with query parameters. */
  url(path: string, query: Record<string, string | number | undefined | null> = {}, withToken = false): string {
    const u = new URL(path, this.base);
    u.hash = '';
    u.search = '';
    for (const [k, v] of Object.entries(query)) if (v !== undefined && v !== null) u.searchParams.set(k, String(v));
    if (withToken && this.token) u.searchParams.set('t', this.token);
    return u.toString();
  }

  async request<T>(method: string, path: string, query: Record<string, string | number | undefined> = {}, body?: unknown): Promise<T> {
    const headers: Record<string, string> = { Accept: 'application/json' };
    if (this.token) headers.Authorization = `Bearer ${this.token}`;
    // serve refuses a POST without a JSON content type (415), so every POST carries a JSON body.
    if (method === 'POST' && body === undefined) body = {};
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    let res: Response;
    try {
      res = await this.f(this.url(path, query), {
        method,
        headers,
        body: body === undefined ? undefined : JSON.stringify(body),
        credentials: 'same-origin',
      });
    } catch {
      throw new ApiError(0, null);
    }
    let env: Envelope<T> | null = null;
    try {
      env = (await res.json()) as Envelope<T>;
    } catch {
      env = null;
    }
    if (!res.ok || !env || !env.ok) throw new ApiError(res.status, env as Envelope | null);
    return env.data;
  }

  get<T>(path: string, query: Record<string, string | number | undefined> = {}): Promise<T> {
    return this.request<T>('GET', path, query);
  }
  post<T>(path: string, body: unknown = {}, query: Record<string, string | number | undefined> = {}): Promise<T> {
    return this.request<T>('POST', path, query, body);
  }

  // ---- endpoints
  async capabilities(): Promise<Capabilities> {
    const c = await this.get<{ serve?: { capabilities?: Partial<Capabilities> } }>('api/contract');
    const caps = c.serve?.capabilities ?? {};
    return {
      feedback: !!caps.feedback,
      draft: !!caps.draft,
      open_folder: !!caps.open_folder,
      frame_history: !!caps.frame_history,
      outputs: !!caps.outputs,
      cam_corner: !!caps.cam_corner,
      signoff: caps.signoff === true,
      new_take: caps.new_take === true,
      upload: caps.upload === true,
      example: caps.example === true,
      source_media: caps.source_media === true,
    };
  }
  takes(): Promise<Take[]> {
    return this.get<Take[]>('api/takes');
  }
  status(take: string, profile: string): Promise<Status> {
    return this.get<Status>(`api/takes/${enc(take)}/status`, { profile });
  }
  run(take: string, req: RunRequest): Promise<Run> {
    return this.post<Run>(`api/takes/${enc(take)}/run`, req);
  }
  rerun(take: string, profile: string, stage: string): Promise<Run> {
    return this.post<Run>(`api/takes/${enc(take)}/rerun`, { profile, stage });
  }
  runs(): Promise<Run[]> {
    return this.get<Run[]>('api/runs');
  }
  runInfo(id: string): Promise<Run> {
    return this.get<Run>(`api/runs/${enc(id)}`);
  }
  control(id: string, action: 'cancel' | 'pause' | 'resume'): Promise<Run> {
    return this.post<Run>(`api/runs/${enc(id)}/${action}`);
  }
  reviewPack(take: string, profile: string): Promise<ReviewPack> {
    return this.get<ReviewPack>(`api/takes/${enc(take)}/review-pack`, { profile });
  }
  feedback(take: string, profile: string): Promise<Feedback> {
    return this.get<Feedback>(`api/takes/${enc(take)}/feedback`, { profile });
  }
  saveFeedback(take: string, profile: string, fb: Feedback): Promise<unknown> {
    return this.post(`api/takes/${enc(take)}/feedback`, fb, { profile });
  }
  /** `rushes feedback apply`: writes edits.json; it starts no run (the studio re-runs from the earliest stage). */
  applyFeedback(take: string, profile: string): Promise<FeedbackApplied> {
    return this.post<FeedbackApplied>(`api/takes/${enc(take)}/feedback/apply`, {}, { profile });
  }
  signoff(take: string, profile: string): Promise<SignoffStatus> {
    return this.get<SignoffStatus>(`api/takes/${enc(take)}/signoff`, { profile });
  }
  sign(take: string, profile: string, group: SignoffGroupName, note = ''): Promise<SignoffStatus> {
    return this.post<SignoffStatus>(`api/takes/${enc(take)}/signoff/${group}`, { profile, note });
  }
  qa(take: string, profile: string): Promise<Record<string, unknown>> {
    return this.get(`api/takes/${enc(take)}/qa`, { profile });
  }
  words(take: string, profile: string): Promise<WordsOut> {
    return this.get<WordsOut>(`api/takes/${enc(take)}/data/words`, { profile });
  }
  edl(take: string, profile: string): Promise<Edl> {
    return this.get<Edl>(`api/takes/${enc(take)}/data/edl`, { profile });
  }
  peaks(take: string, profile: string, n = 1200): Promise<Peaks> {
    return this.get<Peaks>(`api/takes/${enc(take)}/data/peaks`, { profile, n });
  }
  openFolder(take: string, profile: string, what: 'out' | 'run' | 'take' = 'out'): Promise<{ path: string }> {
    return this.post(`api/takes/${enc(take)}/open`, { profile, what });
  }

  // ---- media and events
  media(take: string, profile: string, what: string, query: Record<string, string | number | undefined> = {}): string {
    return this.url(`media/${enc(take)}/${enc(profile)}/${what}`, query, true);
  }
  /** A run file by its run-relative path (event paths come from a file on disk): null for an empty, absolute or
   * dot segment, which the server would refuse anyway. */
  preview(take: string, profile: string, path: string): string | null {
    const parts = path.split('/');
    if (!path || parts.some((p) => p === '' || p === '.' || p === '..' || p.includes('\\'))) return null;
    return this.media(take, profile, `preview/${parts.map(enc).join('/')}`);
  }
  live(take: string, profile: string, stage: string, n: number): string {
    return this.media(take, profile, `live/${enc(stage)}.jpg`, { n });
  }
  /** Capability `frame_history`: the live frames the run kept for a stage, oldest first. */
  frameIndex(take: string, profile: string, stage: string): Promise<FrameIndex> {
    return this.get<FrameIndex>(`api/takes/${enc(take)}/frames`, { profile, stage });
  }
  /** Capability `frame_history`: kept live frame k of a stage. */
  keptFrame(take: string, profile: string, stage: string, k: number): string {
    return this.media(take, profile, `live/${enc(stage)}/${k}.jpg`);
  }
  beforeAfter(take: string, profile: string, stage: string, at: number, view: 'side' | 'before' | 'after' = 'side', h = 720): string {
    return this.media(take, profile, `beforeafter/${enc(stage)}`, { at: at.toFixed(3), view, h });
  }
  // ---- new project (home page)
  profiles(): Promise<ProfileRow[]> {
    return this.get<ProfileRow[]>('api/profiles');
  }
  profileQuestions(): Promise<ProfileQuestion[]> {
    return this.get<ProfileQuestion[]>('api/profile/questions');
  }
  profileDraft(answers: Record<string, unknown>): Promise<{ toml: string | null; errors: string[] }> {
    return this.post('api/profile/draft', { answers });
  }
  profileSave(answers: Record<string, unknown>, overwrite = false): Promise<{ path: string; name: string }> {
    return this.post('api/profile/save', { answers, overwrite });
  }
  newTake(name: string, existOk = false): Promise<NewTake> {
    return this.post<NewTake>('api/takes', existOk ? { name, exist_ok: true } : { name });
  }
  example(): Promise<NewTake> {
    return this.post<NewTake>('api/takes/example');
  }
  files(take: string): Promise<TakeFiles> {
    return this.get<TakeFiles>(`api/takes/${enc(take)}/files`);
  }
  /** Capability `source_media`: a file of the take itself (Range requests), and a still from it. */
  source(take: string, name: string): string {
    return this.url(`media/${enc(take)}/source/${enc(name)}`, {}, true);
  }
  poster(take: string, name: string): string {
    return this.url(`media/${enc(take)}/source/${enc(name)}/poster.jpg`, {}, true);
  }
  /** Capability `upload`: PUT one file into the take folder, with progress (fetch has no upload progress). */
  upload(take: string, file: File, onProgress: (sent: number, total: number) => void, signal?: AbortSignal): Promise<{ file: string; size: number }> {
    return new Promise((resolve, reject) => {
      const x = new XMLHttpRequest();
      x.open('PUT', this.url(`api/takes/${enc(take)}/upload/${enc(file.name)}`));
      if (this.token) x.setRequestHeader('Authorization', `Bearer ${this.token}`);
      x.setRequestHeader('Content-Type', 'application/octet-stream');
      x.upload.onprogress = (e) => onProgress(e.loaded, e.lengthComputable ? e.total : file.size);
      x.onload = () => {
        let env: Envelope<{ file: string; size: number }> | null = null;
        try {
          env = JSON.parse(x.responseText);
        } catch {
          env = null;
        }
        if (x.status >= 200 && x.status < 300 && env?.ok) resolve(env.data);
        else reject(new ApiError(x.status, env as Envelope | null));
      };
      x.onerror = () => reject(new ApiError(0, null));
      x.onabort = () => reject(new ApiError(0, null));
      signal?.addEventListener('abort', () => x.abort());
      x.send(file);
    });
  }

  eventsUrl(take: string, profile: string): string {
    const u = new URL(this.url(`api/events/${enc(take)}`, { profile }, true));
    u.protocol = u.protocol === 'https:' ? 'wss:' : 'ws:';
    return u.toString();
  }
}
