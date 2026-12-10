// Everything a run made (#29), in one place: serve lists out/ (GET /outputs) and serves its text files
// (/media/.../file/{name}). Against an older serve without them, the gallery probes the files it knows by name
// through the media endpoints, and says which text outputs need a newer server.
import { ApiError, type Client } from './api';

export type OutputKind = 'video' | 'image' | 'audio' | 'json' | 'text' | 'other';
export interface OutputFile {
  /** Path in the run folder, e.g. out/master.mp4. */
  path: string;
  size: number | null;
  mtime: number | null;
  kind: OutputKind;
}
/** GET /api/takes/{take}/outputs. */
export interface OutputsListing {
  take: string;
  profile: string;
  running: boolean;
  files: OutputFile[];
}

export type Group = 'video' | 'shorts' | 'thumbnails' | 'words' | 'captions' | 'checks' | 'edit' | 'other';
export const GROUP_TITLE: Record<Group, string> = {
  video: 'Video',
  shorts: 'Shorts',
  thumbnails: 'Thumbnails',
  words: 'Title, description, tags',
  captions: 'Captions',
  checks: 'Checks',
  edit: 'Edit',
  other: 'Other files',
};

export function groupOf(path: string): Group {
  const n = path.replace(/^out\//, '');
  if (n === 'master.mp4' || n === 'draft.mp4') return 'video';
  if (/^short_\d+\.(mp4|mov)$/.test(n)) return 'shorts';
  if (/^thumbnail_\d+\.(jpe?g|png|webp)$/.test(n)) return 'thumbnails';
  if (n === 'description.txt' || n === 'meta.json') return 'words';
  if (/^captions\.(srt|vtt|ass)$/.test(n)) return 'captions';
  if (n === 'qa.json' || n === 'contact.jpg') return 'checks';
  if (/\.(edl|xml|otio|fcpxml)$/.test(n)) return 'edit';
  return 'other';
}

/** Number in short_3.mp4 / thumbnail_2.jpg, for natural order. */
const num = (p: string) => Number(/_(\d+)\./.exec(p)?.[1] ?? 0);
export function grouped(files: OutputFile[]): Partial<Record<Group, OutputFile[]>> {
  const out: Partial<Record<Group, OutputFile[]>> = {};
  for (const f of files) (out[groupOf(f.path)] ??= []).push(f);
  for (const g of Object.values(out)) g!.sort((a, b) => num(a.path) - num(b.path) || a.path.localeCompare(b.path));
  return out;
}

// serve's _kind (src/rushes/serve/app.py): by extension; `other` is sent as application/octet-stream
const KINDS: [OutputKind, RegExp][] = [
  ['video', /\.(mp4|mov|mkv|webm|m4v|avi|mts)$/i],
  ['image', /\.(jpe?g|png|webp|gif)$/i],
  ['audio', /\.(wav|flac|m4a|mp3|aac|ogg|opus)$/i],
  ['json', /\.json$/i],
  ['text', /\.(txt|srt|vtt|ass|ssa|md|csv|tsv|edl|log|xml|fcpxml|otio|ya?ml|toml)$/i],
];
export const kindOf = (path: string): OutputKind => KINDS.find(([, re]) => re.test(path))?.[0] ?? 'other';
/** serve's preview endpoint takes images and videos only (MEDIA_EXT). */
export const previewable = (path: string): boolean => kindOf(path) === 'video' || kindOf(path) === 'image';

export function bytes(n: number | null | undefined): string {
  if (n == null) return '';
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(0)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(2)} GB`;
}

/** Where a file is served: images and videos through preview, the rest through the file endpoint. */
export function fileUrl(c: Client, take: string, profile: string, path: string, download = false): string {
  // preview() refuses an empty, absolute or dot segment: such a name gets no link
  if (previewable(path) && !download) return c.preview(take, profile, path) ?? 'about:blank';
  const name = path.replace(/^out\//, '');
  return previewable(path) ? (c.preview(take, profile, path) ?? 'about:blank') : c.media(take, profile, `file/${encodeURIComponent(name)}`, download ? { download: 1 } : {});
}
/** A link to share or paste: the same URL without the session token (the browser's cookie carries it). */
export function shareLink(url: string): string {
  const u = new URL(url);
  u.searchParams.delete('t');
  return u.toString();
}

/** Files the gallery probes by name when serve cannot list out/ (each answers 200/206 or 404). */
export const PROBE_MEDIA = [
  'out/master.mp4',
  ...[1, 2, 3, 4, 5, 6].map((k) => `out/thumbnail_${k}.jpg`),
  ...[1, 2, 3, 4, 5, 6].map((k) => `out/short_${k}.mp4`),
  'out/contact.jpg',
];
/** Text outputs a finished run writes; without the file endpoint they are named, not shown. */
export const KNOWN_TEXT = ['out/description.txt', 'out/meta.json', 'out/captions.srt', 'out/captions.vtt', 'out/timeline.edl', 'out/qa.json'];

export interface Loaded {
  files: OutputFile[];
  running: boolean;
  /** true: serve listed out/ (ask A1); false: the media files were probed by name. */
  listed: boolean;
  /** Text files served (ask A4); false: they need the server. */
  text: boolean;
}

type Fetcher = (url: string, init?: RequestInit) => Promise<Response>;

export async function loadOutputs(c: Client, take: string, profile: string, f: Fetcher = (u, i) => fetch(u, i)): Promise<Loaded> {
  try {
    const l = await c.get<OutputsListing>(`api/takes/${encodeURIComponent(take)}/outputs`, { profile });
    return { files: l.files, running: l.running, listed: true, text: true };
  } catch (e) {
    if (!(e instanceof ApiError) || e.status !== 404) throw e;
  }
  const probe = async (path: string): Promise<OutputFile | null> => {
    const url = path === 'out/master.mp4' ? c.media(take, profile, 'master') : c.preview(take, profile, path);
    if (!url) return null;
    try {
      const r = await f(url, { headers: { Range: 'bytes=0-0' } });
      if (!r.ok) return null;
      const total = Number(/\/(\d+)$/.exec(r.headers.get('Content-Range') ?? '')?.[1] ?? r.headers.get('Content-Length') ?? NaN);
      return { path, size: Number.isFinite(total) ? total : null, mtime: null, kind: kindOf(path) };
    } catch {
      return null;
    }
  };
  const found = (await Promise.all(PROBE_MEDIA.map(probe))).filter((x): x is OutputFile => !!x);
  return { files: found, running: false, listed: false, text: false };
}
