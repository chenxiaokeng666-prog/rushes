import type { Source, SourceRole, Take } from './types';

// A take is one or more files: OBS-style takes keep the camera, the screen and the program feed apart. The server
// sends `sources` with roles and durations when it has them; otherwise the role is guessed from the file name.
const GUESS: [RegExp, SourceRole][] = [
  [/(^|[^a-z])(cam|camera|face|webcam)/i, 'cam'],
  [/(^|[^a-z])(screen|display|desktop|capture)/i, 'screen'],
  [/(^|[^a-z])(program|pgm|mix|obs)/i, 'program'],
  [/\.(wav|flac|m4a|mp3|aac)$/i, 'audio'],
];

export function guessRole(file: string, only: boolean): SourceRole {
  const base = file.split('/').pop() ?? file;
  for (const [re, role] of GUESS) if (re.test(base)) return role;
  return only ? 'main' : 'other';
}

export function takeSources(t: Pick<Take, 'videos' | 'sources'>): Source[] {
  if (t.sources?.length) return t.sources;
  return t.videos.map((file) => ({ file, role: guessRole(file, t.videos.length === 1) }));
}

export const ROLE_LABEL: Record<SourceRole, string> = {
  main: 'Main', cam: 'Camera', screen: 'Screen', program: 'Program', audio: 'Audio', other: 'Source',
};

export function resolution(s: Source): string {
  if (!s.width || !s.height) return '';
  const h = Math.min(s.width, s.height);
  return h >= 2160 ? '4K' : h >= 1440 ? '1440p' : h >= 1080 ? '1080p' : h >= 720 ? '720p' : `${h}p`;
}

export function pictureDelay(s: Source): string {
  if (!s.video_delay_ms) return '';
  const sign = s.video_delay_ms > 0 ? '+' : '';
  return `picture ${sign}${s.video_delay_ms.toFixed(0)} ms (${s.video_delay_source ?? 'none'})`;
}
