import { describe, expect, it } from 'vitest';
import { Client } from '../../src/lib/api';
import { fileUrl, grouped, groupOf, loadOutputs, shareLink } from '../../src/lib/outputs';

const c = new Client({ base: 'http://127.0.0.1:9/?t=tok' });

describe('outputs', () => {
  it('groups out/ files and orders numbered ones naturally', () => {
    expect(groupOf('out/master.mp4')).toBe('video');
    expect(groupOf('out/short_2.mp4')).toBe('shorts');
    expect(groupOf('out/thumbnail_10.jpg')).toBe('thumbnails');
    expect(groupOf('out/meta.json')).toBe('words');
    expect(groupOf('out/captions.vtt')).toBe('captions');
    expect(groupOf('out/contact.jpg')).toBe('checks');
    expect(groupOf('out/timeline.edl')).toBe('edit');
    expect(groupOf('out/master.json')).toBe('other');
    const g = grouped(['out/thumbnail_10.jpg', 'out/thumbnail_2.jpg'].map((path) => ({ path, size: 1, mtime: 1, kind: 'image' as const })));
    expect(g.thumbnails!.map((f) => f.path)).toEqual(['out/thumbnail_2.jpg', 'out/thumbnail_10.jpg']);
  });

  it('serves media through preview, text through the file endpoint, and shares links without the token', () => {
    expect(fileUrl(c, 'a', 'p', 'out/thumbnail_1.jpg')).toContain('/media/a/p/preview/out/thumbnail_1.jpg');
    expect(fileUrl(c, 'a', 'p', 'out/captions.srt', true)).toContain('/media/a/p/file/captions.srt');
    expect(fileUrl(c, 'a', 'p', 'out/captions.srt', true)).toContain('download=1');
    const link = shareLink(fileUrl(c, 'a', 'p', 'out/master.mp4'));
    expect(link).not.toContain('t=tok');
  });

  it('uses the listing when serve has it', async () => {
    const files = [{ path: 'out/master.mp4', size: 10, mtime: 1, kind: 'video' }];
    const cl = new Client({ base: 'http://x/?t=k', fetch: async () => new Response(JSON.stringify({ ok: true, data: { take: 'a', profile: 'p', running: true, files } }), { status: 200 }) });
    const l = await loadOutputs(cl, 'a', 'p');
    expect(l).toMatchObject({ listed: true, text: true, running: true });
    expect(l.files).toHaveLength(1);
  });

  it('probes known media by name when serve cannot list out/ (404)', async () => {
    const cl = new Client({ base: 'http://x/?t=k', fetch: async () => new Response(JSON.stringify({ ok: false, error: { kind: 'usage', message: 'not found' } }), { status: 404 }) });
    const have = new Set(['/media/a/p/master', '/media/a/p/preview/out/thumbnail_1.jpg']);
    const l = await loadOutputs(cl, 'a', 'p', async (u) => {
      const p = new URL(u).pathname;
      return have.has(p) ? new Response('x', { status: 206, headers: { 'Content-Range': 'bytes 0-0/1234' } }) : new Response('', { status: 404 });
    });
    expect(l.listed).toBe(false);
    expect(l.text).toBe(false);
    expect(l.files.map((f) => [f.path, f.size])).toEqual([['out/master.mp4', 1234], ['out/thumbnail_1.jpg', 1234]]);
  });
});
