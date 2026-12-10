import { describe, expect, it } from 'vitest';
import { ApiError, Client } from '../../src/lib/api';

function recorder(status = 200, payload: unknown = { rushes_json: 1, ok: true, data: { ok: 1 } }) {
  const calls: { url: string; init: RequestInit }[] = [];
  const fetch = async (url: RequestInfo | URL, init?: RequestInit) => {
    calls.push({ url: String(url), init: init ?? {} });
    return new Response(JSON.stringify(payload), { status, headers: { 'Content-Type': 'application/json' } });
  };
  return { calls, fetch: fetch as typeof globalThis.fetch };
}

describe('serve client', () => {
  it('sends every POST as JSON, even without a body (serve answers 415 otherwise)', async () => {
    const r = recorder();
    const c = new Client({ base: 'http://10.0.0.5:8765/ui/', fetch: r.fetch });
    await c.control('abc', 'pause');
    const h = r.calls[0].init.headers as Record<string, string>;
    expect(h['Content-Type']).toBe('application/json');
    expect(r.calls[0].init.body).toBe('{}');
    expect(r.calls[0].url).toBe('http://10.0.0.5:8765/ui/api/runs/abc/pause');
    await c.control('abc', 'cancel');
    expect(r.calls[1].init.body).toBe('{}');
    expect(r.calls[1].url).toBe('http://10.0.0.5:8765/ui/api/runs/abc/cancel');
  });
  it('works on the cookie alone after the ?t= redirect: no token, no Authorization, no t on media', async () => {
    const r = recorder();
    const c = new Client({ base: 'http://10.0.0.5:8765/', fetch: r.fetch });
    expect(c.token).toBeNull();
    await c.takes();
    expect((r.calls[0].init.headers as Record<string, string>).Authorization).toBeUndefined();
    expect(r.calls[0].init.credentials).toBe('same-origin');
    expect(c.media('t', 'p', 'master')).toBe('http://10.0.0.5:8765/media/t/p/master');
  });
  it('carries a token from the URL as Bearer and t=', async () => {
    const r = recorder();
    const c = new Client({ base: 'http://127.0.0.1:8765/?t=abc', fetch: r.fetch });
    await c.takes();
    expect((r.calls[0].init.headers as Record<string, string>).Authorization).toBe('Bearer abc');
    expect(c.media('t', 'p', 'draft')).toContain('t=abc');
  });
  it('flags 501 as not yet available', async () => {
    const r = recorder(501, { rushes_json: 1, ok: false, data: null, error: { kind: 'usage', message: 'R3', fix: '' } });
    const c = new Client({ base: 'http://127.0.0.1:8765/', fetch: r.fetch });
    const e = await c.feedback('t', 'p').catch((x) => x);
    expect(e).toBeInstanceOf(ApiError);
    expect((e as ApiError).notYet).toBe(true);
  });
});

describe('autonomy dial', () => {
  it('maps to the run body: hands-off no_signoff, hands-on signoff, never a gate key in set', async () => {
    const { runRequestFor } = await import('../../src/lib/autonomy.svelte');
    expect(runRequestFor('p', 'hands-off')).toEqual({ profile: 'p', no_signoff: true });
    expect(runRequestFor('p', 'guided')).toEqual({ profile: 'p' });
    expect(runRequestFor('p', 'hands-on')).toEqual({ profile: 'p', signoff: true });
    expect(runRequestFor('p', 'hands-on', false)).toEqual({ profile: 'p' }); // serve without capabilities.signoff
  });
});
