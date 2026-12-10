import { expect, test } from '@playwright/test';

// Mock parity with serve's frame history: the listed frames are exactly the kept ones (each served), any other index
// is 404 (never wrapped onto a fixture still).
test('kept frames: each listed one is served, nothing else', async ({ request }) => {
  const h = { Authorization: 'Bearer e2e' };
  const r = await request.get('api/takes/sample-take/frames?profile=talking-head&stage=matte', { headers: h });
  const frames = ((await r.json()).data.frames ?? []) as { k: number }[];
  expect(frames.length).toBeGreaterThan(0);
  for (const f of frames) expect((await request.get(`media/sample-take/talking-head/live/matte/${f.k}.jpg`, { headers: h })).status()).toBe(200);
  const next = Math.max(...frames.map((f) => f.k)) + 1;
  for (const k of [next, 999999]) expect((await request.get(`media/sample-take/talking-head/live/matte/${k}.jpg`, { headers: h })).status()).toBe(404);
  expect((await request.get('media/sample-take/talking-head/live/matte/x.jpg', { headers: h })).status()).toBe(404);
});

