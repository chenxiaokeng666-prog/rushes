import { expect, test, type Page } from '@playwright/test';

// The run view's preview box is a state machine; every state shows something useful in the same 16:9 box.
// obs-take never ran in the mock: its event stream is replaced here to play a run that is going or that failed.
const RUN = '20261210T090000-abcdef12';
const ev = (seq: number, o: Record<string, unknown>) => JSON.stringify({ schema: 'rushes.event/1', seq, t: 1796900000 + seq, run: RUN, stage: null, ...o });
const STAGES = ['ingest', 'analyze', 'transcribe', 'retakes', 'plan', 'cut', 'render'];

async function stream(page: Page, lines: string[]) {
  await page.routeWebSocket(/\/api\/events\/obs-take/, (ws) => {
    for (const l of lines) ws.send(l);
  });
}
const box = (page: Page) => page.locator('figure[data-mode]');

async function ratio(page: Page) {
  const b = await box(page).boundingBox();
  return b ? b.width / b.height : 0;
}

test('footage, no run yet: the take itself, its facts and Start run', async ({ page }) => {
  await page.goto('#/take/obs-take/talking-head/run');
  const f = box(page);
  await expect(f).toHaveAttribute('data-mode', 'source');
  await expect(f.getByRole('heading', { name: 'This take has not run yet' })).toBeVisible();
  await expect(f).toContainText('3840×2160');
  await expect(f).toContainText('30 fps');
  await expect(f.getByRole('button', { name: 'Start run' })).toBeVisible();
  expect(Math.abs((await ratio(page)) - 16 / 9)).toBeLessThan(0.03);
});

test('the sample take plays its own footage before a run (source media)', async ({ page }) => {
  await page.route('**/api/takes/sample-take/status*', (r) => r.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ rushes_json: 1, ok: false, data: null, error: { kind: 'usage', message: 'no run yet', fix: '' }, warnings: [] }) }));
  await page.routeWebSocket(/\/api\/events\/sample-take/, (ws) => ws.close({ code: 4404, reason: 'no run yet' }));
  await page.goto('#/take/sample-take/vlog/run');
  const f = box(page);
  await expect(f).toHaveAttribute('data-mode', 'source');
  await expect(f.locator('video')).toHaveAttribute('src', /media\/sample-take\/source\/take\.mp4/);
});

test('running, no frame yet: the stage checklist and the headline, not a spinner on black', async ({ page }) => {
  await stream(page, [
    ev(0, { type: 'run_start', stages: STAGES, take: 'obs-take', profile: 'talking-head', outdir: '.' }),
    ev(1, { type: 'start', stage: 'ingest', layer: 'source', index: 0, of: STAGES.length }),
    ev(2, { type: 'done', stage: 'ingest', secs: 2, cache: 'miss' }),
    ev(3, { type: 'start', stage: 'analyze', layer: 'source', index: 1, of: STAGES.length }),
  ]);
  await page.goto('#/take/obs-take/talking-head/run');
  const f = box(page);
  await expect(f).toHaveAttribute('data-mode', 'running');
  await expect(f.getByRole('heading', { name: 'Looking at the picture' })).toBeVisible();
  const list = f.getByRole('list', { name: 'Stages' });
  await expect(list).toContainText('ingest done');
  await expect(list).toContainText('analyze now');
  await expect(list).toContainText('transcribe next');
  expect(Math.abs((await ratio(page)) - 16 / 9)).toBeLessThan(0.03);
});

test('failed: the cause and the fix in plain words, and Retry', async ({ page }) => {
  await stream(page, [
    ev(0, { type: 'run_start', stages: STAGES, take: 'obs-take', profile: 'talking-head', outdir: '.' }),
    ev(1, { type: 'start', stage: 'ingest', layer: 'source', index: 0, of: STAGES.length }),
    ev(2, { type: 'error', stage: 'ingest', kind: 'missing_tool', message: 'ffprobe was not found', fix: 'install ffmpeg, then run again', secs: 0.1 }),
    ev(3, { type: 'run_end', ok: false, failed: 'ingest', secs: 0.2 }),
  ]);
  await page.goto('#/take/obs-take/talking-head/run');
  const f = box(page);
  await expect(f).toHaveAttribute('data-mode', 'failed');
  await expect(f.getByRole('heading', { name: 'Stopped at ingest' })).toBeVisible();
  await expect(f).toContainText('ffprobe was not found');
  await expect(f).toContainText('install ffmpeg, then run again');
  let started = false;
  await page.route('**/api/takes/obs-take/run', (r) => {
    started = true;
    return r.fulfill({ status: 202, contentType: 'application/json', body: JSON.stringify({ rushes_json: 1, ok: true, command: 'serve run', data: { run_id: 'y', state: 'running', take: 'obs-take', profile: 'talking-head' }, error: null, warnings: [] }) });
  });
  await f.getByRole('button', { name: 'Retry' }).click();
  await expect.poll(() => started).toBe(true);
});

test('finished: the master plays in the box', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/run');
  const f = box(page);
  await expect(f).toHaveAttribute('data-mode', /done|frame/);
  if ((await f.getAttribute('data-mode')) === 'done') await expect(f.locator('video')).toHaveAttribute('src', /media\/sample-take\/talking-head\/master/);
});

test('the waveform shows the take audio at once, labelled, and the mix once there is one', async ({ page }) => {
  await page.goto('#/take/obs-take/talking-head/review');
  await expect(page.getByTestId('wave-from')).toHaveText('source audio');
  await page.goto('#/take/sample-take/talking-head/review');
  await expect(page.locator('.wave svg path')).toBeVisible();
  await expect(page.getByTestId('wave-from')).toHaveText('mixed audio');
});

test('a take with no audio says so instead of waiting for a mix', async ({ page }) => {
  await page.route('**/api/takes/obs-take/data/peaks*', (r) => r.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ rushes_json: 1, ok: false, data: null, error: { kind: 'usage', message: 'no audio track', fix: 'add a file with sound to the take' }, warnings: [] }) }));
  await page.goto('#/take/obs-take/talking-head/review');
  await expect(page.getByText('no audio track', { exact: true })).toBeVisible();
});

test('no footage yet: where to add it, not an empty box', async ({ page }) => {
  const name = `empty-${Date.now().toString(36)}`;
  await page.request.post('api/takes', { headers: { Authorization: 'Bearer e2e', 'Content-Type': 'application/json' }, data: { name } });
  await page.goto(`#/take/${name}/talking-head/run`);
  const f = box(page);
  await expect(f).toHaveAttribute('data-mode', 'nofootage');
  await expect(f.getByRole('heading', { name: 'Add footage to start' })).toBeVisible();
  await f.getByRole('link', { name: 'Add footage' }).click();
  await expect(page).toHaveURL(new RegExp(`#/new/${name}$`));
});
