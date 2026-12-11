import { expect, test } from '@playwright/test';

test('take list shows single and multi-file takes', async ({ page }) => {
  await page.goto('');
  await expect(page.getByRole('heading', { name: /^Projects/ })).toBeVisible();
  const sample = page.locator('[data-take="sample-take"]');
  await expect(sample).toContainText(/Done|Running/); // run.spec may be running it in the other worker
  const obs = page.locator('[data-take="obs-take"]');
  await expect(obs).toContainText('3 files');
  await expect(obs.getByLabel('Sources')).toContainText('Camera');
  await expect(obs.getByLabel('Sources')).toContainText('Screen');
  await expect(obs.getByLabel('Sources')).toContainText('Program');
  await expect(obs.getByLabel('Sources')).toContainText('4K');
});

test('shortcut sheet opens with ? and closes with Escape', async ({ page }) => {
  await page.goto('');
  await page.keyboard.press('Shift+?');
  const sheet = page.getByRole('dialog', { name: 'Keyboard shortcuts' });
  await expect(sheet).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(sheet).toBeHidden();
});

test('the tokenised URL redirects to drop ?t= and the page runs on the per-port cookie', async ({ page, baseURL }) => {
  const r = await page.request.get(baseURL!, { maxRedirects: 0 });
  expect(r.status()).toBe(303);
  expect(r.headers()['location']).not.toContain('t=');
  expect(r.headers()['set-cookie']).toMatch(/^rushes_t_\d+=/);
  await page.goto('');
  expect(page.url()).not.toContain('t=');
  await expect(page.locator('article[data-take]').first()).toBeVisible();
  const bad = await page.request.post('api/takes/sample-take/run', { headers: { 'Content-Type': 'text/plain' }, data: '{}' });
  expect(bad.status()).toBe(415);
});

test('a take that never ran: the event stream is refused (4404) and the run view says so calmly', async ({ page }) => {
  await page.goto('#/take/obs-take/screen-tutorial/run');
  await expect(page.getByText('No run yet', { exact: true })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'This take has not run yet' })).toBeVisible();
  const src = page.getByLabel('Sources of this take');
  await expect(src).toContainText('Camera');
  await expect(src).toContainText('Screen');
  await expect(src).toContainText('Program');
});

test('bad deep links show an error instead of a fake run', async ({ page }) => {
  await page.goto('#/take/no-such-take/talking-head/run');
  await expect(page.getByRole('heading', { name: 'No take called no-such-take' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Back to all takes' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Run', exact: true })).toHaveCount(0);
  await expect(page.getByText('Reconnecting', { exact: true })).toHaveCount(0);
});

test('Run again asks before starting a replacement run', async ({ page }) => {
  await page.route('**/api/takes', (route) =>
    route.fulfill({
      contentType: 'application/json',
      body: JSON.stringify({
        rushes_json: 1,
        ok: true,
        data: [{ take: 'finished-take', path: 'finished-take', videos: ['take.mp4'], profiles: ['talking-head'], runs: [{ profile: 'talking-head', outdir: 'run', status: 'done', master: true, draft: false, running: null }] }],
      }),
    }),
  );
  await page.goto('');
  let prompt = '';
  page.once('dialog', async (d) => {
    prompt = d.message();
    await d.dismiss();
  });
  await page.getByRole('button', { name: 'More for finished-take' }).click();
  await page.getByRole('menuitem', { name: 'Run again' }).click();
  expect(prompt).toContain('Run finished-take again?');
});

test('completed take detail asks before starting another run', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/run');
  await expect(page.getByTitle('Connected to Rushes')).toHaveText('Idle');
  let prompt = '';
  page.once('dialog', async (d) => {
    prompt = d.message();
    await d.dismiss();
  });
  await page.getByRole('button', { name: 'Run', exact: true }).click();
  expect(prompt).toBe('Run sample-take again? A new full run may replace outputs for talking-head.');
});
