import { expect, test } from '@playwright/test';

test('take list shows single and multi-file takes', async ({ page }) => {
  await page.goto('');
  await expect(page.getByRole('heading', { name: 'Takes' })).toBeVisible();
  const sample = page.locator('[data-take="sample-take"]');
  await expect(sample).toContainText(/Finished|Running/); // run.spec may be running it in the other worker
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
