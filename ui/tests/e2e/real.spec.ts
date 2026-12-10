import { expect, test } from '@playwright/test';

// Against a real `rushes serve` (RUSHES_E2E_URL = the tokenised URL it printed) whose --root holds at least one take.
// RUSHES_E2E_TAKE / RUSHES_E2E_PROFILE name a take with a finished run for the review checks.
const take = process.env.RUSHES_E2E_TAKE;
const profile = process.env.RUSHES_E2E_PROFILE ?? 'talking-head';

test('take list and contract load from the real server', async ({ page }) => {
  await page.goto('');
  await expect(page.getByRole('heading', { name: /^Projects/ })).toBeVisible();
  await expect(page.locator('article[data-take]').first()).toBeVisible();
});

test('run view connects to the event stream', async ({ page }) => {
  test.skip(!take, 'RUSHES_E2E_TAKE not set');
  await page.goto(`#/take/${take}/${profile}/run`);
  await expect(page.getByText(/^(Idle|Live|Paused)$/)).toBeVisible();
  await expect(page.getByLabel('Pipeline stages').getByRole('button').first()).toBeVisible();
});

test('review lists decisions and the master seeks with HTTP 206', async ({ page }) => {
  test.skip(!take, 'RUSHES_E2E_TAKE not set');
  const ranges: number[] = [];
  page.on('response', (r) => r.url().includes('/media/') && ranges.push(r.status()));
  await page.goto(`#/take/${take}/${profile}/review`);
  const list = page.getByRole('region', { name: 'Decisions' });
  await expect(list.locator('li.dec').first()).toBeVisible();
  await list.locator('li.dec').nth(3).locator('button.body').click();
  await expect.poll(() => ranges.includes(206), { timeout: 10_000 }).toBe(true);
});
