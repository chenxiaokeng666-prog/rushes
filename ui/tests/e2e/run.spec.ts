import { expect, test } from '@playwright/test';
import { waitIdle } from './util';

// First in the file: it reads the recorded run, before any test here starts a new one.
test('agent panel shows decisions with reasons from a recorded run (audit view)', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/run');
  const agent = page.getByRole('complementary', { name: 'Agent' });
  await expect(agent).toContainText('Keep the second attempt');
  await expect(agent).toContainText('not: First attempt (false start)');
  // serve's own shapes (events.py): decided with message / chosen / reason / decision_id, and a notice
  await expect(agent).toContainText('punch-in at 12.40 s');
  await expect(agent).toContainText('covers the jump cut at 12.40 s');
  await expect(agent).toContainText('move:5c1e0a9b2d');
  await expect(page.getByRole('region', { name: 'Notices' })).toContainText('no face track on piece 4');
  await expect(agent.getByRole('button', { name: 'Let the agent decide' })).toBeVisible();
});

test('after the run the agent waits for the review', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/review');
  await expect(page.getByTestId('agent-now')).toContainText('Waiting for your review');
});

test('run view follows a live run: stages, frame, device, pause and cancel', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/run');
  await expect(page.getByLabel('Pipeline stages')).toBeVisible();
  await waitIdle(page);
  // This mock serves capabilities.signoff: hands-on sends `signoff: true` and the server takes it.
  await page.getByRole('radio', { name: 'Hands-on' }).click();
  const req = page.waitForRequest((r) => r.method() === 'POST' && /\/api\/takes\/[^/]+\/run/.test(r.url()));
  await page.getByRole('button', { name: 'Run', exact: true }).click();
  expect((await req).postDataJSON()).toEqual({ profile: 'talking-head', signoff: true });
  await expect(page.getByText('Live', { exact: true })).toBeVisible();
  // The mock replays the recorded run: a picture stage starts and reports its device and frames.
  await expect(page.getByLabel(/^(matte|skin|bokeh|render): running$/)).toBeVisible({ timeout: 30_000 });
  await expect(page.getByLabel('Live frame').locator('img').first()).toBeVisible();
  await page.getByRole('button', { name: 'Pause' }).click();
  await expect(page.getByText('Paused', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Resume' }).click();
  await expect(page.getByText('Live', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Cancel' }).click();
  await expect(page.getByRole('button', { name: 'Run', exact: true })).toBeVisible({ timeout: 10_000 });
});

test('agent panel: deciding between, and pick this instead', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/run');
  await waitIdle(page);
  await page.getByRole('button', { name: 'Run', exact: true }).click();
  const deciding = page.getByRole('region', { name: 'Deciding between' });
  await expect(deciding).toBeVisible({ timeout: 20_000 });
  await deciding.getByRole('button', { name: 'Pick this instead' }).first().click();
  await expect(page.getByRole('status').filter({ hasText: 'Asked the agent to use' })).toBeVisible();
  await page.getByRole('button', { name: 'Cancel' }).click();
});

// Here, not in review.spec: every test that starts a run lives in this file, so they never race for the folder.
test('look sliders render a draft (polled, no events) and switch the player to it', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/review');
  await waitIdle(page);
  await page.getByRole('button', { name: 'Look', exact: true }).click();
  await page.getByRole('button', { name: /Preview draft/ }).click();
  await expect(page.getByRole('status').filter({ hasText: 'Draft ready' })).toBeVisible({ timeout: 15_000 });
  await expect(page.getByRole('tab', { name: /Draft/ })).toHaveAttribute('aria-selected', 'true');
});
