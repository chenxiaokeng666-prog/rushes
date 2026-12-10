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
  page.once('dialog', (d) => d.accept());
  await page.getByRole('button', { name: 'Run', exact: true }).click();
  expect((await req).postDataJSON()).toEqual({ profile: 'talking-head', signoff: true });
  await expect(page.getByText('Live', { exact: true })).toBeVisible();
  // The mock replays the recorded run: a picture stage starts and reports its device and frames.
  await expect(page.getByLabel(/^(matte|skin|bokeh|render): running$/)).toBeVisible({ timeout: 30_000 });
  await expect(page.getByTestId('live-speed')).not.toHaveText('–');
  await expect(page.getByTestId('stage-left')).not.toHaveText('–');
  await expect(page.getByTestId('run-left')).not.toHaveText('–');
  await expect(page.getByLabel('Live frame').locator('img').first()).toBeVisible();
  await page.getByRole('button', { name: 'Pause' }).click();
  await expect(page.getByText('Paused', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Resume' }).click();
  await expect(page.getByText('Live', { exact: true })).toBeVisible();
  let keyPrompt = '';
  page.once('dialog', async (d) => {
    keyPrompt = d.message();
    await d.dismiss();
  });
  await page.keyboard.press('P');
  expect(keyPrompt).toContain('Pause this run?');
  await expect(page.getByText('Live', { exact: true })).toBeVisible();
  let cancelPrompt = '';
  page.once('dialog', async (d) => {
    cancelPrompt = d.message();
    await d.accept();
  });
  await page.getByRole('button', { name: 'Cancel' }).click();
  expect(cancelPrompt).toContain('Cancel the run for sample-take?');
  await expect(page.getByRole('button', { name: 'Run', exact: true })).toBeVisible({ timeout: 10_000 });
});

test('agent panel: deciding between, and pick this instead', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/run');
  await waitIdle(page);
  page.once('dialog', (d) => d.accept());
  await page.getByRole('button', { name: 'Run', exact: true }).click();
  const deciding = page.getByRole('region', { name: 'Deciding between' });
  await expect(deciding).toBeVisible({ timeout: 20_000 });
  await deciding.getByRole('button', { name: 'Pick this instead' }).first().click();
  await expect(page.locator('[data-sonner-toast]').filter({ hasText: 'Asked the agent to use' })).toBeVisible();
  page.once('dialog', (d) => d.accept());
  await page.getByRole('button', { name: 'Cancel' }).click();
});

// Here, not in review.spec: every test that starts a run lives in this file, so they never race for the folder.
test('look sliders render a draft (polled, no events) and switch the player to it', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/review');
  await waitIdle(page);
  await page.getByRole('button', { name: 'Look', exact: true }).click();
  await page.getByRole('button', { name: /Preview draft/ }).click();
  await expect(page.locator('[data-sonner-toast]').filter({ hasText: 'Draft ready' })).toBeVisible({ timeout: 15_000 });
  await expect(page.getByRole('tab', { name: /Draft/ })).toHaveAttribute('aria-selected', 'true');
});

// GUI2: #22 live scrub and the SCHED lane view (the mock adds lane / waits_on and keeps every live frame: MOCK-ONLY).
test('live scrub: scrub back through rendered frames, then go live; lanes show what runs where and what waits', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/run');
  await waitIdle(page);
  page.once('dialog', (d) => d.accept());
  await page.getByRole('button', { name: 'Run', exact: true }).click();
  const lanes = page.getByRole('region', { name: 'Machine lanes' });
  await expect(lanes).toBeVisible({ timeout: 20_000 });
  await expect(lanes.getByLabel('Lane local CPU')).toBeVisible();
  await expect(lanes.getByLabel('Lane 5080 worker')).toBeVisible();
  await expect(lanes).toContainText('waits for');
  const slider = page.getByRole('slider', { name: /^Scrub rendered (matte|skin|bokeh|render) frames$/ });
  await expect(slider).toBeVisible({ timeout: 30_000 });
  await expect.poll(() => slider.locator('i.tick').count(), { timeout: 20_000 }).toBeGreaterThan(1);
  await page.getByRole('button', { name: 'Pause' }).click();
  await expect(page.getByText('Paused', { exact: true })).toBeVisible();
  // Lanes hold while paused: a stage runs on one of them.
  await expect(lanes.locator('.run').first()).toBeVisible();

  // Touch first: 44 px targets.
  const edge = page.getByRole('button', { name: 'Live edge' });
  await expect(edge).toHaveAttribute('aria-pressed', 'true');
  expect((await edge.boundingBox())!.height).toBeGreaterThanOrEqual(44);
  const box = (await slider.boundingBox())!;
  expect(box.height).toBeGreaterThanOrEqual(44);

  // Drag to the start: the frame pins to the earliest rendered frame.
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + 2, box.y + box.height / 2, { steps: 4 });
  await page.mouse.up();
  const frame = page.getByLabel('Live frame');
  await expect(frame).toContainText('rendered frame');
  const goLive = page.getByRole('button', { name: 'Go live' });
  await expect(goLive).toHaveAttribute('aria-pressed', 'false');
  const t0 = await slider.getAttribute('aria-valuenow');
  await slider.press('ArrowRight');
  await expect(slider).not.toHaveAttribute('aria-valuenow', t0 ?? '');
  await goLive.click();
  await expect(page.getByRole('button', { name: 'Live edge' })).toHaveAttribute('aria-pressed', 'true');
  await expect(frame).not.toContainText('rendered frame');

  // The scrub and the lanes never sit on the timeline.
  const tl = (await page.locator('.tl.panel').first().boundingBox())!;
  for (const b of [await slider.boundingBox(), await lanes.boundingBox()]) expect(b!.y + b!.height).toBeLessThanOrEqual(tl.y + 1);
  await page.getByRole('button', { name: 'Resume' }).click();
  page.once('dialog', (d) => d.accept());
  await page.getByRole('button', { name: 'Cancel' }).click();
  await expect(page.getByRole('button', { name: 'Run', exact: true })).toBeVisible({ timeout: 10_000 });
});
