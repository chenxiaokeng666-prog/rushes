import { expect, test } from '@playwright/test';

// A server without the R1/R3 capabilities: the controls say "coming soon" instead of failing.
test('feedback and drafts show as coming soon', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/review');
  await expect(page.getByText('Feedback: coming soon')).toBeVisible();
  await expect(page.getByRole('tab', { name: /Draft/ })).toContainText('soon');
  await page.getByRole('button', { name: 'Look', exact: true }).click();
  await expect(page.getByRole('button', { name: /Preview draft/ })).toContainText('soon');
});

test('without capabilities.signoff, Hands-on is off: a tap explains, and the run goes as guided', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/run');
  const on = page.getByRole('radio', { name: 'Hands-on' });
  await expect(on).toHaveAttribute('aria-disabled', 'true');
  await on.click({ force: true }); // aria-disabled: Playwright would wait; a real tap reaches it
  await expect(page.getByText(/Hands-on needs a newer serve/)).toBeVisible();
  await expect(page.getByRole('radio', { name: 'Guided' })).toHaveAttribute('aria-checked', 'true');
  await page.evaluate(() => localStorage.setItem('rushes.autonomy', 'hands-on')); // chosen on a newer serve earlier
  await page.reload();
  await expect(page.getByRole('radio', { name: 'Guided' })).toHaveAttribute('aria-checked', 'true');
  const req = page.waitForRequest((r) => r.method() === 'POST' && /\/api\/takes\/[^/]+\/run/.test(r.url()));
  await page.getByRole('button', { name: 'Run', exact: true }).click();
  expect((await req).postDataJSON()).toEqual({ profile: 'talking-head' });
  await page.getByRole('button', { name: 'Cancel' }).click();
});

test('the run body is strict: an unknown key, or signoff on a serve without it, is a 400', async ({ request }) => {
  const r = await request.post('api/takes/sample-take/run?t=e2e', { data: { profile: 'talking-head', signoff: true } });
  expect(r.status()).toBe(400);
  expect((await r.json()).error.message).toContain('unknown key signoff');
  const r2 = await request.post('api/takes/sample-take/run?t=e2e', { data: { profile: 'talking-head', colour: 'red' } });
  expect(r2.status()).toBe(400);
});
