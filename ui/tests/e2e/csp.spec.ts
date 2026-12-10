import { expect, test } from '@playwright/test';

// The mock sends serve's Content-Security-Policy header (rushes.serve.app.CSP): the built UI must run under it with
// no violation on any view, including the event socket, the video, blob pictures (before / after) and live frames.
test('the built UI runs under the serve CSP without a violation', async ({ page }) => {
  await page.addInitScript(() => {
    (window as unknown as { __csp: string[] }).__csp = [];
    document.addEventListener('securitypolicyviolation', (e) =>
      (window as unknown as { __csp: string[] }).__csp.push(`${e.violatedDirective} ${e.blockedURI}`),
    );
  });
  const res = await page.goto('#/');
  expect(res?.headers()['content-security-policy']).toContain("script-src 'self'");
  await expect(page.getByRole('heading', { name: /^Projects/ })).toBeVisible();
  await page.goto('#/take/sample-take/talking-head/run');
  await expect(page.getByLabel('Pipeline stages')).toBeVisible();
  await page.goto('#/take/sample-take/talking-head/review');
  await page.getByRole('tab', { name: 'Before / after' }).click();
  await page.getByLabel('Stage to compare').selectOption('render');
  await expect(page.getByRole('slider', { name: 'Before / after wipe' })).toBeVisible();
  expect(await page.evaluate(() => (window as unknown as { __csp: string[] }).__csp)).toEqual([]);
});
