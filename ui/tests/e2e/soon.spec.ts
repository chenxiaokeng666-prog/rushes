import { expect, test } from '@playwright/test';

// A server without the R1/R3 capabilities: the controls say "coming soon" instead of failing.
test('feedback and drafts show as coming soon', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/review');
  await expect(page.getByText('Feedback: coming soon')).toBeVisible();
  await expect(page.getByRole('tab', { name: /Draft/ })).toContainText('soon');
  await page.getByRole('button', { name: 'Look', exact: true }).click();
  await expect(page.getByRole('button', { name: /Preview draft/ })).toContainText('soon');
});

// GUI2 graceful absence: a server without SCHED fields or frame history shows the Device card and no lanes; the live
// scrub still works from the frames this page saw arrive.
test('no SCHED fields: device card, no lanes; scrub from captured frames', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/run');
  await expect(page.getByLabel('Pipeline stages')).toBeVisible();
  await expect(page.getByText('Device', { exact: true })).toBeVisible();
  await expect(page.getByRole('slider', { name: /^Scrub rendered/ })).toHaveCount(0);
  await page.getByRole('button', { name: 'Run', exact: true }).click();
  await expect(page.getByLabel(/^(matte|skin|bokeh|render): running$/)).toBeVisible({ timeout: 30_000 });
  await expect(page.getByRole('region', { name: 'Machine lanes' })).toHaveCount(0);
  await expect(page.getByText('Device', { exact: true })).toBeVisible();
  await expect(page.getByRole('slider', { name: /^Scrub rendered (matte|skin|bokeh|render) frames$/ })).toBeVisible({ timeout: 30_000 });
  await page.getByRole('button', { name: 'Cancel' }).click().catch(() => {});
});
