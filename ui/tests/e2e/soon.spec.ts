import { expect, test } from '@playwright/test';

// A server without the R1/R3 capabilities: the controls say "coming soon" instead of failing.
test('feedback and drafts show as coming soon', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/review');
  await expect(page.getByText('Feedback: coming soon')).toBeVisible();
  await expect(page.getByRole('tab', { name: /Draft/ })).toContainText('soon');
  await page.getByRole('button', { name: 'Look', exact: true }).click();
  await expect(page.getByRole('button', { name: /Preview draft/ })).toContainText('soon');
});
