import { expect, test } from '@playwright/test';

test.beforeEach(async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/review');
  await expect(page.getByRole('region', { name: 'Decisions' }).locator('li.dec').first()).toBeVisible();
});

test('approve, reject, undo and note at the playhead, then save', async ({ page }) => {
  const list = page.getByRole('region', { name: 'Decisions' });
  const first = list.locator('li.dec').first();
  await first.getByRole('button', { name: /^Approve/ }).click();
  await expect(first.getByRole('button', { name: /^Approve/ })).toHaveAttribute('aria-pressed', 'true');
  await expect(list).toContainText('1 approved');
  const second = list.locator('li.dec').nth(1);
  await second.getByRole('button', { name: /^Reject/ }).click();
  await expect(list).toContainText('1 rejected');
  await page.getByRole('button', { name: /^Undo/ }).click();
  await expect(list).toContainText('0 rejected');
  await page.getByLabel('Note at the playhead').fill('Trim the breath here');
  await page.keyboard.press('Enter');
  await expect(page.getByText('Trim the breath here')).toBeVisible();
  await page.getByRole('button', { name: /^Save feedback/ }).click();
  await expect(page.locator('[data-sonner-toast]').filter({ hasText: 'Feedback saved' })).toBeVisible();
});

test('clicking a decision seeks the player and marks it current', async ({ page }) => {
  const item = page.getByRole('region', { name: 'Decisions' }).locator('li.dec').nth(4);
  await item.locator('button.body').click();
  await expect(item).toHaveAttribute('aria-current', 'true');
});

test('sign off the cut', async ({ page }) => {
  const cut = page.locator('[data-group="cut"]');
  await cut.click();
  await page.getByRole('dialog', { name: /Sign off Cut/ }).getByRole('button', { name: /^Sign (off|again)$/ }).click();
  await expect(cut).toHaveAttribute('data-state', 'signed');
});

test('before / after at the playhead', async ({ page }) => {
  await page.getByRole('tab', { name: 'Before / after' }).click();
  await page.getByLabel('Stage to compare').selectOption('bokeh');
  await expect(page.getByRole('slider', { name: 'Before / after wipe' })).toBeVisible();
  await expect(page.locator('.ba img').first()).toBeVisible();
});

test('direction box proposes an edit before it is applied', async ({ page }) => {
  await page.getByLabel('Direction for the agent').fill('Tighter cut in the intro');
  await page.getByRole('button', { name: 'Propose' }).click();
  await expect(page.getByText('direction: Tighter cut in the intro')).toBeVisible();
});

test('before / after without the stage pictures shows the server reason, the fix, and the master instead', async ({ page }) => {
  await page.getByRole('tab', { name: 'Before / after' }).click();
  await page.getByLabel('Stage to compare').selectOption('skin');
  const why = page.getByRole('status').filter({ hasText: 'are removed once the master passes' });
  await expect(why).toBeVisible();
  await expect(why).toContainText('render.keep_mezzanine=true');
  await why.getByRole('button', { name: 'Compare with the master instead' }).click();
  await expect(page.getByLabel('Stage to compare')).toHaveValue('render');
  await expect(page.getByRole('slider', { name: 'Before / after wipe' })).toBeVisible();
});
