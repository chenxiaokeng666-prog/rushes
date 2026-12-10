import { expect, test } from '@playwright/test';

// A serve root with no takes (mock --empty): the first-run home page.
test('first run: New project is reachable by keyboard alone', async ({ page }) => {
  await page.goto('');
  await expect(page.getByRole('heading', { name: 'Turn raw footage into a finished video' })).toBeVisible();
  for (let i = 0; i < 12; i++) {
    await page.keyboard.press('Tab');
    if ((await page.evaluate(() => document.activeElement?.textContent?.trim())) === 'New project') break;
  }
  const outline = await page.evaluate(() => getComputedStyle(document.activeElement!).outlineStyle);
  expect(outline).not.toBe('none');
  await page.keyboard.press('Enter');
  await expect(page.getByRole('heading', { name: 'Name your project' })).toBeVisible();
});

test('first run: how it works in three steps, New project, Try the example', async ({ page }) => {
  await page.goto('');
  await expect(page.getByRole('heading', { name: 'Turn raw footage into a finished video' })).toBeVisible();
  const steps = page.getByRole('list', { name: 'How it works' });
  await expect(steps.getByRole('listitem')).toHaveCount(3);
  await expect(steps).toContainText('Add footage');
  await expect(steps).toContainText('Pick a profile');
  await expect(steps).toContainText('Review and export');
  await expect(page.getByRole('link', { name: 'Documentation' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'New project' })).toBeVisible();

  await page.getByRole('button', { name: 'Try the example' }).click();
  await expect(page).toHaveURL(/#\/new\/sample-take$/);
  await expect(page.getByRole('heading', { name: 'Pick a profile' })).toBeVisible();
});
