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
