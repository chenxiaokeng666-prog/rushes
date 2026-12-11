import { expect, test } from '@playwright/test';

// On the second mock (its own fixture state), so starting a run here never shows up in the other workers' views.
// It also has no outputs listing nor file endpoint, like today's serve (GUI2 asks A1, A4).

test('a run stopped by a restart says so plainly and resumes; while it runs, the take leads with it (#16, #18)', async ({ page }) => {
  await page.goto('#/take/sample-take/screen-tutorial/run');
  const notice = page.getByRole('status').filter({ hasText: 'before it finished' });
  await expect(notice).toContainText('Stopped at matte');
  await expect(notice).toContainText('when Rushes is restarted');
  await expect(notice).toContainText('9 finished stages are kept');
  await notice.getByRole('button', { name: 'Resume from matte' }).click();
  await expect(notice).toBeHidden();
  await expect(page.getByRole('button', { name: 'Cancel' })).toBeVisible();

  // Another profile's view of the same take points at the live run.
  await page.goto('#/take/sample-take/talking-head/review');
  const other = page.getByRole('status').filter({ hasText: 'A run is going on this take' });
  await expect(other).toContainText('screen-tutorial');
  await page.getByRole('button', { name: /^Run: talking-head/ }).click();
  await expect(page.getByRole('menuitem').first()).toContainText('screen-tutorial');
  await expect(page.getByRole('menuitem').first()).toContainText('Live');
  await page.keyboard.press('Escape');

  // The take list leads its card with the running run.
  await page.goto('');
  const card = page.locator('.card').filter({ hasText: 'sample-take' });
  await expect(card).toContainText('Running');
  await card.getByRole('button', { name: 'Watch progress: sample-take' }).click();
  await expect(page).toHaveURL(/#\/take\/sample-take\/screen-tutorial\/run/);
  page.once('dialog', (d) => d.accept());
  await page.getByRole('button', { name: 'Cancel' }).click();
  await expect(page.getByRole('button', { name: 'Run', exact: true })).toBeVisible();
});

test('outputs without the listing: probes media by name and names the text files it cannot send', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/outputs');
  const video = page.getByRole('region', { name: 'Videos' });
  await expect(video.locator('video')).toHaveAttribute('src', /\/master/);
  await expect(page.getByRole('region', { name: 'Thumbnails' }).getByRole('img')).toHaveCount(3);
  const folder = page.getByRole('region', { name: 'Files in the output folder' });
  await expect(folder).toContainText('sends images and videos only');
  await expect(folder).toContainText('captions.srt');
  await expect(folder).toContainText(/gates passed/);
  await expect(folder.getByRole('button', { name: 'Open the output folder' })).toBeVisible();
});
