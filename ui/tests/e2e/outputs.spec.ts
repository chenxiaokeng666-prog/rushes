import { expect, test } from '@playwright/test';

// #29: everything the run made, in one place (mock with the outputs listing and file endpoint: GUI2 asks A1, A4).
test('outputs: master, Shorts, thumbnails, title and captions, each with download, open and copy link', async ({ page, context }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await page.goto('#/take/sample-take/talking-head/outputs');
  await expect(page.getByRole('tab', { name: /Outputs/ })).toHaveAttribute('aria-selected', 'true');
  const video = page.getByRole('region', { name: 'Videos' });
  await expect(video.getByRole('tab', { name: 'Master' })).toHaveAttribute('aria-selected', 'true');
  await expect(video.locator('video')).toHaveAttribute('src', /\/media\/sample-take\/talking-head\/master/);
  await video.getByRole('tab', { name: 'Short 1' }).click();
  await expect(video.locator('video')).toHaveAttribute('src', /preview\/out\/short_1\.mp4/);

  const thumbs = page.getByRole('region', { name: 'Thumbnails' });
  await expect(thumbs.getByRole('img')).toHaveCount(3);
  await expect(thumbs).toContainText('fails contrast');

  const words = page.getByRole('region', { name: 'Title, description, tags' });
  await expect(words.getByRole('heading', { name: 'Welcome to the sample take' })).toBeVisible();
  await expect(words).toContainText('talking head');

  const caps = page.getByRole('region', { name: 'Captions' });
  await expect(caps).toContainText('Welcome to this short sample');
  const dl = caps.getByRole('link', { name: 'Download captions.srt' });
  await expect(dl).toHaveAttribute('download', 'captions.srt');
  const href = (await dl.getAttribute('href'))!;
  expect(href).toContain('/file/captions.srt');
  const r = await page.request.get(href);
  expect(r.status()).toBe(200);
  expect(r.headers()['content-disposition']).toContain('captions.srt');

  await caps.getByRole('button', { name: 'Copy the link to captions.vtt' }).click();
  const link = await page.evaluate(() => navigator.clipboard.readText());
  expect(link).toContain('/file/captions.vtt');
  expect(link).not.toMatch(/[?&]t=/);

  await expect(page.getByRole('region', { name: 'Checks' })).toContainText(/\d+ of \d+ gates passed/);
  await expect(page.getByRole('region', { name: 'Edit' })).toContainText('timeline.edl');
  await page.keyboard.press('1');
  await expect(page.getByRole('tab', { name: /Progress/ })).toHaveAttribute('aria-selected', 'true');
  await page.keyboard.press('3');
  await expect(page.getByRole('tab', { name: /Outputs/ })).toHaveAttribute('aria-selected', 'true');
});

test('run switcher: every run of the take with its profile, status and time, newest first (#16)', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/run');
  await page.getByRole('button', { name: /^Run: talking-head/ }).click();
  const list = page.getByRole('listbox', { name: 'Runs of this take' });
  const opts = list.getByRole('option');
  await expect(opts).toHaveCount(2);
  await expect(opts.nth(0)).toContainText('talking-head');
  await expect(opts.nth(0)).toHaveAttribute('aria-selected', 'true');
  await expect(opts.nth(1)).toContainText('screen-tutorial');
  await expect(opts.nth(1)).toContainText(/Stopped · .*ago/);
  await page.keyboard.press('Escape');
  await expect(list).toBeHidden();
});
