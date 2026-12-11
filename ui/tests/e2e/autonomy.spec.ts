import { expect, test } from '@playwright/test';

// The dial says what it does: Guided is resolved against the profile's review.signoff (mock: vlog pauses).
test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem('rushes.autonomy', 'guided'));
});

test('Guided with a profile that does not pause says it runs straight through, no stops lit', async ({ page }) => {
  await page.goto('#/take/obs-take/talking-head/run');
  await expect(page.getByRole('radio', { name: 'Guided' })).toHaveAttribute('aria-checked', 'true');
  await expect(page.getByTestId('autonomy-says')).toContainText("Your profile doesn't pause, so this runs straight through.");
  const stops = page.getByRole('list', { name: 'Sign-off stops for the next run' });
  await expect(stops.locator('li.lit')).toHaveCount(0);
  await expect(page.getByRole('link', { name: "What's this?" })).toHaveAttribute('href', /docs\/how-to\/sign-off\.md$/);
  await expect(page.getByRole('radiogroup', { name: 'Autonomy for the next run' })).toHaveAccessibleDescription(/doesn't pause/);
});

test('Guided with a profile that pauses names the stops; hands-off and hands-on change them', async ({ page }) => {
  await page.goto('#/take/sample-take/vlog/run');
  const says = page.getByTestId('autonomy-says');
  const lit = page.getByRole('list', { name: 'Sign-off stops for the next run' }).locator('li.lit');
  await expect(says).toContainText('Your profile pauses for cut, look and package.');
  await expect(lit).toHaveText(['cut', 'look', 'package']);
  await page.getByRole('radio', { name: 'Hands-off' }).click();
  await expect(says).toContainText('Never pauses');
  await expect(lit).toHaveCount(0);
  await page.getByRole('radio', { name: 'Hands-on' }).click();
  await expect(says).toContainText('Pauses for you to sign off cut, look and package');
  await expect(lit).toHaveCount(3);
});
