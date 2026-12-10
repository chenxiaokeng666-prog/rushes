import { expect, test, type Page } from '@playwright/test';
import { resetFeedback } from './util';

// #20 Arrange: drag a graphic to a place and the camera to the other bottom corner; each becomes a feedback change
// (graphic `place`, camera `params.corner` - MOCK-ONLY until serve has camoverlay.corner). The mock's pack carries
// one lower third and one camera overlay (FIXTURE-ONLY, see mock/server.mjs arrangeFixture).
const LT = 'graphic:lower-third:4a7c19e2b0';
const CAM = 'overlay:camoverlay:9b3e2d7a41';


test.afterEach(async ({ page }) => resetFeedback(page));
async function open(page: Page) {
  await page.goto('#/take/sample-take/talking-head/review');
  await expect(page.getByRole('region', { name: 'Decisions' }).locator('li.dec').first()).toBeVisible();
  await page.getByRole('button', { name: 'Arrange', exact: true }).click();
}

async function saved(page: Page) {
  const req = page.waitForRequest((r) => r.method() === 'POST' && /\/feedback\?/.test(r.url()));
  await page.getByRole('button', { name: /^Save feedback/ }).click();
  const body = (await req).postDataJSON() as { decisions: { id: string; action: string; place?: string; params?: Record<string, unknown> }[] };
  await expect(page.locator('[data-sonner-toast]').filter({ hasText: 'Feedback saved' })).toBeVisible();
  return body.decisions;
}

test('drag the lower third to the top right; it snaps and is saved as place', async ({ page }) => {
  await open(page);
  const move = page.getByRole('button', { name: /^Place lower-third: bottom left/ });
  const stage = await page.locator('.stage').boundingBox();
  const b = (await move.boundingBox())!;
  await page.mouse.move(b.x + b.width / 2, b.y + b.height / 2);
  await page.mouse.down();
  await page.mouse.move(stage!.x + stage!.width * 0.7, stage!.y + stage!.height * 0.2, { steps: 8 });
  await expect(page.locator('.slot.hit')).toHaveCount(1); // where it will land, while dragging
  await page.mouse.up();
  await expect(page.getByRole('button', { name: /^Place lower-third: top right/ })).toBeVisible();
  await expect(page.getByText('lower-third to top right')).toBeVisible();
  const d = await saved(page);
  expect(d.find((x) => x.id === LT)).toMatchObject({ action: 'change', place: 'top-right' });
});

test('arrow keys move the camera to the other corner; moving it back drops the change', async ({ page }) => {
  await open(page);
  const cam = page.getByRole('button', { name: /^Place camera: bottom right/ });
  await cam.focus();
  await page.keyboard.press('ArrowLeft');
  await expect(page.getByRole('button', { name: /^Place camera: bottom left/ })).toBeFocused();
  await expect(page.getByText('camera to bottom left')).toBeVisible();
  await page.keyboard.press('ArrowRight');
  await expect(page.getByText('camera to bottom left')).toHaveCount(0);
  await page.keyboard.press('ArrowLeft');
  const d = await saved(page);
  expect(d.find((x) => x.id === CAM)).toMatchObject({ action: 'change', params: { corner: 'bottom-left' } });
});

test.describe('iPad', () => {
  test.use({ viewport: { width: 1180, height: 820 }, hasTouch: true, isMobile: true });

  test('a finger drags the camera across and a pinch resizes it', async ({ page }) => {
    await open(page);
    const cam = page.getByRole('button', { name: /^Place camera: bottom right/ });
    const b = (await cam.boundingBox())!;
    const stage = (await page.locator('.stage').boundingBox())!;
    const cdp = await page.context().newCDPSession(page);
    const touch = (type: 'touchStart' | 'touchMove' | 'touchEnd', pts: { x: number; y: number }[]) =>
      cdp.send('Input.dispatchTouchEvent', { type, touchPoints: pts.map((p, i) => ({ ...p, id: i })) });
    const cx = b.x + b.width / 2;
    const cy = b.y + b.height / 2;
    await touch('touchStart', [{ x: cx, y: cy }]);
    for (let k = 1; k <= 8; k++) await touch('touchMove', [{ x: cx - (cx - stage.x - stage.width * 0.15) * (k / 8), y: cy }]);
    await touch('touchEnd', []);
    await expect(page.getByRole('button', { name: /^Place camera: bottom left/ })).toBeVisible();
    // pinch out on the camera: two fingers apart, it grows
    const c2 = (await page.getByRole('button', { name: /^Place camera:/ }).boundingBox())!;
    const mx = c2.x + c2.width / 2;
    const my = c2.y + c2.height / 2;
    const w0 = c2.width;
    await touch('touchStart', [{ x: mx - 20, y: my }]);
    await touch('touchStart', [{ x: mx - 20, y: my }, { x: mx + 20, y: my }]);
    for (let k = 1; k <= 6; k++) await touch('touchMove', [{ x: mx - 20 - 6 * k, y: my }, { x: mx + 20 + 6 * k, y: my }]);
    await touch('touchEnd', []);
    await expect.poll(async () => (await page.getByRole('button', { name: /^Place camera:/ }).boundingBox())!.width).toBeGreaterThan(w0 * 1.2);
    await expect(page.getByText(/camera to bottom left, size \d+%/)).toBeVisible();
  });
});
