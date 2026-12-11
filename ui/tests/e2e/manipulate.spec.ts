import { expect, test, type CDPSession, type Page } from '@playwright/test';
import { resetFeedback } from './util';

// #20 direct manipulation (GUI3): the camera to any corner (camoverlay.corner, the mock runs with --cam-corner), the
// captions band (captions.position, feedback `profile`), a punch-in's crop (a move: change with params centre /
// scale), the preview's own pinch zoom, and "Apply and re-run from <stage>". Touch through CDP (iPad), the mouse and
// the keyboard. The mock's pack carries one lower third, one camera overlay and one punch-in at 8.6-12.4 s
// (FIXTURE-ONLY, mock/server.mjs arrangeFixture).
const CAM = 'overlay:camoverlay:9b3e2d7a41';
const MOVE = 'move:5d1e7c3a90';

test.afterEach(async ({ page }) => resetFeedback(page));

type Pt = { x: number; y: number };
async function touches(page: Page) {
  const cdp: CDPSession = await page.context().newCDPSession(page);
  return (type: 'touchStart' | 'touchMove' | 'touchEnd', pts: Pt[]) =>
    cdp.send('Input.dispatchTouchEvent', { type, touchPoints: pts.map((p, i) => ({ ...p, id: i })) });
}

async function open(page: Page, at?: number) {
  await page.goto('#/take/sample-take/talking-head/review');
  await expect(page.getByRole('region', { name: 'Decisions' }).locator('li.dec').first()).toBeVisible();
  if (at !== undefined) {
    // seek: the move's row in the decision list
    await page.locator(`li.dec[data-id="${MOVE}"] button.body`).click();
  }
  await page.getByRole('button', { name: 'Arrange', exact: true }).click();
}

async function savedBody(page: Page) {
  const req = page.waitForRequest((r) => r.method() === 'POST' && /\/feedback\?/.test(r.url()));
  await page.getByRole('button', { name: /^Save feedback/ }).click();
  const body = (await req).postDataJSON() as { decisions: { id: string; action: string; params?: Record<string, unknown> }[]; profile?: Record<string, unknown> };
  await expect(page.locator('[data-sonner-toast]').filter({ hasText: 'Feedback saved' })).toBeVisible();
  return body;
}

test('the camera snaps to a top corner when dragged up (four corners)', async ({ page }) => {
  await open(page);
  const cam = page.getByRole('button', { name: /^Place camera: bottom right/ });
  const b = (await cam.boundingBox())!;
  const stage = (await page.locator('.stage').boundingBox())!;
  await page.mouse.move(b.x + b.width / 2, b.y + b.height / 2);
  await page.mouse.down();
  await page.mouse.move(stage.x + stage.width * 0.2, stage.y + stage.height * 0.2, { steps: 10 });
  await expect(page.locator('.slot')).toHaveCount(4); // every corner it can land in
  await page.mouse.up();
  await expect(page.getByRole('button', { name: /^Place camera: top left/ })).toBeVisible();
  await expect(page.locator('.srcchip')).toHaveClass(/right/); // the master chip makes way for the camera
  await page.getByRole('button', { name: /^Place camera: top left/ }).focus();
  await page.keyboard.press('ArrowRight');
  await expect(page.getByRole('button', { name: /^Place camera: top right/ })).toBeFocused();
  const body = await savedBody(page);
  expect(body.decisions.find((d) => d.id === CAM)).toMatchObject({ action: 'change', params: { corner: 'top-right' } });
  await expect(page.getByRole('button', { name: 'Apply and re-run from camoverlay' })).toBeVisible();
});

test('drag the captions band up; arrow keys nudge it; it is saved as captions.position', async ({ page }) => {
  await open(page);
  const band = page.getByRole('button', { name: /^Captions baseline: 91\.5%/ });
  const b = (await band.boundingBox())!;
  const stage = (await page.locator('.stage').boundingBox())!;
  await page.mouse.move(b.x + b.width / 2, b.y + b.height / 2);
  await page.mouse.down();
  await page.mouse.move(b.x + b.width / 2, b.y + b.height / 2 - stage.height * 0.2, { steps: 8 });
  await page.mouse.up();
  const moved = page.getByRole('button', { name: /^Captions baseline: 7\d(\.\d)?%/ });
  await expect(moved).toBeVisible();
  // at that height it crosses the camera (bottom right, 60%-97.5%): the band says so
  await expect(moved).toHaveAttribute('aria-label', /, crosses the (lower-third and the )?camera;/);
  await expect(page.locator('.band .crossing')).toContainText('camera');
  await moved.focus();
  await page.keyboard.press('ArrowDown');
  const label = (await page.getByRole('button', { name: /^Captions baseline:/ }).getAttribute('aria-label'))!;
  const v = Number(/([\d.]+)%/.exec(label)![1]) / 100;
  await expect(page.getByText(/captions baseline to 7\d/)).toBeVisible();
  const body = await savedBody(page);
  expect(body.profile?.['captions.position']).toBeCloseTo(v, 3);
  await expect(page.getByRole('button', { name: 'Apply and re-run from captions' })).toBeVisible();
});

test('the keyboard frames the punch-in and Apply re-runs from moves', async ({ page }) => {
  await open(page, 9);
  const grab = page.getByRole('button', { name: /^Frame the punch-in at/ });
  await expect(grab).toBeVisible();
  await grab.focus();
  await page.keyboard.press('ArrowLeft');
  await page.keyboard.press('+');
  await expect(grab).toHaveAttribute('aria-label', /1\.24x at 49%, 42%/);
  const body = await savedBody(page);
  const d = body.decisions.find((x) => x.id === MOVE)!;
  expect(d).toMatchObject({ action: 'change' });
  expect((d.params!.centre as number[])[0]).toBeCloseTo(0.49, 3);
  expect(d.params!.scale as number).toBeCloseTo(1.239, 2);
  // the run itself is answered here: a real mock run would replace the recorded run other specs read
  await page.route(/\/api\/takes\/sample-take\/run\b/, (route) =>
    route.fulfill({ status: 202, contentType: 'application/json', body: JSON.stringify({ rushes_json: 1, command: 'serve run', ok: true, data: { run_id: 'r-e2e', state: 'running', pid: 1 }, error: null, warnings: [] }) }),
  );
  const run = page.waitForRequest((r) => r.method() === 'POST' && /\/run\b/.test(r.url()));
  // another spec may have a mock run live on this take (apply answers 409 then, as serve does): wait it out
  await expect
    .poll(async () => {
      const r = await page.request.get('api/runs', { headers: { Authorization: 'Bearer e2e' } });
      const runs = ((await r.json()).data ?? []) as { take: string; state: string }[];
      return runs.filter((x) => x.take === 'sample-take' && ['running', 'paused'].includes(x.state)).length;
    }, { timeout: 40_000 })
    .toBe(0);
  const applied = page.waitForResponse((r) => r.request().method() === 'POST' && /\/feedback\/apply/.test(r.url()));
  await page.getByRole('button', { name: 'Apply and re-run from moves' }).click();
  expect((await applied).status()).toBe(200);
  expect((await run).postDataJSON()).toMatchObject({ profile: 'talking-head', from: 'moves' });
});

test.describe('iPad', () => {
  test.use({ viewport: { width: 1180, height: 820 }, hasTouch: true, isMobile: true });

  test('a finger drags the crop and a pinch scales it, within the picture', async ({ page }) => {
    await open(page, 9);
    const grab = page.getByRole('button', { name: /^Frame the punch-in at/ });
    const touch = await touches(page);
    const b = (await grab.boundingBox())!;
    const stage = (await page.locator('.stage').boundingBox())!;
    const cx = b.x + b.width / 2;
    const cy = b.y + b.height / 2;
    // pinch in (fingers together): the crop grows, so its scale drops toward 1 (offsets follow the crop's size: the
    // iPad layout's player is small)
    const a = b.width * 0.4;
    await touch('touchStart', [{ x: cx - a, y: cy }]);
    await touch('touchStart', [{ x: cx - a, y: cy }, { x: cx + a, y: cy }]);
    for (let k = 1; k <= 6; k++) await touch('touchMove', [{ x: cx - a + (a / 10) * k, y: cy }, { x: cx + a - (a / 10) * k, y: cy }]);
    await touch('touchEnd', []);
    await expect(grab).toHaveAttribute('aria-label', /: 1\.0\dx/);
    // pinch out: it zooms in
    const q = b.width * 0.1;
    await touch('touchStart', [{ x: cx - q, y: cy }]);
    await touch('touchStart', [{ x: cx - q, y: cy }, { x: cx + q, y: cy }]);
    for (let k = 1; k <= 6; k++) await touch('touchMove', [{ x: cx - q - (q / 3) * k, y: cy }, { x: cx + q + (q / 3) * k, y: cy }]);
    await touch('touchEnd', []);
    const scale = async () => Number(/: ([\d.]+)x/.exec((await grab.getAttribute('aria-label'))!)![1]);
    await expect.poll(scale).toBeGreaterThan(1.5);
    // one finger drags it far right: it stops at the edge
    const c = (await grab.boundingBox())!;
    await touch('touchStart', [{ x: c.x + c.width / 2, y: c.y + c.height / 2 }]);
    for (let k = 1; k <= 8; k++) await touch('touchMove', [{ x: c.x + c.width / 2 + stage.width * 0.1 * k, y: c.y + c.height / 2 }]);
    await touch('touchEnd', []);
    const r = (await page.locator('.crop').boundingBox())!;
    expect(r.x + r.width).toBeLessThanOrEqual(stage.x + stage.width + 1);
    await expect(page.getByText(/punch-in at .* framed/)).toBeVisible();
  });

  test('two fingers pinch-zoom and pan the preview; the label resets it', async ({ page }) => {
    await page.goto('#/take/sample-take/talking-head/review');
    await expect(page.getByRole('region', { name: 'Decisions' }).locator('li.dec').first()).toBeVisible();
    const stage = (await page.locator('.stage').boundingBox())!;
    const touch = await touches(page);
    const mx = stage.x + stage.width / 2;
    const my = stage.y + stage.height / 2;
    await touch('touchStart', [{ x: mx - 50, y: my }]);
    await touch('touchStart', [{ x: mx - 50, y: my }, { x: mx + 50, y: my }]);
    for (let k = 1; k <= 8; k++) await touch('touchMove', [{ x: mx - 50 - 10 * k, y: my + 3 * k }, { x: mx + 50 + 10 * k, y: my + 3 * k }]);
    await touch('touchEnd', []);
    const zoom = page.getByRole('button', { name: /^Fit the picture \(0\); zoom \d+%/ });
    const pct = async () => Number(/zoom (\d+)%/.exec((await zoom.getAttribute('aria-label'))!)![1]);
    await expect.poll(pct).toBeGreaterThan(150);
    const t = await page.locator('.content').evaluate((el) => getComputedStyle(el).transform);
    expect(t).not.toBe('none');
    await zoom.tap();
    await expect.poll(pct).toBe(100);
  });
});

test('Ctrl + wheel (a trackpad pinch) and the keys zoom the picture', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/review');
  await expect(page.getByRole('region', { name: 'Decisions' }).locator('li.dec').first()).toBeVisible();
  const stage = (await page.locator('.stage').boundingBox())!;
  await page.mouse.move(stage.x + stage.width * 0.3, stage.y + stage.height * 0.3);
  await page.keyboard.down('Control');
  await page.mouse.wheel(0, -60);
  await page.keyboard.up('Control');
  const zoom = page.getByRole('button', { name: /^Fit the picture/ });
  await expect(zoom).not.toHaveText('100%');
  await page.keyboard.press('0');
  await expect(zoom).toHaveText('100%');
  await page.keyboard.press('+');
  await expect(zoom).toHaveText('125%');
});
