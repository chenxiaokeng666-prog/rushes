import { expect, test, type Page } from '@playwright/test';

type Box = { name: string; left: number; top: number; right: number; bottom: number };

async function layoutProblems(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const visible = (el: Element) => {
      const r = el.getBoundingClientRect();
      const s = getComputedStyle(el);
      return r.width > 1 && r.height > 1 && s.display !== 'none' && s.visibility !== 'hidden' && Number(s.opacity) > 0;
    };
    const label = (el: Element) => (el.getAttribute('aria-label') || el.textContent || el.className || el.tagName).trim().replace(/\s+/g, ' ').slice(0, 48);
    const out: string[] = [];
    if (document.documentElement.scrollWidth > innerWidth + 1) out.push(`horizontal overflow: ${document.documentElement.scrollWidth} > ${innerWidth}`);

    const cards = [...document.querySelectorAll('main article.card, main .steps > li, main .step.panel, .view .panel, .view .frame')].filter(visible);
    const boxes: Array<{ el: Element; box: Box }> = cards.map((el) => {
      const r = el.getBoundingClientRect();
      return { el, box: { name: label(el), left: r.left, top: r.top, right: r.right, bottom: r.bottom } };
    });
    for (let i = 0; i < boxes.length; i++) {
      for (let j = i + 1; j < boxes.length; j++) {
        const a = boxes[i], b = boxes[j];
        if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
        const ix = Math.min(a.box.right, b.box.right) - Math.max(a.box.left, b.box.left);
        const iy = Math.min(a.box.bottom, b.box.bottom) - Math.max(a.box.top, b.box.top);
        if (ix > 1 && iy > 1) out.push(`cards overlap: ${a.box.name} / ${b.box.name}`);
      }
    }

    for (const el of document.querySelectorAll('button, a[data-slot="button"]')) {
      if (!visible(el)) continue;
      const r = el.getBoundingClientRect();
      if (getComputedStyle(el).pointerEvents === 'none') continue;
      // A control completely outside a scroll viewport is not presently touchable.
      if (r.bottom < 0 || r.top > innerHeight || r.right < 0 || r.left > innerWidth) continue;
      if (r.width < 43.5 || r.height < 43.5) out.push(`small button ${Math.round(r.width)}x${Math.round(r.height)}: ${label(el)}`);
    }
    return [...new Set(out)];
  });
}

for (const [name, route, ready] of [
  ['home', '', 'article[data-take]'],
  ['new project', '#/new', 'main .step'],
  ['run', '#/take/sample-take/talking-head/run', '[aria-label="Pipeline stages"]'],
] as const) {
  test(`${name} is mobile-native`, async ({ page }) => {
    await page.goto(route);
    await expect(page.locator(ready).first()).toBeVisible();
    await page.waitForTimeout(600);
    expect(await layoutProblems(page)).toEqual([]);
  });
}

test('run pipeline is vertical and the agent opens as a bottom sheet', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/run');
  const pipeline = page.getByLabel('Pipeline stages');
  await expect(pipeline).toBeVisible();
  if ((await page.viewportSize())!.width <= 640) {
    const first = pipeline.locator('.level').first();
    const second = pipeline.locator('.level').nth(1);
    expect((await second.boundingBox())!.y).toBeGreaterThan((await first.boundingBox())!.y);
  }
  await page.getByRole('button', { name: 'Agent panel' }).tap();
  await expect(page.getByRole('dialog', { name: 'Agent' })).toBeVisible();
  const box = await page.getByRole('dialog', { name: 'Agent' }).boundingBox();
  expect(box!.y + box!.height).toBeGreaterThanOrEqual((await page.viewportSize())!.height - 1);
});
