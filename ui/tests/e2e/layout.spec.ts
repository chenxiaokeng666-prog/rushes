import { expect, test, type Page } from '@playwright/test';

// Visual layout check at 1920x1080: no interactive control may be clipped by its scroll container or overlap a
// panel it does not belong to. Lists that scroll by design (decisions, agent timeline, notes, the stepper) may clip
// rows that are scrolled away; anything else must be fully visible without scrolling.
test.use({ viewport: { width: 1920, height: 1080 } });

const SCROLL_LISTS = ['.run .side', '.dl ol', '.agent .scroll', '.notes', '.stepper', '.strip', '.queue', '.decs', '.outputs .side'];

async function problems(page: Page): Promise<string[]> {
  return page.evaluate((lists) => {
    const out: string[] = [];
    const sel = 'button, input, select, textarea, video, [role="slider"], [role="tab"], a[href]';
    const name = (el: Element) => (el.getAttribute('aria-label') || el.textContent || el.tagName).trim().replace(/\s+/g, ' ').slice(0, 40);
    const visible = (el: Element) => {
      const r = el.getBoundingClientRect();
      const cs = getComputedStyle(el);
      return r.width > 0 && r.height > 0 && cs.visibility !== 'hidden' && cs.display !== 'none' && Number(cs.opacity) > 0;
    };
    const inList = (el: Element) => lists.some((l) => el.closest(l));
    const overlay = (el: Element) => !!el.closest('[role="dialog"], .toast, .pop, .box');
    const panels = [...document.querySelectorAll('.panel')].filter((p) => visible(p) && !overlay(p));
    // A panel's visible part: inside a scrolling column (the run view's side), what is scrolled away covers nothing.
    const seen = (p: Element) => {
      const r = p.getBoundingClientRect();
      const q = { left: r.left, top: r.top, right: r.right, bottom: r.bottom };
      for (let a = p.parentElement; a && a !== document.body; a = a.parentElement) {
        const cs = getComputedStyle(a);
        if (!/(auto|scroll|hidden|clip)/.test(cs.overflowX + cs.overflowY)) continue;
        const c = a.getBoundingClientRect();
        q.left = Math.max(q.left, c.left); q.top = Math.max(q.top, c.top); q.right = Math.min(q.right, c.right); q.bottom = Math.min(q.bottom, c.bottom);
      }
      return q;
    };
    for (const el of document.querySelectorAll(sel)) {
      if (!visible(el) || overlay(el)) continue;
      const r = el.getBoundingClientRect();
      // 1. Clipped by a clipping ancestor. Inside a scrolling list, rows scrolled away (or half-way) are fine;
      // anywhere else the control must be fully inside every clipping ancestor.
      let v = { left: r.left, top: r.top, right: r.right, bottom: r.bottom };
      let listed = false;
      for (let a = el.parentElement; a && a !== document.body; a = a.parentElement) {
        const cs = getComputedStyle(a);
        if (!/(auto|scroll|hidden|clip)/.test(cs.overflowX + cs.overflowY)) continue;
        const c = a.getBoundingClientRect();
        const isList = a.matches(lists.join(','));
        listed ||= isList;
        const partly = r.top < c.top - 1 || r.bottom > c.bottom + 1 || r.left < c.left - 1 || r.right > c.right + 1;
        if (partly && !listed) {
          const outside = r.bottom <= c.top || r.top >= c.bottom || r.right <= c.left || r.left >= c.right;
          out.push(`${outside ? 'hidden beyond its container' : 'clipped'}: "${name(el)}" by ${a.className || a.tagName}`);
        }
        v = { left: Math.max(v.left, c.left), top: Math.max(v.top, c.top), right: Math.min(v.right, c.right), bottom: Math.min(v.bottom, c.bottom) };
      }
      if (v.right - v.left <= 1 || v.bottom - v.top <= 1) continue; // scrolled out of sight inside a list
      // 2. The visible part overlaps a panel that is not one of its ancestors.
      for (const p of panels) {
        if (p.contains(el) || el.contains(p)) continue;
        const q = seen(p);
        const ix = Math.min(v.right, q.right) - Math.max(v.left, q.left);
        const iy = Math.min(v.bottom, q.bottom) - Math.max(v.top, q.top);
        if (ix > 1 && iy > 1) out.push(`overlaps a panel: "${name(el)}" over ${p.className}`);
      }
    }
    // 3. the page itself must not scroll at 1080p
    if (document.documentElement.scrollHeight > innerHeight + 1) out.push(`page scrolls: ${document.documentElement.scrollHeight}px`);
    return [...new Set(out)];
  }, SCROLL_LISTS);
}

test('run view: no clipped or overlapping controls at 1080p', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/run');
  await expect(page.getByLabel('Pipeline stages')).toBeVisible();
  await page.waitForTimeout(800);
  expect(await problems(page)).toEqual([]);
});

test('review view: no clipped or overlapping controls at 1080p, look drawer closed and open', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/review');
  await expect(page.getByRole('region', { name: 'Decisions' }).locator('li.dec').first()).toBeVisible();
  await page.waitForTimeout(800);
  expect(await problems(page)).toEqual([]);
  await page.getByRole('button', { name: 'Look', exact: true }).click();
  await page.waitForTimeout(400);
  expect(await problems(page)).toEqual([]);
  await page.getByRole('tab', { name: 'Before / after' }).click();
  await page.waitForTimeout(600);
  expect(await problems(page)).toEqual([]);
});

test('outputs view: no clipped or overlapping controls at 1080p, run switcher open', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/outputs');
  await expect(page.getByRole('region', { name: 'Thumbnails' }).getByRole('img').first()).toBeVisible();
  expect(await problems(page)).toEqual([]);
  await page.getByRole('button', { name: /^Run: talking-head/ }).click();
  await expect(page.getByRole('listbox', { name: 'Runs of this take' })).toBeVisible();
  expect(await problems(page)).toEqual([]);
});

test('take list: no clipped controls at 1080p', async ({ page }) => {
  await page.goto('');
  await expect(page.locator('article[data-take]').first()).toBeVisible();
  expect(await problems(page)).toEqual([]);
});

test('the check itself catches a clipped control', async ({ page }) => {
  await page.goto('#/take/sample-take/talking-head/review');
  await expect(page.getByRole('region', { name: 'Decisions' }).locator('li.dec').first()).toBeVisible();
  await page.addStyleTag({ content: '.left > .player { min-height: 900px !important; }' });
  await page.waitForTimeout(300);
  expect((await problems(page)).some((p) => p.includes('Direction for the agent'))).toBe(true);
});

test.describe('390 px layout', () => {
  test.use({ viewport: { width: 390, height: 844 } });
  for (const [name, path] of [
    ['progress', '#/take/sample-take/talking-head/run'],
    ['review', '#/take/sample-take/talking-head/review'],
    ['outputs', '#/take/sample-take/talking-head/outputs'],
  ] as const) {
    test(`${name} stays inside the phone viewport`, async ({ page }) => {
      await page.goto(path);
      await page.waitForTimeout(800);
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
      await expect(page.getByRole('tab', { name: 'Progress' })).toBeVisible();
    });
  }
});
