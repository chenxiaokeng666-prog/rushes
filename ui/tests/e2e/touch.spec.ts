import { expect, test, type Page } from '@playwright/test';
import { resetFeedback } from './util';

// iPad (landscape, touch): every tap target at least 44x44 CSS px and at least 8 px from the next one, on each view.
// Inline links inside running text and native range / media controls are exempt (the platform sizes those).
test.use({ viewport: { width: 1180, height: 820 }, hasTouch: true, isMobile: true });

const MIN = 44;
const GAP = 8;

async function small(page: Page): Promise<string[]> {
  return page.evaluate(([min, gap]) => {
    const sel = 'button, select, input:not([type="range"]), [role="slider"], [role="tab"], a.btn';
    const name = (el: Element) => (el.getAttribute('aria-label') || el.textContent || el.tagName).trim().replace(/\s+/g, ' ').slice(0, 40);
    const shown = (el: Element) => {
      const r = el.getBoundingClientRect();
      const cs = getComputedStyle(el);
      if (!(r.width > 0 && r.height > 0 && cs.visibility !== 'hidden' && Number(cs.opacity) > 0)) return null;
      if (cs.pointerEvents === 'none') return null; // not a tap target on touch (timeline marks)
      // visible part inside clipping ancestors (rows scrolled away inside a list are not on screen)
      let v = { l: r.left, t: r.top, r: r.right, b: r.bottom };
      for (let a = el.parentElement; a && a !== document.body; a = a.parentElement) {
        const c = getComputedStyle(a);
        if (!/(auto|scroll|hidden|clip)/.test(c.overflowX + c.overflowY)) continue;
        const q = a.getBoundingClientRect();
        v = { l: Math.max(v.l, q.left), t: Math.max(v.t, q.top), r: Math.min(v.r, q.right), b: Math.min(v.b, q.bottom) };
      }
      if (v.r - v.l < 2 || v.b - v.t < 2 || v.b < 0 || v.t > innerHeight) return null;
      return r;
    };
    const els = [...document.querySelectorAll(sel)];
    const boxes: { el: Element; r: DOMRect }[] = [];
    const out: string[] = [];
    for (const el of els) {
      const r = shown(el);
      if (!r) continue;
      if (r.width < min - 0.5 || r.height < min - 0.5) out.push(`too small ${Math.round(r.width)}x${Math.round(r.height)}: "${name(el)}"`);
      boxes.push({ el, r });
    }
    for (let i = 0; i < boxes.length; i++)
      for (let j = i + 1; j < boxes.length; j++) {
        const a = boxes[i], b = boxes[j];
        if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
        const dx = Math.max(0, Math.max(a.r.left, b.r.left) - Math.min(a.r.right, b.r.right));
        const dy = Math.max(0, Math.max(a.r.top, b.r.top) - Math.min(a.r.bottom, b.r.bottom));
        // segmented controls (role=tablist / .seg) are one control: their parts touch by design
        const seg = a.el.parentElement === b.el.parentElement && !!a.el.closest('[role="tablist"], [role="radiogroup"], .seg');
        if (!seg && Math.max(dx, dy) < gap - 0.5) out.push(`closer than ${gap}px: "${name(a.el)}" / "${name(b.el)}"`);
      }
    return [...new Set(out)];
  }, [MIN, GAP] as const);
}

const views: [string, string][] = [
  ['takes', '#/'],
  ['run', '#/take/sample-take/talking-head/run'],
  ['review', '#/take/sample-take/talking-head/review'],
  ['outputs', '#/take/sample-take/talking-head/outputs'],
];

for (const [label, path] of views) {
  test(`iPad touch: ${label} view targets are 44 px and 8 px apart`, async ({ page }) => {
    expect(await page.evaluate(() => matchMedia('(pointer: coarse)').matches)).toBe(true);
    await resetFeedback(page);
    await page.goto(path);
    await page.waitForTimeout(1500);
    expect(await small(page)).toEqual([]);
  });
}

test('iPad touch: arrange mode targets are 44 px and 8 px apart', async ({ page }) => {
  await resetFeedback(page);
  await page.goto('#/take/sample-take/talking-head/review');
  await page.getByRole('button', { name: 'Arrange', exact: true }).tap();
  await expect(page.getByRole('button', { name: /^Place camera:/ })).toBeVisible();
  await page.waitForTimeout(500);
  expect(await small(page)).toEqual([]);
});
