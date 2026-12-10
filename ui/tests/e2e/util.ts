import { expect, type Page } from '@playwright/test';

// The two mock workers share one fixture take: wait until no run holds its folder before starting one (else 409).
export async function waitIdle(page: Page): Promise<void> {
  await expect
    .poll(async () => {
      const r = await page.request.get('api/runs', { headers: { Authorization: 'Bearer e2e' } });
      return ((await r.json()).data as { state: string }[]).some((x) => ['running', 'paused'].includes(x.state));
    }, { timeout: 40_000 })
    .toBe(false);
}
