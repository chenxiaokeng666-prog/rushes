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

// The mock keeps one feedback file per take for the whole suite (as serve keeps <take>/feedback.json): a test that
// saves feedback puts the take back as it found it, and a check of the untouched review view starts from none.
export async function resetFeedback(page: Page): Promise<void> {
  await page.request.post('api/takes/sample-take/feedback?profile=talking-head', {
    headers: { Authorization: 'Bearer e2e', 'Content-Type': 'application/json' },
    data: { schema: 'rushes.feedback/1', decisions: [], notes: [] },
  });
}
