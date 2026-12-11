import { defineConfig, devices } from '@playwright/test';

// Smoke tests against the mock server (ui/mock/server.mjs) serving the built UI. A second mock without the
// feedback/draft/open capabilities checks the "coming soon" paths. RUSHES_E2E_URL points the suite at a real
// `rushes serve` instead (tokenised URL); RUSHES_UI_DIST picks the build to serve (default dist).
const dist = process.env.RUSHES_UI_DIST ?? 'dist';
const real = process.env.RUSHES_E2E_URL;
// Three mocks on P, P+1 and P+2 (RUSHES_E2E_PORT, default 18811): parallel worktrees pick their own.
const P = Number(process.env.RUSHES_E2E_PORT ?? 18811);

export default defineConfig({
  testDir: 'tests/e2e',
  workers: 2,
  fullyParallel: false,
  retries: process.env.CI ? 1 : 0,
  reporter: [['list']],
  timeout: 45_000,
  use: { colorScheme: 'dark', viewport: { width: 1600, height: 1000 }, trace: 'retain-on-failure' },
  projects: real
    ? [{ name: 'real', testMatch: /real\.spec\.ts/, use: { baseURL: real } }]
    : [
        { name: 'mock', testIgnore: /(soon|real|empty|mobile)\.spec\.ts/, use: { baseURL: `http://127.0.0.1:${P}/?t=e2e` } },
        { name: 'iPhone 15 Pro', testMatch: /mobile\.spec\.ts/, use: { ...devices['iPhone 15 Pro'], baseURL: `http://127.0.0.1:${P}/?t=e2e` } },
        { name: 'Pixel 8', testMatch: /mobile\.spec\.ts/, use: { ...devices['Pixel 8'], baseURL: `http://127.0.0.1:${P}/?t=e2e` } },
        { name: 'iPad Pro 11', testMatch: /mobile\.spec\.ts/, use: { ...devices['iPad Pro 11'], baseURL: `http://127.0.0.1:${P}/?t=e2e` } },
        { name: 'soon', testMatch: /soon\.spec\.ts/, use: { baseURL: `http://127.0.0.1:${P + 1}/?t=e2e` } },
        { name: 'empty', testMatch: /empty\.spec\.ts/, use: { baseURL: `http://127.0.0.1:${P + 2}/?t=e2e` } },
      ],
  webServer: real
    ? undefined
    : [
        { command: `node mock/server.mjs --port ${P} --token e2e --speed 12 --signoff --cam-corner --ui ${dist}`, url: `http://127.0.0.1:${P}/`, reuseExistingServer: false, stdout: 'ignore' },
        { command: `node mock/server.mjs --port ${P + 1} --token e2e --speed 12 --no-feedback --no-draft --no-open --no-frame-history --no-sched --no-outputs --no-arrange --ui ${dist}`, url: `http://127.0.0.1:${P + 1}/`, reuseExistingServer: false, stdout: 'ignore' },
        // A root with no takes: the first-run home page.
        { command: `node mock/server.mjs --port ${P + 2} --token e2e --speed 12 --empty --ui ${dist}`, url: `http://127.0.0.1:${P + 2}/`, reuseExistingServer: false, stdout: 'ignore' },
      ],
});
