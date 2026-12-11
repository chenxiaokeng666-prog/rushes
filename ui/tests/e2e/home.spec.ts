import { expect, test, type Page } from '@playwright/test';

// The home page and the New project flow (mock: new takes live in memory, the fixture root is never written).
const AUTH = { Authorization: 'Bearer e2e' };
const unique = (p: string) => `${p}-${Date.now().toString(36)}${Math.floor(Math.random() * 1e4)}`;

test('projects show their state and the next action', async ({ page }) => {
  await page.goto('');
  await expect(page.getByRole('heading', { name: /^Projects/ })).toBeVisible();
  await expect(page.getByRole('button', { name: 'New project' }).first()).toBeVisible();
  const obs = page.locator('[data-take="obs-take"]');
  await expect(obs.getByTestId('project-status')).toHaveText('Not started');
  await expect(obs.getByRole('button', { name: 'Start', exact: true })).toBeVisible();
  const sample = page.locator('[data-take="sample-take"]');
  await expect(sample.getByTestId('project-status')).toHaveText(/Done|Running/);
  await expect(page.getByRole('link', { name: 'Docs' })).toHaveAttribute('href', /docs/);
});

test('Start on a take with footage goes straight to the profile step', async ({ page }) => {
  await page.goto('');
  await page.locator('[data-take="obs-take"]').getByRole('button', { name: 'Start', exact: true }).click();
  await expect(page).toHaveURL(/#\/new\/obs-take$/);
  await expect(page.getByRole('heading', { name: 'Pick a profile' })).toBeVisible();
  await expect(page.getByRole('radio', { name: /talking-head/ })).toBeChecked();
});

async function createProject(page: Page, name: string) {
  await page.goto('');
  await page.getByRole('button', { name: 'New project' }).first().click();
  await expect(page.getByRole('heading', { name: 'Name your project' })).toBeVisible();
  const input = page.getByLabel('Project name');
  await input.fill('../escape');
  await page.getByRole('button', { name: 'Create folder' }).click();
  await expect(page.getByText('Start with a letter or a digit.')).toBeVisible();
  await input.fill(name);
  await page.getByRole('button', { name: 'Create folder' }).click();
  await expect(page.getByRole('heading', { name: 'Add footage' })).toBeVisible();
}

test('new project: name, upload, files copied in by hand, profile, start', async ({ page }) => {
  const name = unique('my video');
  await createProject(page, name);
  await expect(page).toHaveURL(new RegExp(`#/new/${encodeURIComponent(name)}$`));
  await expect(page.locator('#folder-path')).toContainText(name);
  const cont = page.getByRole('button', { name: 'Continue' });
  await expect(cont).toBeDisabled();

  // upload from the browser
  await page.locator('input[type=file]').setInputFiles({ name: 'cam.mp4', mimeType: 'video/mp4', buffer: Buffer.alloc(4096, 1) });
  const files = page.getByTestId('take-files');
  await expect(files).toContainText('cam.mp4');
  await expect(files).toContainText('ready');

  // a file copied into the folder by hand shows up, as "copying" while it grows
  const drop = (size: number) => page.request.post('__mock/drop', { headers: { ...AUTH, 'Content-Type': 'application/json' }, data: { take: name, name: 'screen.mkv', size } });
  await drop(1000);
  await expect(files).toContainText('screen.mkv');
  await drop(5000);
  await expect(files.locator('li', { hasText: 'screen.mkv' })).toContainText('copying');
  await expect(cont).toBeDisabled();
  await expect(files.locator('li', { hasText: 'screen.mkv' })).toContainText('ready', { timeout: 10_000 });
  await cont.click();

  // profile: a radio group (arrow keys move the choice)
  await expect(page.getByRole('heading', { name: 'Pick a profile' })).toBeVisible();
  const th = page.getByRole('radio', { name: /talking-head/ });
  await th.focus();
  await page.keyboard.press('ArrowRight');
  await expect(page.getByRole('radio', { name: /screen-tutorial/ })).toBeChecked();
  await page.getByRole('button', { name: 'Continue' }).click();

  await expect(page.getByRole('heading', { name: 'Ready to start' })).toBeVisible();
  await expect(page.getByText('2 files')).toBeVisible();
  let sent: unknown = null;
  await page.route(`**/api/takes/${encodeURIComponent(name)}/run`, (route) => {
    sent = route.request().postDataJSON();
    return route.fulfill({ status: 202, contentType: 'application/json', body: JSON.stringify({ rushes_json: 1, command: 'serve run', ok: true, data: { run_id: 'x', state: 'running', take: name, profile: 'screen-tutorial' }, error: null, warnings: [] }) });
  });
  await page.getByRole('button', { name: 'Start run' }).click();
  await expect(page).toHaveURL(new RegExp(`#/take/${encodeURIComponent(name)}/screen-tutorial/run$`));
  expect(sent).toEqual({ profile: 'screen-tutorial' });

  // back home, the new project is listed and not started
  await page.goto('');
  await expect(page.locator(`[data-take="${name}"]`).getByTestId('project-status')).toHaveText('Not started');
});

test('a name that is taken offers to use the existing folder', async ({ page }) => {
  await page.goto('#/new');
  await page.getByLabel('Project name').fill('obs-take');
  await page.getByRole('button', { name: 'Create folder' }).click();
  const alert = page.getByRole('alert').filter({ hasText: 'already exists' });
  await expect(alert).toBeVisible();
  await alert.getByRole('button', { name: 'Use it' }).click();
  await expect(page).toHaveURL(/#\/new\/obs-take$/);
  await expect(page.getByRole('heading', { name: 'Pick a profile' })).toBeVisible();
});

test('make your own profile: questions, preview, save and use', async ({ page }) => {
  await page.goto('#/new/obs-take');
  await page.getByRole('button', { name: /Make your own/ }).click();
  const n = page.getByLabel('Profile name');
  await n.fill(unique('Weekly show'));
  await page.getByRole('button', { name: 'Preview' }).click();
  await expect(page.getByLabel('Profile preview')).toContainText('extends');
  await page.getByRole('button', { name: 'Save and use' }).click();
  await expect(page.getByRole('radio', { name: /weekly-show/i })).toBeChecked();
});

test('app chrome never takes a text caret or a selection, and keeps the arrow cursor', async ({ page }) => {
  await page.goto('');
  await expect(page.locator('[data-take="sample-take"]')).toBeVisible();
  const targets = [
    page.getByRole('link', { name: 'Rushes, all projects' }),
    page.getByRole('navigation', { name: 'Main' }).getByRole('link', { name: 'Projects' }),
    page.locator('[data-take="sample-take"] h2'),
    page.locator('[data-take="obs-take"] .meta p'),
    page.getByRole('heading', { name: /^Projects/ }),
  ];
  for (const t of targets) {
    await t.click({ clickCount: 2, force: true });
    const sel = await page.evaluate(() => {
      const s = getSelection();
      const n = s && s.rangeCount ? s.getRangeAt(0).startContainer : null;
      const el = n ? (n.nodeType === 1 ? (n as Element) : n.parentElement) : null;
      const editable = !!el?.closest('input, textarea, [contenteditable="true"]');
      return { collapsed: !s || s.isCollapsed, text: s?.toString() ?? '', editable };
    });
    expect(sel.text, 'nothing selected').toBe('');
    expect(sel.collapsed || sel.editable).toBe(true);
    const cursor = await t.evaluate((el) => getComputedStyle(el).cursor);
    expect(cursor).not.toBe('text');
  }
  // paths people copy stay selectable
  await page.goto('#/new/obs-take');
  await page.getByRole('button', { name: /Footage/ }).click();
  expect(await page.locator('#folder-path').evaluate((el) => getComputedStyle(el).userSelect)).not.toBe('none');
});

test('theme switch: light and back, remembered', async ({ page }) => {
  await page.goto('');
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await page.getByRole('button', { name: 'Switch to the light theme' }).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  const bg = await page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  expect(bg).toBe('rgb(255, 255, 255)');
  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  await page.getByRole('button', { name: 'Switch to the dark theme' }).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
});
