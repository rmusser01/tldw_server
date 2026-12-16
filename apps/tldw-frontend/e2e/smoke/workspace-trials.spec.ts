import { expect, test, type Page } from '@playwright/test';

const trials = ['Title', 'SaveDetails', 'FilterChips', 'ListDensity', 'NewMenu'];

async function setup(page: Page) {
  const note = {
    id: 'test-note', title: 'Workbench note', content: 'Recall the evidence',
    version: 1, keywords: ['Research'], created_at: '2026-09-11T00:00:00Z',
    updated_at: '2026-09-11T00:00:00Z',
  };
  const responses: Record<string, unknown> = {
    'auth/me': { id: 1, username: 'demo', role: 'user', is_active: true },
    chats: { chats: [], total: 0 },
    notes: { items: [note], pagination: { total_items: 1 } },
    'notes/search': { notes: [note], total: 1 },
    'notes/test-note': note,
    'notes/keywords': { keywords: ['Research'], total: 1 },
    'llm/providers': { providers: [] },
    'llm/models/metadata': { models: [] },
  };
  await page.route('**/api/v1/**', route => {
    const path = new URL(route.request().url()).pathname.replace('/api/v1/', '').replace(/\/$/, '');
    return route.fulfill({ json: responses[path] ?? {} });
  });
  await page.addInitScript(flags => {
    if (sessionStorage.getItem('workspaceFixture')) return;
    sessionStorage.setItem('workspaceFixture', 'true');
    for (const flag of flags) localStorage.setItem('ff_workspace' + flag, 'true');
    for (const key of ['assistant_setup_dismissed', '__tldw_first_run_complete', '__tldw_test_bypass']) {
      localStorage.setItem(key, 'true');
    }
    localStorage.setItem('tldwConfig', JSON.stringify({
      serverUrl: 'http://127.0.0.1:8000', authMode: 'single-user',
      apiKey: 'THIS-IS-A-SECURE-KEY-123-FAKE-KEY',
    }));
  }, trials);
}

for (const width of [1440, 390]) {
  test(`combined workspace trials support keyboard navigation at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    const errors: string[] = [];
    page.on('pageerror', error => errors.push(error.message));
    await setup(page);
    await page.goto('/notes', { waitUntil: 'domcontentloaded' });
    const button = (name: string) => page.getByRole('button', { name, exact: true });
    if (width === 390) await button('Browse notes').click();
    const density = button('Compact rows');
    await density.press('Space');
    await expect(density).toHaveAttribute('aria-pressed', 'true');
    const exportButton = button('Export');
    await exportButton.press('ArrowDown');
    const exportItem = page.getByRole('menuitem', { name: /Export matching notes as Markdown/ });
    await expect(exportItem).toBeFocused();
    if (width === 390) {
      await expect(page.getByRole('dialog', { name: 'Notes list' }).getByRole('menu')).toBeVisible();
    }
    await page.keyboard.press('Escape');
    await expect(exportButton).toBeFocused();
    await button('Open note Workbench note').press('Enter');
    const title = page.getByRole('textbox', { name: 'Note title' });
    await expect(title).toHaveValue('Workbench note');
    await expect(page.getByRole('textbox', { name: 'Note content' })).toBeFocused();
    await page.getByRole('heading', { name: 'Workbench note' }).getByRole('button').press('Enter');
    await expect(title).toBeFocused();

    const trigger = button('New…');
    const menu = page.getByRole('menu', { name: 'New…' });
    for (const first of ['New note', 'New Chat']) {
      if (width === 390) await button('Expand sidebar').click();
      await trigger.press('ArrowDown');
      const items = menu.getByRole('menuitem');
      if (width === 390) await expect(page.getByRole('dialog').getByRole('menu', { name: 'New…' })).toBeVisible();
      await expect(items.first()).toHaveAccessibleName(first);
      await expect(items.first()).toBeFocused();
      await page.keyboard.press('Escape');
      await expect(trigger).toBeFocused();
      await trigger.press('ArrowDown');
      await expect(items.first()).toBeFocused();
      await page.keyboard.press('ArrowDown');
      await expect(items.nth(1)).toBeFocused();
      await page.keyboard.press('Enter');
      if (first === 'New note') {
        await expect(page.getByTestId('chat-input')).toBeVisible();
        const status = button('History on');
        await status.press('Enter');
        await expect(status).toHaveAttribute('aria-expanded', 'true');
        await status.press('Escape');
        await expect(status).toHaveAttribute('aria-expanded', 'false');
        await expect(status).toBeFocused();
      } else {
        await expect(title).toHaveValue('');
      }
    }
    await page.evaluate(flags => {
      for (const flag of flags) localStorage.removeItem('ff_workspace' + flag);
    }, trials);
    await page.reload({ waitUntil: 'domcontentloaded' });
    await expect(title).toBeVisible();
    if (width === 390) await button('Browse notes').click();
    await expect(button('Open note Workbench note')).toBeVisible();
    await expect(density).toHaveCount(0);
    await expect(trigger).toHaveCount(0);
    expect(errors).toEqual([]);
  });
}
