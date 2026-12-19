import { expect, test } from '@playwright/test';

for (const width of [320, 1440]) {
  test(`Notes Markdown help stays reachable below the editor at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 760 });
    await page.route('**/api/v1/**', route => {
      const path = new URL(route.request().url()).pathname.split('/api/v1/')[1].replace(/\/$/, '');
      const responses: Record<string, unknown> = {
        'auth/me': { id: 1, username: 'demo', role: 'user', is_active: true },
        notes: { items: [], pagination: { total_items: 0 } },
        'notes/search': { notes: [], total: 0 },
        'notes/keywords': { keywords: [], total: 0 },
        'llm/providers': { providers: [] },
        'llm/models/metadata': { models: [] },
      };
      return route.fulfill({ json: responses[path] ?? {} });
    });
    await page.addInitScript(() => {
      for (const key of ['assistant_setup_dismissed', '__tldw_first_run_complete', '__tldw_test_bypass']) {
        localStorage.setItem(key, 'true');
      }
      localStorage.setItem('tldw-tutorials', JSON.stringify({
        state: { completedTutorials: [], seenPromptPages: ['/notes'] }, version: 0,
      }));
      localStorage.setItem('tldwConfig', JSON.stringify({
        serverUrl: 'http://127.0.0.1:8000', authMode: 'single-user',
        apiKey: 'THIS-IS-A-SECURE-KEY-123-FAKE-KEY',
      }));
    });

    await page.goto('/notes', { waitUntil: 'domcontentloaded' });
    const editor = page.getByRole('textbox', { name: 'Note content' });
    await editor.fill('Keep this draft');
    if (width === 1440) await page.getByRole('button', { name: 'Split', exact: true }).click();
    const hint = page.getByRole('button', { name: /Markdown \+ LaTeX supported/ });
    const help = page.getByRole('dialog', { name: 'Markdown and LaTeX examples' });
    await hint.click();
    await expect(help).toBeFocused();
    await expect(help).toBeInViewport({ ratio: 1 });
    expect(await help.evaluate(el => el.scrollWidth - el.clientWidth)).toBe(0);
    await page.keyboard.press('Escape');
    await expect(hint).toBeFocused();
    await expect(help).toBeHidden();
    await hint.press('Enter');
    await expect(help).toBeFocused();
    await page.getByRole('textbox', { name: 'Note title' }).click();
    await expect(help).toBeHidden();
    await expect(editor).toHaveValue('Keep this draft');
  });
}
