import { readFile } from 'node:fs/promises';
import { expect, test } from './helpers/fixtures';

test('downloads the bounded user export with the server filename in both formats', async ({ page, projectEnv, seededSession }) => {
  await seededSession.as('admin', projectEnv.authMode === 'single_user' ? 'single_user_admin' : 'jwt_admin');
  await page.goto('/data-ops');
  const panel = page.getByRole('heading', { name: 'User Export' }).locator('../..');
  for (const format of ['csv', 'json']) {
    await panel.getByLabel('Format').selectOption(format);
    await panel.getByRole('button', { name: 'Preview user export' }).click();
    const link = panel.getByRole('link', { name: 'Download users' });
    await expect(link).toBeVisible();
    const href = new URL(await link.getAttribute('href') ?? '', page.url());
    expect(href.searchParams.get('format')).toBe(format);
    const size = Number(href.searchParams.get('limit'));
    expect(size).toBeGreaterThan(0);
    expect(size).toBeLessThanOrEqual(1000);
    const downloadEvent = page.waitForEvent('download');
    await link.click();
    const download = await downloadEvent;
    expect(download.suggestedFilename()).toBe(`users.${format}`);
    const text = await readFile((await download.path())!, 'utf8');
    if (format === 'json') expect(JSON.parse(text).items).toHaveLength(size);
    else expect(text.trim().split(/\r?\n/)).toHaveLength(size + 1);
  }
});
