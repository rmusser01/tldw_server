import { expect, test } from '@playwright/test';
import { installAdminApiRoutes, setAuthenticatedSession } from './smoke-helpers';

test('uses the requested time window for Monitoring and the Jobs queue series', async ({ page }) => {
  const now = Date.now();
  const items = [
    { timestamp: new Date(now - 12 * 3_600_000).toISOString(), cpu: 13, queue_depth: 9 },
    { timestamp: new Date(now - 1_800_000).toISOString(), cpu: 54, queue_depth: 0 },
  ];
  const windows: URLSearchParams[] = [];
  await setAuthenticatedSession(page);
  await installAdminApiRoutes(page);
  await page.route('**/api/proxy/monitoring/metrics?**', async route => {
    const params = new URL(route.request().url()).searchParams;
    windows.push(params);
    const start = Date.parse(params.get('start')!);
    const end = Date.parse(params.get('end')!);
    await route.fulfill({ json: { items: items.filter(row => start <= Date.parse(row.timestamp) && Date.parse(row.timestamp) < end) } });
  });
  await page.goto('/monitoring');
  await expect(page.getByRole('img', { name: /System metrics chart showing 2 data points/ })).toBeVisible();
  await page.getByTestId('monitoring-time-range-1h').click();
  await expect(page.getByRole('img', { name: /System metrics chart showing 1 data point/ })).toBeVisible();
  await page.goto('/jobs');
  await expect(page.getByTestId('queue-depth-current')).toHaveText('0');
  await expect(page.getByTestId('queue-depth-peak')).toHaveText('9');
  expect(windows.at(-1)?.get('series')).toBe('queue_depth');
});
