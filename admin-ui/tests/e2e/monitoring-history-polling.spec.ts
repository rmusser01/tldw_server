import { expect, test } from '@playwright/test';
import { installAdminApiRoutes, setAuthenticatedSession } from './smoke-helpers';

test('requests monitoring history once per range and pauses automatic reads', async ({ page }) => {
  const requests: URL[] = [];
  await setAuthenticatedSession(page);
  await installAdminApiRoutes(page);
  await page.route('**/api/proxy/monitoring/metrics?**', async route => {
    requests.push(new URL(route.request().url()));
    await route.fulfill({ json: { points: [] } });
  });
  await page.clock.install();
  await page.goto('/monitoring');
  await expect(page.getByText('No metrics history available for this range.')).toBeVisible();
  expect(requests).toHaveLength(1);
  await page.getByRole('button', { name: 'Pause auto-refresh' }).click();
  await page.clock.fastForward(6 * 60_000);
  expect(requests).toHaveLength(1);
  await page.getByTestId('monitoring-time-range-6h').click();
  await expect(page.getByText('No metrics history available for this range.')).toBeVisible();
  await expect.poll(() => requests.length).toBe(2);
  const params = requests[1].searchParams;
  expect(Date.parse(params.get('end')!) - Date.parse(params.get('start')!)).toBe(6 * 60 * 60_000);
  await page.evaluate(() => Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => 'hidden' }));
  await page.getByRole('button', { name: 'Resume auto-refresh' }).click();
  await page.clock.fastForward(6 * 60_000);
  expect(requests).toHaveLength(2);
});
