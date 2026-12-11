import { expect, test } from '@playwright/test';
import { installAdminApiRoutes, setAuthenticatedSession } from './smoke-helpers';

test('loads the Governor audience once per visit or refresh at one thousand users', async ({ page }) => {
  const users = Array.from({ length: 1000 }, (_, index) => index + 1);
  const requests = users.flatMap(user => Array.from({ length: 10 }, () => user));
  const calls: string[] = [];
  await setAuthenticatedSession(page);
  await installAdminApiRoutes(page);
  page.on('request', request => {
    const path = new URL(request.url()).pathname;
    if (path.startsWith('/api/proxy/')) calls.push(path.slice('/api/proxy'.length));
  });
  await page.route('**/api/proxy/resource-governor/**', async route => {
    const path = new URL(route.request().url()).pathname;
    if (path.endsWith('/policy')) {
      return route.fulfill({ json: { store: 'db', version: 1, policies: { 'fixture.global': { scope: 'global' } } } });
    }
    if (path.endsWith('/policies')) {
      return route.fulfill({ json: { items: [{ id: 'fixture.global', version: 1, payload: { scope: 'global' } }] } });
    }
    if (path.endsWith('/audiences')) {
      expect(route.request().postDataJSON()).toEqual({ audiences: [{ scope: 'global', scope_id: '' }] });
      return route.fulfill({ json: { items: [{ scope: 'global', scope_id: '', users: users.length, requests_24h: requests.length }] } });
    }
    return route.fallback();
  });
  await page.goto('/resource-governor');
  await expect(page.getByRole('cell', { name: /1000 users, 10000 requests in 24h/ })).toBeVisible();
  expect(calls.filter(path => path === '/resource-governor/audiences')).toHaveLength(1);
  await page.getByRole('button', { name: 'Refresh', exact: true }).click();
  await expect(page.getByRole('cell', { name: /1000 users, 10000 requests in 24h/ })).toBeVisible();
  await expect.poll(() => calls.filter(path => path === '/resource-governor/audiences').length).toBe(2);
  expect(calls.filter(path => path === '/admin/users' || path.endsWith('/org-memberships') || path === '/admin/llm-usage')).toEqual([]);
});
