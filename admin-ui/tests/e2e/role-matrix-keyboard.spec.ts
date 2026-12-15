import { expect, test } from '@playwright/test';
import { installAdminApiRoutes, setAuthenticatedSession } from './smoke-helpers';

test('filters and expands permission groups from a narrow keyboard viewport', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await setAuthenticatedSession(page);
  await installAdminApiRoutes(page);
  await page.route('**/api/proxy/admin/orgs?*', route => route.fulfill({ json: { items: [], total: 0 } }));
  await page.route('**/api/proxy/admin/roles/matrix?*', route => route.fulfill({ json: {
    total_roles: 2,
    roles: [{ id: 1, name: 'Reviewers', is_system: false }, { id: 2, name: 'Editors', is_system: false }],
    permissions: [{ id: 11, name: 'read:users' }, { id: 22, name: 'write:users' }, { id: 33, name: 'read:reports' }],
    grants: [{ role_id: 1, permission_id: 11 }, { role_id: 2, permission_id: 11 }, { role_id: 2, permission_id: 22 }],
  } }));
  await page.goto('/roles/matrix');
  const search = page.getByRole('textbox', { name: 'Search permissions by name' });
  await expect(page.getByText('read:reports', { exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Back to roles' })).toBeVisible();
  for (let index = 0; index < 60 && !await search.evaluate(input => input === document.activeElement); index++) {
    await page.keyboard.press('Tab');
  }
  await expect(search).toBeFocused();
  await page.keyboard.type('users');
  await expect(page.getByText(/2 of 3 permissions/)).toBeVisible();
  await expect(page.getByText('read:reports', { exact: true })).toHaveCount(0);
  await page.keyboard.press('Tab');
  await expect(page.getByRole('checkbox', { name: 'Show differences only' })).toBeFocused();
  await page.keyboard.press('Space');
  await expect(page.getByText(/1 of 3 permissions/)).toBeVisible();
  await expect(page.getByText('read:users', { exact: true })).toHaveCount(0);
  const group = page.getByRole('button', { name: 'Toggle write: group' });
  await page.keyboard.press('Tab'); // Clear filters
  await page.keyboard.press('Tab');
  await expect(group).toBeFocused();
  await page.keyboard.press('Space');
  await expect(group).toHaveAttribute('aria-expanded', 'false');
  await expect(page.getByText('write:users', { exact: true })).toHaveCount(0);
  await page.keyboard.press('Enter');
  await expect(group).toHaveAttribute('aria-expanded', 'true');
  await expect(page.getByText('write:users', { exact: true })).toBeVisible();
  await expect(group).toBeFocused();
});
