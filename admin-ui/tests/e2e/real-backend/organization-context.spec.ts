import type { Page } from '@playwright/test';
import { runFixture } from './helpers/local-fixture';
import { shouldManageBackend } from './helpers/project-env';
import type { SeededSession } from './helpers/session';
import { expect, test } from './helpers/fixtures';

test('budget scope survives a late response and clears for a different role', async ({
  page, projectEnv, seededSession,
}) => {
  test.skip(projectEnv.authMode !== 'multi_user', 'Requires separate platform roles');
  test.skip(!shouldManageBackend(projectEnv.projectName), 'Requires the local Playwright fixture');
  await seededSession.seed();
  await runFixture(projectEnv, 'organization_role.py', 'enable');
  try {
    await exerciseScope(page, seededSession);
  } finally {
    await runFixture(projectEnv, 'organization_role.py', 'restore');
  }

  // Reauthenticate the same owner after the platform role was withdrawn.
  await seededSession.as('owner');
  await page.goto('/budgets');
  await expect(page.getByText('You do not have permission to access this page.')).toBeVisible();
  await expect(page.getByTestId('org-context-banner')).toHaveCount(0);
  await expect(page.locator('[data-testid^="budget-edit-"]')).toHaveCount(0);
});

async function exerciseScope(page: Page, seededSession: SeededSession) {
  const seed = await seededSession.as('owner');
  const capabilities = await page.request.get('/api/proxy/users/me/capabilities');
  expect((await capabilities.json()).can_access_admin).toBe(true);
  const first = seed.fixtures.organizations?.[0];
  if (!first) throw new Error('Missing seeded organization');

  const slug = 'budget-' + crypto.randomUUID();
  const created = await page.request.post('/api/proxy/orgs', { data: { name: slug, slug } });
  expect(created.status()).toBe(201);
  const second = await created.json();

  await page.goto('/budgets');
  const banner = page.getByTestId('org-context-banner');
  const firstRow = page.getByTestId(`budget-edit-${first.id}`);
  const secondRow = page.getByTestId(`budget-edit-${second.id}`);
  await expect(firstRow).toBeVisible();
  await expect(secondRow).toBeVisible();

  // Hold the actual A response until B renders. The browser may abort A on unmount.
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  let ready!: (status: number) => void;
  const pending = new Promise<number>((resolve) => { ready = resolve; });
  await page.route((url) => url.pathname === '/api/proxy/admin/budgets'
    && url.searchParams.get('org_id') === String(first.id), async (route) => {
    const response = await route.fetch();
    ready(response.status());
    await gate;
    await route.fulfill({ response });
  });
  try {
    await page.getByRole('button', { name: 'All Organizations' }).click();
    await page.getByRole('menuitem', { name: first.name }).click();
    expect(await pending).toBe(200);
    await page.getByRole('button', { name: first.name }).click();
    await page.getByRole('menuitem', { name: slug }).click();
    await expect(banner).toContainText(slug);
    await expect(secondRow).toBeVisible();
    await expect(firstRow).toHaveCount(0);
  } finally {
    release();
    await page.unrouteAll({ behavior: 'wait' });
  }
  await expect(secondRow).toBeVisible();
  await expect(firstRow).toHaveCount(0);
  await page.reload();
  await expect(banner).toContainText(slug);
  await expect(secondRow).toBeVisible();
  await expect(firstRow).toHaveCount(0);

  await page.getByRole('button', { name: 'Logout' }).click();
  await expect(page).toHaveURL(/\/login/);
}
