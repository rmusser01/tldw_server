import { expect, test } from './helpers/fixtures';

test('authorized admins reach registration through desktop and mobile navigation', async ({ page, projectEnv, seededSession }) => {
  const key = projectEnv.authMode === 'single_user';
  await seededSession.as('admin', key ? 'single_user_admin' : 'jwt_admin');
  for (const width of [1280, 390]) {
    await page.setViewportSize({ width, height: 900 });
    await page.goto('/');
    if (width < 1024) await page.getByRole('button', { name: 'Open navigation menu' }).click();
    const search = page.getByRole('textbox', { name: 'Find navigation page' });
    const integrationsToggle = page.getByRole('button', { name: 'Integrations' });
    if ((await integrationsToggle.getAttribute('aria-expanded')) === 'false') {
      await integrationsToggle.click();
    }
    await expect(page.getByRole('link', { name: 'Webhooks', exact: true })).toHaveCount(1);
    await expect(page.getByRole('link', { name: 'Registration Codes', exact: true })).toHaveCount(1);
    await search.fill('hooks');
    await page.getByRole('link', { name: 'Webhooks', exact: true }).focus();
    await page.keyboard.press('Enter');
    await expect(page).toHaveURL(/\/webhooks$/);
    await page.goto('/');
    if (width < 1024) await page.getByRole('button', { name: 'Open navigation menu' }).click();
    await search.fill('codes');
    const link = page.getByRole('link', { name: 'Registration Codes', exact: true });
    await link.focus();
    await page.keyboard.press('Enter');
    await expect(page.getByRole('heading', { name: 'Registration Codes', exact: true, level: 1 })).toBeVisible();
    await expect(page.getByRole('button', { name: 'New Code' })).toBeEnabled();
  }
  for (const route of ['registration-settings', 'registration-codes']) {
    expect((await page.request.get(`/api/proxy/admin/${route}`)).status()).toBe(200);
  }
});

test('an elevated display label and a non-admin cannot enter registration or the admin catalog', async ({ page, projectEnv, seededSession }) => {
  test.skip(projectEnv.authMode !== 'multi_user', 'Uses two distinct JWT principals.');
  for (const alias of ['super_admin', 'non_admin'] as const) {
    await seededSession.as(alias);
    await page.goto('/');
    await expect(page.getByRole('textbox', { name: 'Find navigation page' }).or(
      page.getByText('You do not have permission to access this page.'),
    )).toBeVisible();
    await expect(page.getByRole('link', { name: 'Registration Codes', exact: true })).toHaveCount(0);
    await expect(page.getByRole('link', { name: 'Organizations', exact: true })).toHaveCount(0);
    const caps = await page.request.get('/api/proxy/users/me/capabilities');
    expect((await caps.json()).can_access_admin).toBe(false);
    expect((await page.request.get('/api/proxy/admin/registration-settings')).status()).toBe(403);
    await page.goto('/users/registration');
    await expect(page.getByText('You do not have permission to access this page.')).toBeVisible();
    await expect(page.getByRole('button', { name: 'New Code' })).toHaveCount(0);
  }
});
