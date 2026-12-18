import { expect, test } from './helpers/fixtures';

test('invitations distinguishes denied directory access from a usable organization', async ({ page, projectEnv, seededSession }, testInfo) => {
  const keyMode = projectEnv.authMode === 'single_user';
  const seed = await seededSession.as(keyMode ? 'admin' : 'super_admin', keyMode ? 'single_user_admin' : 'jwt_admin');
  const directoryReads: number[] = [];
  let orgId = '';
  page.on('response', (response) => {
    const referer = response.request().headers().referer;
    if (referer && new URL(referer).pathname === '/invitations' && new URL(response.url()).pathname === '/api/proxy/admin/orgs') {
      directoryReads.push(response.status());
    }
  });

  if (keyMode) {
    const suffix = crypto.randomUUID();
    const organization = await page.request.post(`${projectEnv.apiBaseUrl}/api/v1/orgs`, {
      headers: { 'X-API-KEY': seed.users.admin.key },
      data: { name: `Invitation fixture ${suffix}`, slug: `invite-${suffix}` },
    });
    expect(organization.status()).toBe(201);
    const org = await organization.json();
    orgId = String(org.id);
    const created = await page.request.post(`${projectEnv.apiBaseUrl}/api/v1/orgs/${org.id}/invites`, {
      headers: { 'X-API-KEY': seed.users.admin.key },
      data: { role_to_grant: 'member', max_uses: 1, expiry_days: 1, allowed_email_domain: 'example.test' },
    });
    expect(created.ok()).toBe(true);
  }

  await page.goto('/invitations');
  if (keyMode) {
    await expect(page.getByRole('heading', { name: 'Organization Invitations' })).toBeVisible();
    await page.getByRole('combobox', { name: 'Organization' }).selectOption(orgId);
    const revoke = page.getByRole('button', { name: 'Revoke invite' }).first();
    await expect(revoke).toBeEnabled();
    await revoke.click();
    await page.getByRole('button', { name: 'Cancel' }).click();
    await expect(revoke).toBeEnabled();
    expect(directoryReads).toContain(200);
    return;
  }

  await expect(page.getByText('You do not have permission to access this page.')).toBeVisible();
  await expect(page.getByText('No Invitations', { exact: true })).toHaveCount(0);
  await page.waitForLoadState('networkidle');
  expect(directoryReads).toHaveLength(0);
  await testInfo.attach('directory-statuses', { body: JSON.stringify(directoryReads), contentType: 'application/json' });
});
