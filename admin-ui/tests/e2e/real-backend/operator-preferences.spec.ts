import { expect, test } from './helpers/fixtures';

test('saved views and organization selection belong to one operator login', async ({ page, projectEnv, seededSession }) => {
  test.skip(projectEnv.authMode !== 'multi_user', 'Requires two accounts in one browser.');
  await seededSession.as('admin');
  const suffix = crypto.randomUUID();
  const organization = await page.request.post('/api/proxy/orgs', { data: { name: `Preferences ${suffix}`, slug: `prefs-${suffix}` } });
  expect(organization.status()).toBe(201);
  await page.goto('/users');
  await page.getByRole('button', { name: 'Save view', exact: true }).click();
  const dialog = page.getByRole('dialog', { name: 'Save view' });
  const viewName = `Operator A ${suffix}`;
  await dialog.getByLabel('View name').fill(viewName);
  await dialog.getByRole('button', { name: 'Save view' }).click();
  await page.reload();
  await expect(page.getByRole('option', { name: viewName })).toBeAttached();
  const orgKey = await page.evaluate(() => Object.keys(localStorage).find(k => k.endsWith('_selectedOrgId')));
  expect(orgKey).toBeTruthy();
  await page.getByRole('button', { name: 'Logout', exact: true }).click();
  await page.waitForURL('**/login**');
  await seededSession.as('non_admin');
  expect(await page.evaluate(({ viewName, orgKey }) => ({
    oldOrg: localStorage.getItem(orgKey), oldView: Object.values(localStorage).some(value => value.includes(viewName)),
  }), { viewName, orgKey: orgKey! })).toEqual({ oldOrg: null, oldView: false });
});
