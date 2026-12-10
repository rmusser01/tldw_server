import type { Page } from '@playwright/test';
import { expect, test } from './helpers/fixtures';
import { getFixturePassword } from './helpers/fixture-secrets';

test.use({ trace: 'off', screenshot: 'off', video: 'off' });

async function openOrgKeys(page: Page, orgId: string) {
  await page.goto('/providers');
  await page.getByRole('tab', { name: 'Org BYOK' }).click();
  await page.getByLabel('Organization', { exact: true }).selectOption(orgId);
}

async function openPersonalKeys(page: Page, username: string) {
  await page.goto('/providers');
  await page.getByRole('tab', { name: 'User BYOK' }).click();
  await page.getByPlaceholder('Search by username or email').fill(username);
  await page.getByRole('tabpanel').getByRole('button').filter({ has: page.getByText(username, { exact: true }) }).click();
}

test('org details, Providers and BYOK agree on the same organization and personal key changes survive reload', async ({ page, projectEnv, seededSession }) => {
  const keyMode = projectEnv.authMode === 'single_user';
  const seed = await seededSession.as('admin', keyMode ? 'single_user_admin' : 'jwt_admin');
  const directory = await page.request.get('/api/proxy/admin/orgs?limit=1&offset=0');
  expect(directory.status()).toBe(200);
  if (!(await directory.json()).items.length) {
    const slug = 'provider-' + crypto.randomUUID();
    const organization = await page.request.post('/api/proxy/orgs', { data: { name: slug, slug } });
    expect(organization.status()).toBe(201);
  }
  // Use the organization named by the shell, which can already contain earlier fixtures.
  await page.goto('/byok');
  const sharedCard = page.locator('.bg-card').filter({ has: page.getByRole('heading', { name: 'Organization Provider Keys' }) });
  await sharedCard.getByRole('button', { name: 'Add Key', exact: true }).click();
  const target = sharedCard.getByText(/Add provider key for .*\(organization \d+\)/);
  await expect(target).toBeVisible();
  const id = (await target.innerText()).match(/\(organization (\d+)\)/)?.[1];
  if (!id) throw new Error('Shared key form did not identify its target organization');
  const detailPath = '/organizations/' + id + '?tab=keys';
  const apiKey = () => 'sk-' + crypto.randomUUID();
  const actor = await page.request.get('/api/proxy/admin/users/' + seed.users.admin.id);
  expect(actor.status()).toBe(200);
  const username = (await actor.json()).username as string;
  const personalKey = await page.request.post('/api/proxy/users/keys', { data: { provider: 'anthropic', api_key: apiKey() } });
  expect(personalKey.status()).toBe(200);

  await page.goto(detailPath);
  await page.getByRole('button', { name: 'Add Key', exact: true }).click();
  const dialog = page.getByRole('dialog');
  await dialog.getByLabel('Provider', { exact: true }).selectOption('openai');
  await dialog.getByLabel('API Key', { exact: true }).fill(apiKey());
  await dialog.getByRole('button', { name: 'Add Key' }).click();
  await expect(page.getByRole('row').filter({ hasText: 'openai' })).toBeVisible();

  await openOrgKeys(page, id);
  await expect(page.getByRole('button', { name: 'Revoke openai' })).toBeVisible();
  await page.getByRole('button', { name: 'Add key', exact: true }).click();
  await page.getByLabel('Provider name').fill('anthropic');
  await page.getByLabel('Provider API key').fill(apiKey());
  await page.getByRole('button', { name: 'Save key' }).click();
  await expect(page.getByRole('button', { name: 'Revoke anthropic' })).toBeVisible();

  await page.goto('/byok');
  await page.reload();
  await expect(sharedCard.getByText('openai', { exact: true })).toBeVisible();
  await expect(sharedCard.getByText('anthropic', { exact: true })).toBeVisible();

  await openOrgKeys(page, id);
  await page.getByRole('button', { name: 'Revoke anthropic' }).click();
  await dialog.getByLabel('Reason').fill('Disposable provider verification');
  if (!keyMode) await dialog.getByLabel('Current password').fill(getFixturePassword('admin'));
  await dialog.getByRole('button', { name: 'Revoke', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Revoke openai' })).toBeEnabled();
  await expect(page.getByRole('button', { name: 'Revoke anthropic' })).toHaveCount(0);

  await page.goto(detailPath);
  await expect(page.getByRole('row').filter({ hasText: 'anthropic' })).toHaveCount(0);
  await page.getByRole('row').filter({ hasText: 'openai' }).getByRole('button', { name: 'Remove API key' }).click();
  await dialog.getByRole('button', { name: 'Remove', exact: true }).click();
  await expect(page.getByText(/No provider keys configured/)).toBeVisible();
  await page.goto('/byok');
  await page.reload();
  await expect(sharedCard.getByText(/No organization-level provider keys configured/)).toBeVisible();

  await openPersonalKeys(page, username);
  await expect(page.getByRole('button', { name: 'Add key', exact: true })).toHaveCount(0);
  await page.getByRole('button', { name: 'Revoke anthropic' }).click();
  await dialog.getByRole('button', { name: 'Revoke', exact: true }).click();
  await expect(page.getByText('No personal provider keys.')).toBeVisible();
  await openPersonalKeys(page, username);
  await expect(page.getByText('No personal provider keys.')).toBeVisible();
});
