import { expect, test } from '@playwright/test';
import { installAdminApiRoutes, installLoginRoutes } from './smoke-helpers';

test('supports password login and MFA challenge completion', async ({ page }) => {
  await installAdminApiRoutes(page);
  await installLoginRoutes(page);

  await page.goto('/login?redirectTo=%2Fusers%2F42');
  await page.getByLabel(/username or email/i).fill('admin');
  await page.getByLabel(/^password$/i).fill('AdminPass123!');
  await page.getByRole('button', { name: /sign in/i }).click();

  await expect(page.getByLabel(/verification code/i)).toBeVisible();
  await page.getByLabel(/verification code/i).fill('123456');
  await page.getByRole('button', { name: /verify mfa/i }).click();

  await expect(page).toHaveURL(/\/users\/42$/);
  await expect(page.getByRole('button', { name: 'Reset Password' })).toBeVisible();
});

test.describe('before hydration', () => {
  test.use({ javaScriptEnabled: false });

  for (const submit of ['click', 'Enter'] as const) {
    test(`a native sign-in submit (${submit}) keeps the credentials out of the URL`, async ({ page }) => {
      test.setTimeout(240_000);
      await installAdminApiRoutes(page);
      await installLoginRoutes(page);

      await page.goto('/login', { timeout: 180_000 });
      await page.getByLabel(/username or email/i).fill('admin');
      const password = page.getByLabel(/^password$/i);
      await password.fill('AdminPass123!');
      const navigation = page.waitForRequest(
        (r) => r.isNavigationRequest() && new URL(r.url()).pathname === '/login',
      );
      if (submit === 'click') {
        await page.getByRole('button', { name: /sign in/i }).click();
      } else {
        await password.press('Enter');
      }
      const request = await navigation;
      expect(request.method()).toBe('POST');
      expect(new URL(request.url()).search).toBe('');
      await page.waitForLoadState();
      expect(new URL(page.url()).search).toBe('');
    });
  }
});
