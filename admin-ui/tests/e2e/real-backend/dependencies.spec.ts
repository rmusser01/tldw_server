import { expect, test } from './helpers/fixtures';

test.describe('Dependencies', () => {
  test('navigates to dependencies page and shows heading', async ({ page, seededSession }, testInfo) => {
    test.skip(
      testInfo.project.name !== 'chromium-real-jwt',
      'Dependencies smoke tests only run in the multi-user JWT project',
    );

    await seededSession.as('admin', 'jwt_admin');
    await page.goto('/dependencies');
    await expect(page.getByRole('heading', { name: /external dependencies/i })).toBeVisible();
  });

  test('shows every system dependency and its measured status', async ({ page, seededSession, projectEnv }) => {
    await seededSession.as('admin', projectEnv.authMode === 'single_user' ? 'single_user_admin' : 'jwt_admin');
    const dependencyRead = page.waitForResponse((response) =>
      new URL(response.url()).pathname === '/api/proxy/admin/dependencies' && response.request().method() === 'GET');
    await page.goto('/dependencies');
    const response = await dependencyRead;
    expect(response.ok()).toBe(true);
    const { items } = await response.json() as { items: { name: string; status: string }[] };
    const { normalizeDashboardHealthStatus } = await import('../../../lib/dashboard-health');
    for (const name of ['AuthNZ Database', 'ChaChaNotes', 'Workflows Engine', 'Embeddings Service', 'Metrics Registry']) {
      const item = items.find((dependency) => dependency.name === name);
      expect(item, name).toBeDefined();
      const status = normalizeDashboardHealthStatus(item!.status);
      const row = page.getByRole('row').filter({ has: page.getByRole('cell', { name, exact: true }) });
      await expect(row.getByRole('cell', { name: new RegExp(`^${status}$`, 'i') })).toBeVisible();
    }
  });

  test('renders LLM provider section', async ({ page, seededSession }, testInfo) => {
    test.skip(
      testInfo.project.name !== 'chromium-real-jwt',
      'Dependencies smoke tests only run in the multi-user JWT project',
    );

    await seededSession.as('admin', 'jwt_admin');
    await page.goto('/dependencies');

    // The LLM Provider Health Grid card should appear, or the page should show an error
    const hasProviders = await page.getByText(/llm provider health/i).count() > 0;
    const hasError = await page.locator('[role="alert"]').count() > 0;
    expect(hasProviders || hasError).toBeTruthy();
  });

  test('summary cards render', async ({ page, seededSession }, testInfo) => {
    test.skip(
      testInfo.project.name !== 'chromium-real-jwt',
      'Dependencies smoke tests only run in the multi-user JWT project',
    );

    await seededSession.as('admin', 'jwt_admin');
    await page.goto('/dependencies');

    // Summary stat cards should be present (System Components, Configured Providers, etc.)
    const hasSystemComponents = await page.getByText(/system components/i).count() > 0;
    const hasConfiguredProviders = await page.getByText(/configured providers/i).count() > 0;
    const hasError = await page.locator('[role="alert"]').count() > 0;
    expect(hasSystemComponents || hasConfiguredProviders || hasError).toBeTruthy();
  });
});
