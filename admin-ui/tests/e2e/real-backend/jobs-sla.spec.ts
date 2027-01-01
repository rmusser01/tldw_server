import { expect, test } from './helpers/fixtures';
import { postAdminE2EJson } from './helpers/admin-e2e-support';

type JobFixture = { job_id: number; domain: string; queue: string; job_type: string };

test('manages an SLA policy and reads the selected job attachment through the authenticated proxy', async (
  { page, seededSession, projectEnv },
) => {
  test.setTimeout(120_000);
  await seededSession.as('admin', projectEnv.authMode === 'single_user' ? 'single_user_admin' : 'jwt_admin');
  const fixture = await postAdminE2EJson<JobFixture>(projectEnv.apiBaseUrl, '/api/v1/test-support/admin-e2e/prepare-jobs-sla');
  const { job_id: jobId, ...scope } = fixture;
  const attachment = `Fixture receipt for ${fixture.job_type}`;
  const proxy = async (method: string, resource: string, body?: unknown) => page.evaluate(async (call) => {
    const response = await fetch(`/api/proxy/jobs/${call.resource}`, {
      method: call.method, credentials: 'include',
      ...(call.body === undefined ? {} : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(call.body) }),
    });
    return { status: response.status, data: await response.json() };
  }, { method, resource, body });
  const applyScope = async () => {
    await page.locator('#jobs-domain').fill(scope.domain);
    await page.locator('#jobs-queue').fill(scope.queue);
    await page.locator('#jobs-type').fill(scope.job_type);
    await page.getByRole('button', { name: /^apply(?: filters)?$/i }).click();
    await expect(page.getByRole('row').filter({ has: page.getByRole('button', { name: 'View' }) })
      .filter({ hasText: scope.job_type })).toBeVisible();
  };

  let deleted = false;
  try {
    await page.goto('/jobs');
    await applyScope();
    const appended = await proxy('POST', `${jobId}/attachments?domain=${encodeURIComponent(scope.domain)}`, {
      kind: 'log', content_text: attachment,
    });
    expect(appended.status).toBe(200);
    await page.getByRole('button', { name: 'New Policy' }).click();
    await expect(page.locator('#sla-domain')).toHaveValue(scope.domain);
    await expect(page.locator('#sla-queue')).toHaveValue(scope.queue);
    await expect(page.locator('#sla-job-type')).toHaveValue(scope.job_type);
    await page.locator('#sla-max-wait').fill('0');
    await page.locator('#sla-max-processing').fill('90');
    await page.getByRole('button', { name: 'Create Policy' }).click();
    await expect(page.getByRole('button', { name: 'Delete policy' })).toBeVisible();
    await page.reload();
    await applyScope();
    const policy = page.getByRole('row').filter({ has: page.getByRole('button', { name: 'Delete policy' }) });
    await expect(policy).toContainText(scope.job_type);
    await expect(page.getByTestId(`sla-breach-badge-${jobId}`)).toBeVisible();
    await page.getByRole('button', { name: 'View', exact: true }).click();
    await expect(page.getByRole('dialog')).toContainText(attachment);
    await page.keyboard.press('Escape');
    await policy.getByRole('button', { name: 'Delete policy' }).click();
    await page.getByRole('button', { name: 'Delete', exact: true }).click();
    await expect(policy).toHaveCount(0);
    const stored = await proxy('GET', `sla/policies?${new URLSearchParams(scope)}`);
    expect(stored).toEqual({ status: 200, data: [] });
    deleted = true;
  } finally {
    if (!deleted) await proxy('DELETE', 'sla/policy', scope);
    await proxy('POST', 'batch/cancel', { ...scope, job_id: jobId });
  }
});
