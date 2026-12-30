import { randomUUID } from 'node:crypto';
import type { Page } from '@playwright/test';

import { runFixture } from './helpers/local-fixture';
import { expect, test } from './helpers/fixtures';
import { shouldManageBackend, type RealBackendProjectEnv } from './helpers/project-env';

type Job = { id: number; domain: string; job_type: string };
type Index = { digest: string; titles: string[] };

// Only the managed local SQLite backend shares its disposable stores with this process.
test.beforeEach(({ projectEnv }) => {
  test.skip(!shouldManageBackend(projectEnv.projectName) || !!process.env.JOBS_DB_URL,
    'Requires the Playwright-managed SQLite fixture');
});

async function fixture<T>(project: RealBackendProjectEnv, ...args: string[]): Promise<T> {
  const stdout = await runFixture(project, 'jobs_maintenance.py', ...args);
  return JSON.parse(stdout.trim().split('\n').at(-1)!);
}

test('retrying the same failed job from two tabs commits once and leaves the other domain untouched', async (
  { page, projectEnv, seededSession },
) => {
  await seededSession.as('admin', projectEnv.authMode === 'single_user' ? 'single_user_admin' : 'jwt_admin');
  const [target, control] = await fixture<Job[]>(projectEnv, 'jobs', randomUUID());
  const row = (tab: Page, job: Job) => tab.getByRole('row')
    .filter({ has: tab.getByRole('button', { name: 'View', exact: true }) })
    .filter({ hasText: job.job_type }).filter({ hasText: job.domain });
  const stored = async (job: Job, status: string) => {
    const response = await page.request.get(`/api/proxy/jobs/${job.id}?domain=${job.domain}`);
    expect(response.status()).toBe(200);
    expect(await response.json()).toMatchObject({ ...job, status });
  };
  const stale = await page.context().newPage();
  for (const tab of [page, stale]) {
    await tab.goto('/jobs');
    await tab.locator('#jobs-type').fill(target.job_type);
    await tab.getByRole('button', { name: /^apply(?: filters)?$/i }).click();
    await expect(row(tab, control)).toContainText('failed');
    await row(tab, target).getByRole('button', { name: 'Retry job' }).click();
    await expect(tab.getByRole('dialog')).toContainText(`Retry job ${target.id} in ${target.domain}?`);
  }
  for (const [tab, affected] of [[page, 1], [stale, 0]] as const) {
    const retry = tab.waitForResponse('**/api/proxy/jobs/retry-now');
    await tab.getByRole('dialog').getByRole('button', { name: 'Retry job' }).click();
    const response = await retry;
    expect(response.request().postDataJSON()).toEqual({
      domain: target.domain, job_id: target.id, only_failed: true, dry_run: false,
    });
    expect(response.status()).toBe(200);
    expect(await response.json()).toEqual({ affected });
    await expect(tab.getByText(affected ? 'Job retried' : 'No change', { exact: true })).toBeVisible();
    await expect(row(tab, target)).toContainText('queued');
    await stored(target, 'queued');
    await stored(control, 'failed');
  }
  await row(page, target).getByRole('button', { name: 'Cancel job' }).click();
  await page.getByRole('dialog').getByRole('button', { name: 'Cancel job' }).click();
  await expect(row(page, target)).toContainText('cancelled');
  await stored(target, 'cancelled');
  await stored(control, 'failed');
});

test('Kanban optimization can be cancelled, retargeted and repeated without changing the other index', async (
  { page, projectEnv, seededSession },
) => {
  test.skip(projectEnv.authMode !== 'multi_user', 'Needs two distinct maintenance targets');
  const { users } = await seededSession.as('admin');
  const control = users.non_admin;
  const target = users.requester;
  const args = [randomUUID().replaceAll('-', ''), String(control.id), String(target.id)];
  const [untouched, before] = await fixture<Index[]>(projectEnv, 'cards', ...args);
  const picker = page.getByRole('textbox', { name: 'Kanban user' });
  const run = page.getByRole('button', { name: 'Run Maintenance' });
  const dialog = page.getByRole('dialog', { name: 'Optimize Kanban index' });
  const select = async (user: typeof target) => {
    await picker.fill(user.username);
    await page.getByRole('button').filter({ hasText: user.email }).click();
    await expect(run).toBeEnabled();
  };
  const writes: string[] = [];
  page.on('request', request => {
    const url = new URL(request.url());
    if (request.method() === 'POST' && url.pathname.includes('/kanban/fts/')) {
      writes.push(url.pathname + url.search);
    }
  });
  await page.goto('/data-ops');
  await expect(run).toBeDisabled();
  await select(control);
  await run.click();
  await expect(dialog).toContainText(`${control.username} (user ID ${control.id})`);
  await dialog.getByRole('button', { name: 'Cancel', exact: true }).click();
  await page.getByRole('button', { name: 'Clear selected user' }).click();
  await expect(run).toBeDisabled();
  expect(writes).toEqual([]);
  await select(target);

  const path = `/api/proxy/admin/kanban/fts/optimize?user_id=${target.id}`;
  for (const attempt of [1, 2]) {
    await run.click();
    await expect(dialog).toContainText(`${target.username} (user ID ${target.id})`);
    const optimized = page.waitForResponse(path);
    await dialog.getByRole('button', { name: 'Optimize index' }).click();
    const response = await optimized;
    expect(response.status()).toBe(200);
    expect(await response.json()).toEqual({ user_id: target.id, action: 'optimize', status: 'ok' });
    await expect(page.getByText(`Optimized the Kanban index for user ID ${target.id}.`).first()).toBeVisible();
    expect(writes).toEqual(Array(attempt).fill(path));
    const [other, after] = await fixture<Index[]>(projectEnv, 'read', ...args);
    expect(other).toEqual(untouched);
    expect(after.digest).not.toEqual(before.digest);
    expect(after.titles).toEqual(before.titles);
  }
});
