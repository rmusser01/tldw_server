import { expect, test } from './helpers/fixtures';
import { postAdminE2EJson } from './helpers/admin-e2e-support';

type TriggerResponse = {
  ok: boolean;
  triggered_runs: number;
};

test.describe.configure({ mode: 'serial' });

test('creates a schedule and persists it across reload', async ({ backupsPage, projectEnv, seededSession }, testInfo) => {
  test.skip(testInfo.project.name !== 'chromium-real-jwt', 'Backup scheduling browser coverage only runs in the multi-user JWT project');

  await postAdminE2EJson(projectEnv.apiBaseUrl, '/api/v1/test-support/admin-e2e/reset');
  const seed = await seededSession.as('admin', 'dsr_jwt_admin');

  await backupsPage.gotoScheduleTab();
  await backupsPage.createSchedule({
    dataset: 'media',
    targetUsername: seed.users.requester.username,
    frequency: 'daily',
    timeOfDay: '02:00',
    retentionCount: 3,
  });
  await backupsPage.expectScheduleRow('media', `User #${seed.users.requester.id}`, 'Daily at 02:00 UTC');

  await backupsPage.reloadScheduleTab();
  await backupsPage.expectScheduleRow('media', `User #${seed.users.requester.id}`, 'Daily at 02:00 UTC');
});

test('scheduler trigger produces visible run metadata', async ({ backupsPage, projectEnv, seededSession }, testInfo) => {
  test.skip(testInfo.project.name !== 'chromium-real-jwt', 'Backup scheduling browser coverage only runs in the multi-user JWT project');

  await postAdminE2EJson(projectEnv.apiBaseUrl, '/api/v1/test-support/admin-e2e/reset');
  const seed = await seededSession.as('admin', 'dsr_jwt_admin');

  await backupsPage.gotoScheduleTab();
  const scheduleId = await backupsPage.createSchedule({
    dataset: 'chacha',
    targetUsername: seed.users.requester.username,
    frequency: 'daily',
    timeOfDay: '03:00',
    retentionCount: 5,
  });

  const trigger = await postAdminE2EJson<TriggerResponse>(
    projectEnv.apiBaseUrl,
    '/api/v1/test-support/admin-e2e/run-due-backup-schedules',
  );
  expect(trigger.ok).toBe(true);
  expect(trigger.triggered_runs).toBe(1);

  await backupsPage.reloadScheduleTab();
  await backupsPage.expectScheduleRunMetadata(scheduleId);
});

test('authnz schedule fails closed for a non-platform admin', async ({ backupsPage, projectEnv, seededSession }, testInfo) => {
  test.skip(testInfo.project.name !== 'chromium-real-jwt', 'Backup scheduling browser coverage only runs in the multi-user JWT project');

  await postAdminE2EJson(projectEnv.apiBaseUrl, '/api/v1/test-support/admin-e2e/reset');
  await seededSession.as('admin', 'jwt_admin');

  await backupsPage.gotoScheduleTab();
  const rejected = backupsPage.page.waitForResponse(response =>
    response.request().method() === 'POST' && response.url().endsWith('/api/proxy/admin/backup-schedules'));
  await backupsPage.submitSchedule({
    dataset: 'authnz',
    frequency: 'daily',
    timeOfDay: '04:00',
    retentionCount: 2,
  });
  const response = await rejected;
  expect(response.status()).toBe(403);
  expect((await response.json()).detail).toBe('platform_admin_required');
  await backupsPage.expectNoScheduleRow('authnz');
  await backupsPage.reloadScheduleTab();
  await backupsPage.expectNoScheduleRow('authnz');
});
