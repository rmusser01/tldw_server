/* @vitest-environment node */
import { beforeEach, expect, it, vi } from 'vitest';
import { api } from './api-client';
import { requestJson } from './http';

vi.mock('./http', async (original) => ({ ...await original<typeof import('./http')>(), requestJson: vi.fn() }));
beforeEach(() => { vi.mocked(requestJson).mockClear(); });

it('uses the mounted Jobs router and preserves the scope and delete body', async () => {
  const scope = { domain: 'media exports', queue: 'default', job_type: 'render' };
  const policy = { ...scope, max_queue_latency_seconds: 5, max_duration_seconds: 60, enabled: true };
  await api.getJobSlaPolicies(scope);
  await api.createJobSlaPolicy(policy);
  await api.getJobSlaBreaches(scope);
  await api.deleteJobSlaPolicy(scope);
  await api.getJobAttachments(42, { domain: scope.domain });
  await api.addJobAttachment(42, { kind: 'log', content_text: 'fixture log' }, { domain: scope.domain });
  const calls = vi.mocked(requestJson).mock.calls;
  const urls = calls.map(([path]) => new URL(path, 'http://fixture.invalid'));
  expect(urls.map(url => url.pathname)).toEqual([
    '/jobs/sla/policies', '/jobs/sla/policy', '/jobs/sla/breaches',
    '/jobs/sla/policy', '/jobs/42/attachments', '/jobs/42/attachments',
  ]);
  expect(Object.fromEntries(urls[0].searchParams)).toEqual(scope);
  expect(Object.fromEntries(urls[2].searchParams)).toEqual(scope);
  expect(calls[1][1]).toMatchObject({ method: 'POST', body: JSON.stringify(policy) });
  expect(calls[3][1]).toMatchObject({ method: 'DELETE', body: JSON.stringify(scope) });
  expect(urls[4].searchParams.get('domain')).toBe(scope.domain);
  expect(calls[5][1]).toMatchObject({ method: 'POST', body: JSON.stringify({ kind: 'log', content_text: 'fixture log' }) });
  expect(urls[5].searchParams.get('domain')).toBe(scope.domain);
});
