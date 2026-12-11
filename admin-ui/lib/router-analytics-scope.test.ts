/* @vitest-environment node */
import { expect, it, vi } from 'vitest';
import { requestJson } from './http';
import * as router from './router-analytics-client';

vi.mock('./http', async (original) => ({ ...await original<typeof import('./http')>(), requestJson: vi.fn() }));

it('forwards organization scope and abort signal on all router reads', async () => {
  const signal = new AbortController().signal;
  for (const load of Object.values(router)) {
    await load({ orgId: 23, signal });
  }
  expect(requestJson).toHaveBeenCalledTimes(10);
  for (const [url, options] of vi.mocked(requestJson).mock.calls) {
    expect(new URL(url, 'http://test.invalid').searchParams.get('org_id')).toBe('23');
    expect(options?.signal).toBe(signal);
  }
});
