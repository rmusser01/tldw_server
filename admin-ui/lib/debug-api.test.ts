import { expect, it, vi } from 'vitest';
import { api } from './api-client';
import { requestJson } from './http';

vi.mock('./http', async (original) => ({ ...await original<typeof import('./http')>(), requestJson: vi.fn() }));

it('sends the diagnostic subject and synthetic token in POST bodies to the admin routes', async () => {
  await api.debugResolvePermissions(17);
  await api.debugValidateToken('synthetic-token');
  expect(vi.mocked(requestJson).mock.calls).toEqual([
    ['/admin/debug/resolve-permissions', { method: 'POST', body: JSON.stringify({ user_id: 17 }) }],
    ['/admin/debug/validate-token', { method: 'POST', body: JSON.stringify({ token: 'synthetic-token' }) }],
  ]);
});
