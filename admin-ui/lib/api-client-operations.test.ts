import { afterEach, expect, it, vi } from 'vitest';
import { api } from './api-client';

afterEach(() => vi.unstubAllGlobals());

it('posts Kanban optimization to the scoped action endpoint', async () => {
  const receipt = { user_id: 42, action: 'optimize', status: 'ok' };
  const fetch = vi.fn().mockResolvedValue(Response.json(receipt));
  vi.stubGlobal('fetch', fetch);
  expect(await api.runKanbanFtsMaintenance(42)).toEqual(receipt);
  expect(fetch).toHaveBeenCalledExactlyOnceWith('/api/proxy/admin/kanban/fts/optimize?user_id=42',
    expect.objectContaining({ method: 'POST', credentials: 'include' }));
});

it.each([
  { reason: 'Operator confirmed the recovery', admin_password: 'fixture-admin-password' },
  { reason: 'Operator confirmed the recovery' },
])('posts the unlock audit payload to the selected user', async (credentials) => {
  const fetch = vi.fn().mockResolvedValue(Response.json({ unlocked: true }));
  vi.stubGlobal('fetch', fetch);

  await expect(api.securityUnlockUser('42', credentials)).resolves.toEqual({ unlocked: true });
  expect(fetch).toHaveBeenCalledExactlyOnceWith('/api/proxy/admin/users/42/security-unlock', expect.objectContaining({
    method: 'POST',
    credentials: 'include',
    body: JSON.stringify(credentials),
  }));
});
