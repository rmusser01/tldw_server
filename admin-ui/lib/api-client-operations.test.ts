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
