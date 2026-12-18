import { beforeEach, describe, expect, it, vi } from 'vitest';
import { api } from './api-client';
import { requestJson } from './http';

vi.mock('./http', async (importOriginal) => ({
  ...await importOriginal<typeof import('./http')>(), requestJson: vi.fn(),
}));

const request = vi.mocked(requestJson);
beforeEach(() => request.mockReset());

describe('Resource Governor API', () => {
  it('reads complete policy records with the revision from the same database read', async () => {
    const row = { id: 'chat.fixture', version: 2, payload: { requests: { rpm: 2.5 } } };
    request.mockResolvedValueOnce({ store: 'db', version: 5, policies: {} })
      .mockResolvedValueOnce({ items: [row] });
    expect(await api.getResourceGovernorPolicy()).toEqual({ store: 'db', version: 5, items: [row] });
    expect(request.mock.calls.map(([path]) => path)).toEqual([
      '/resource-governor/policy?include=full', '/resource-governor/policies?include_payload=true',
    ]);
    await api.updateResourceGovernorPolicy(row.id, { payload: row.payload, mode: 'update', version: row.version });
    expect(request).toHaveBeenLastCalledWith('/resource-governor/policy/chat.fixture', {
      method: 'PUT', body: JSON.stringify({ payload: row.payload, mode: 'update', version: 2 }),
    });
    await api.deleteResourceGovernorPolicy(row.id, row.version);
    expect(request).toHaveBeenLastCalledWith('/resource-governor/policy/chat.fixture?version=2', { method: 'DELETE' });
  });

  it('reads active file documents without consulting the writable database', async () => {
    request.mockResolvedValue({ store: 'file', version: 8, policies: { 'file.policy': { scopes: ['user'] } } });
    expect(await api.getResourceGovernorPolicy()).toEqual({
      store: 'file', version: 8, items: [{ id: 'file.policy', version: null, payload: { scopes: ['user'] } }],
    });
    expect(request).toHaveBeenCalledTimes(1);
  });
});
