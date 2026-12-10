/* @vitest-environment node */
import { beforeEach, expect, it, vi } from 'vitest';
import { api } from './api-client';
import { requestJson } from './http';

vi.mock('./http', async (original) => ({ ...await original<typeof import('./http')>(), requestJson: vi.fn() }));

const rows = Array.from({ length: 103 }, (_, i) => ({ id: String(i), plan_id: i < 100 ? '10' : '20' }));
beforeEach(() => {
  vi.mocked(requestJson).mockReset();
  vi.mocked(requestJson).mockImplementation(async (path) => {
    const url = new URL(path, 'http://test.invalid');
    expect(url.pathname).toBe('/admin/billing/subscriptions');
    const offset = Number(url.searchParams.get('offset'));
    const limit = Number(url.searchParams.get('limit'));
    const plan = url.searchParams.get('plan_id');
    const matching = rows.filter(row => !plan || row.plan_id === plan);
    return { items: matching.slice(offset, offset+limit), total: matching.length };
  });
});

it('reads all pages for global counts and applies an exact plan filter for the impact preview', async () => {
  expect(await api.getSubscriptions()).toHaveLength(103);
  expect(requestJson).toHaveBeenCalledTimes(2);
  expect(await api.getSubscriptions({ plan_id: '20' })).toEqual(rows.slice(100));
});

it('reports an incomplete ledger response as unavailable', async () => {
  vi.mocked(requestJson).mockResolvedValue({ items: [], total: 12 });
  await expect(api.getSubscriptions()).rejects.toThrow(/incomplete/i);
});
