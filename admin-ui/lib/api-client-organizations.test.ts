import { afterEach, describe, expect, it, vi } from 'vitest';
import { api } from './api-client';
import * as http from './http';

afterEach(() => vi.restoreAllMocks());

describe('organization directory', () => {
  it('reads every authorized page for selectors, retaining the search on subsequent requests', async () => {
    const first = Array.from({ length: 100 }, (_, i) => ({ id: i + 1, name: `Org ${i + 1}` }));
    const last = [{ id: 101, name: 'Final', slug: 'org-final' }];
    const request = vi.spyOn(http, 'requestJson').mockImplementation(async (path) => {
      const query = new URL(path, 'http://test').searchParams;
      expect(query.get('q')).toBe('org');
      const offset = Number(query.get('offset'));
      const items = offset === 0 ? first : last;
      return { items, total: 101, offset, limit: 100, has_more: offset === 0, next_offset: offset === 0 ? 100 : null };
    });
    expect(await api.getOrganizations({ q: 'org' })).toEqual([...first, ...last]);
    expect(request).toHaveBeenCalledTimes(2);
  });

  it('retains authoritative totals when the table requests just one window', async () => {
    const items = [{ id: 101, name: 'Selected' }];
    vi.spyOn(http, 'requestJson').mockResolvedValue({ items, total: 101, offset: 100, limit: 20 });
    expect(await api.getOrganizationsPage({ offset: '100', limit: '20' })).toMatchObject({ items, total: 101 });
  });

  it.each([{ data: [] }, { data: { items: [], total: 0, offset: 0, limit: 100 } }])('handles empty and legacy directory responses', async ({ data }) => {
    const request = vi.spyOn(http, 'requestJson').mockResolvedValue(data);
    expect(await api.getOrganizations()).toEqual([]);
    expect(request).toHaveBeenCalledTimes(1);
  });

  it('retains a legacy array of authorized organizations', async () => {
    const items = [{ id: 4, name: 'Red' }, { id: 8, name: 'Blue' }];
    vi.spyOn(http, 'requestJson').mockResolvedValue(items);
    expect(await api.getOrganizations()).toEqual(items);
  });
});
