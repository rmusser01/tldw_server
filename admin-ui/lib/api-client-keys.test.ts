import { afterEach, expect, it, vi } from 'vitest';
import { api } from './api-client';
import * as http from './http';

afterEach(() => vi.restoreAllMocks());

it('rotates with the required JSON body and passes the one-time response to the caller', async () => {
  const request = vi.spyOn(http, 'requestJson').mockResolvedValue({ id: '99', key: 'disposable-value' });
  const result = await api.rotateApiKey('7', '19');
  expect(request).toHaveBeenCalledWith('/admin/users/7/api-keys/19/rotate', { method: 'POST', body: '{}' });
  expect(typeof result.key).toBe('string');
});

it('uses real org-manager and personal admin routes and filters to safe scoped metadata', async () => {
  const read = vi.spyOn(http, 'requestJson');
  read.mockResolvedValueOnce({ items: [{ scope_type: 'org', scope_id: 9, provider: 'openai', key_hint: 'hint', last_used_at: null }] });
  expect(await api.getOrgByokKeys('9')).toEqual([{ provider: 'openai', key_hint: 'hint', last_used_at: null }]);
  expect(read.mock.calls[0][0]).toBe('/orgs/9/keys/shared');
  read.mockResolvedValueOnce({ items: [{ scope_type: 'org', scope_id: 99, provider: 'openai' }] });
  await expect(api.getOrgByokKeys('9')).rejects.toThrow(/scope/i);
  read.mockResolvedValueOnce({ user_id: 41, items: [{ provider: 'openai', key_hint: 'hint' }] });
  expect((await api.getUserByokKeys('41'))[0].provider).toBe('openai');
  expect(read.mock.calls[2][0]).toBe('/admin/keys/users/41');
  read.mockResolvedValueOnce({ user_id: 9, items: [] });
  await expect(api.getUserByokKeys('41')).rejects.toThrow(/scope/i);
  read.mockResolvedValue({});
  await api.deleteUserByokKey('41', 'example/provider');
  expect(read.mock.calls.at(-1)?.[0]).toBe('/admin/keys/users/41/example%2Fprovider');
  await api.createOrgByokKey('9', { provider: 'openai', api_key: 'fixture' });
  expect(read.mock.calls.at(-1)?.[0]).toBe('/orgs/9/keys/shared');
  await api.deleteOrgByokKey('9', 'openai');
  expect(read.mock.calls.at(-1)?.[0]).toBe('/orgs/9/keys/shared/openai');
});

it('serializes the exact allowed endpoints when issuing a virtual key', async () => {
  const request = vi.spyOn(http, 'requestJson').mockResolvedValue({ id: 75, key: 'fixture-issued' });
  await api.createUserVirtualKey('7', { name: 'Chat only', allowed_endpoints: ['chat.completions'] });
  expect(request).toHaveBeenCalledWith('/admin/users/7/virtual-keys', {
    method: 'POST',
    body: JSON.stringify({ name: 'Chat only', allowed_endpoints: ['chat.completions'] }),
  });
});
