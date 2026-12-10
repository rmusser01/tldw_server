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
