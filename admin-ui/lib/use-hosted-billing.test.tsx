import { act, renderHook, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { api } from './api-client';
import { useHostedBillingCapabilities } from './use-hosted-billing';
import type { HostedBillingCapabilities } from '@/types';

vi.mock('./api-client', () => ({ api: { getHostedBillingCapabilities: vi.fn() } }));

const supported: HostedBillingCapabilities = {
  plans_read: true, plans_create: false, plans_update: false, plans_delete: false,
  features_read: false, features_update: false, checkout: false,
};

afterEach(() => {
  document.cookie = 'admin_session=; path=/; max-age=0';
  vi.resetAllMocks();
});

it('shares a pending read within one login and starts a fresh read for the next login', async () => {
  let settleFirst!: (value: HostedBillingCapabilities) => void;
  vi.mocked(api.getHostedBillingCapabilities)
    .mockImplementationOnce(() => new Promise(resolve => { settleFirst = resolve; }))
    .mockRejectedValueOnce(new Error('Permission denied'));
  document.cookie = 'admin_session=12345678-0000-4000-8000-000000000001; path=/';
  const sidebar = renderHook(() => useHostedBillingCapabilities(true));
  const page = renderHook(() => useHostedBillingCapabilities(true));
  expect(api.getHostedBillingCapabilities).toHaveBeenCalledTimes(1);
  sidebar.unmount();
  page.unmount();

  document.cookie = 'admin_session=12345678-0000-4000-8000-000000000002; path=/';
  const next = renderHook(() => useHostedBillingCapabilities(true));
  expect(api.getHostedBillingCapabilities).toHaveBeenCalledTimes(2);
  await waitFor(() => expect(next.result.current).toBeNull());
  await act(async () => { settleFirst(supported); });
  expect(next.result.current).toBeNull();
});
