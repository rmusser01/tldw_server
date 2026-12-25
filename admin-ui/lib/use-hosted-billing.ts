'use client';

import { api } from '@/lib/api-client';
import { getStorageNamespace } from '@/lib/scoped-storage';
import { useResourceState } from '@/lib/use-resource-state';
import type { HostedBillingCapabilities } from '@/types';

const pending = new Map<string, Promise<HostedBillingCapabilities>>();

function loadCapabilities() {
  const session = getStorageNamespace();
  if (!session) return api.getHostedBillingCapabilities();
  const current = pending.get(session);
  if (current) return current;
  const request = api.getHostedBillingCapabilities().finally(() => { pending.delete(session); });
  pending.set(session, request);
  return request;
}

export function useHostedBillingCapabilities(enabled: boolean) {
  const { value, loading, error } = useResourceState<HostedBillingCapabilities | undefined>({
    load: loadCapabilities,
    enabled,
    initialValue: undefined,
  });
  if (!enabled || error) return null;
  return loading ? undefined : value;
}
