'use client';

import { useEffect, useState } from 'react';
import { api } from '@/lib/api-client';
import type { HostedBillingCapabilities } from '@/types';

// The sidebar and page read the same deployment capabilities on mount.
let pending: Promise<HostedBillingCapabilities> | undefined;

export function useHostedBillingCapabilities(enabled: boolean) {
  const [capabilities, setCapabilities] = useState<HostedBillingCapabilities | null | undefined>(undefined);
  useEffect(() => {
    if (!enabled) {
      setCapabilities(undefined);
      return;
    }
    let current = true;
    pending ??= api.getHostedBillingCapabilities().finally(() => { pending = undefined; });
    pending.then(
      value => { if (current) setCapabilities(value); },
      () => { if (current) setCapabilities(null); },
    );
    return () => { current = false; };
  }, [enabled]);
  return enabled ? capabilities : null;
}
