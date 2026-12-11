'use client';

import { useEffect, useRef, useState } from 'react';
import { useConfirm } from '@/components/ui/confirm-dialog';
import { api } from '@/lib/api-client';
import type { Organization } from '@/types';

type Target = Pick<Organization, 'id' | 'name'>;
const label = (target: Target) => `${target.name} (#${target.id})`;

export function useDeleteOrganizations() {
  const confirm = useConfirm();
  const locked = useRef(false);
  const mounted = useRef(false);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  async function remove(targets: Target[], valid = () => true) {
    if (locked.current || !targets.length) return;
    locked.current = true;
    setBusy(true);
    try {
      const approved = await confirm({
        title: targets.length === 1 ? 'Delete organization' : 'Delete organizations',
        message: `Permanently delete ${targets.map(label).join(', ')}? Members will lose access.`,
        confirmText: 'Delete', variant: 'danger', icon: 'delete',
      });
      if (!approved || !mounted.current || !valid()) return;
      const outcomes = await Promise.allSettled(targets.map(target => api.deleteOrganization(String(target.id))));
      if (!mounted.current || !valid()) return;
      const removed: Target[] = [];
      const failed: { id: number; message: string }[] = [];
      outcomes.forEach((result, index) => {
        const target = targets[index];
        if (result.status === 'fulfilled') removed.push(target);
        else failed.push({ id: target.id, message: `${label(target)}: ${result.reason instanceof Error ? result.reason.message : 'Delete failed'}` });
      });
      return { removed, failed };
    } finally {
      locked.current = false;
      if (mounted.current) setBusy(false);
    }
  }
  return { remove, busy };
}
