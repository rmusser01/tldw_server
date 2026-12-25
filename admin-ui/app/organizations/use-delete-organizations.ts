'use client';

import { useEffect, useRef, useState } from 'react';
import { usePrivilegedActionDialog } from '@/components/ui/privileged-action-dialog';
import { api } from '@/lib/api-client';
import type { Organization } from '@/types';

type Target = Pick<Organization, 'id' | 'name' | 'slug'>;
const label = (target: Target) => `${target.name} (#${target.id})`;

export function useDeleteOrganizations() {
  const promptPrivilegedAction = usePrivilegedActionDialog();
  const locked = useRef(false);
  const mounted = useRef(false);
  const [busy, setBusy] = useState(false);
  const [deletingIds, setDeletingIds] = useState<ReadonlySet<number>>(() => new Set());
  const [deletingBulk, setDeletingBulk] = useState(false);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  async function remove(targets: Target[], valid = () => true, options?: { bulk?: boolean }) {
    if (locked.current || !targets.length) return;
    locked.current = true;
    setBusy(true);
    try {
      const singleTargetConfirmation =
        targets[0].slug?.trim() || targets[0].name?.trim() || `org-${targets[0].id}`;
      const approved = await promptPrivilegedAction({
        title: targets.length === 1 ? 'Delete organization' : 'Delete organizations',
        message: `Permanently delete ${targets.map(label).join(', ')}? Members will lose access.`,
        confirmText: 'Delete',
        confirmVariant: 'destructive',
        requirePassword: false,
        requiredConfirmationText:
          targets.length === 1 ? singleTargetConfirmation : `DELETE ${targets.length} ORGANIZATIONS`,
      });
      if (!approved || !mounted.current || !valid()) return;
      setDeletingBulk(Boolean(options?.bulk));
      setDeletingIds(new Set(targets.map((target) => target.id)));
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
      if (mounted.current) {
        setBusy(false);
        setDeletingBulk(false);
        setDeletingIds(new Set());
      }
    }
  }
  return { remove, busy, deletingIds, deletingBulk };
}
