'use client';

import { useEffect, useRef, useState } from 'react';
import { LockOpen } from 'lucide-react';
import { AccessibleIconButton } from '@/components/ui/accessible-icon-button';
import { Button } from '@/components/ui/button';
import { usePrivilegedActionDialog } from '@/components/ui/privileged-action-dialog';
import { useToast } from '@/components/ui/toast';
import { api } from '@/lib/api-client';
import { isSingleUserMode } from '@/lib/auth';
import type { User } from '@/types';

interface UnlockAccountButtonProps {
  user: User;
  onRefresh: () => Promise<void>;
  disabled?: boolean;
  compact?: boolean;
}

export function UnlockAccountButton({ user, onRefresh, disabled = false, compact = false }: UnlockAccountButtonProps) {
  const prompt = usePrivilegedActionDialog();
  const { success, info, error } = useToast();
  const [busy, setBusy] = useState(false);
  const pending = useRef(false);
  const active = useRef(false);
  useEffect(() => {
    active.current = !disabled;
    return () => { active.current = false; };
  }, [disabled, user.id]);

  const unlock = async () => {
    if (pending.current || !active.current) return;
    pending.current = true;
    setBusy(true);
    try {
      const name = user.username || user.email;
      const requirePassword = !isSingleUserMode();
      const approval = await prompt({
        title: 'Unlock Account',
        message: `Unlock ${name}? An account its owner locked may have been compromised. After unlocking, any existing password can be used again. API keys created in the 7 days before the lock stay suspended until the user restores them.`,
        confirmText: 'Unlock',
        requirePassword,
      });
      if (!approval || !active.current) return;
      const result = await api.securityUnlockUser(String(user.id), {
        reason: approval.reason,
        ...(requirePassword ? { admin_password: approval.adminPassword } : {}),
      });
      if (!active.current) return;
      if (result.unlocked) success('Account unlocked', `${name} is no longer locked.`);
      else info('Not locked', 'This account was not locked.');
      await onRefresh();
    } catch (cause) {
      if (active.current) error('Unlock failed', cause instanceof Error ? cause.message : 'Failed to unlock the account');
    } finally {
      pending.current = false;
      setBusy(false);
    }
  };
  if (compact) {
    return <AccessibleIconButton icon={LockOpen} label="Unlock account" variant="ghost" size="sm" disabled={disabled || busy} onClick={unlock} />;
  }
  return <Button variant="outline" disabled={disabled || busy} onClick={unlock}>Unlock account</Button>;
}
