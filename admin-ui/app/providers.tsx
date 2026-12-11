'use client';

import { ReactNode, useEffect, useState } from 'react';
import { subscribeAuthChange } from '@/lib/auth';
import { getStorageNamespace } from '@/lib/scoped-storage';
import ErrorBoundary from '@/components/ErrorBoundary';
import { PermissionProvider } from '@/components/PermissionGuard';
import { OrgContextProvider } from '@/components/OrgContextSwitcher';
import { ToastProvider } from '@/components/ui/toast';
import { ConfirmProvider } from '@/components/ui/confirm-dialog';
import { PrivilegedActionDialogProvider } from '@/components/ui/privileged-action-dialog';
import { KeyboardShortcutsProvider } from '@/components/KeyboardShortcuts';

interface ProvidersProps {
  children: ReactNode;
}

export function Providers({ children }: ProvidersProps) {
  const [sessionRevision, setSessionRevision] = useState(0);
  useEffect(() => {
    let current = getStorageNamespace();
    return subscribeAuthChange(() => {
      const next = getStorageNamespace();
      if (current === next) return;
      current = next;
      setSessionRevision(revision => revision + 1);
    });
  }, []);
  return (
    <ErrorBoundary>
      <ToastProvider key={sessionRevision}>
        <ConfirmProvider>
          <PrivilegedActionDialogProvider>
            <PermissionProvider>
              <OrgContextProvider>
                <KeyboardShortcutsProvider>
                  {children}
                </KeyboardShortcutsProvider>
              </OrgContextProvider>
            </PermissionProvider>
          </PrivilegedActionDialogProvider>
        </ConfirmProvider>
      </ToastProvider>
    </ErrorBoundary>
  );
}
