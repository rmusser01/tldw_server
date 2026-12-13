import type { ReactElement, ReactNode } from 'react';
import { render } from '@testing-library/react';
import { ConfirmProvider } from '@/components/ui/confirm-dialog';
import { PrivilegedActionDialogProvider } from '@/components/ui/privileged-action-dialog';

function ConfirmationProviders({ children }: { children: ReactNode }) {
  return (
    <ConfirmProvider>
      <PrivilegedActionDialogProvider>{children}</PrivilegedActionDialogProvider>
    </ConfirmProvider>
  );
}

export function renderWithConfirmations(ui: ReactElement) {
  return render(ui, { wrapper: ConfirmationProviders });
}
