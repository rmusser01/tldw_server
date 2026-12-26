/* @vitest-environment jsdom */
import '@testing-library/jest-dom/vitest';
import { useState } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { Button } from './button';
import {
  PrivilegedActionDialogProvider,
  usePrivilegedActionDialog,
} from './privileged-action-dialog';

function PrivilegedActionHarness() {
  const prompt = usePrivilegedActionDialog();
  const [result, setResult] = useState('idle');

  return (
    <div>
      <Button
        onClick={async () => {
          const approval = await prompt({
            title: 'Deactivate user',
            message: 'Support action',
            confirmText: 'Continue',
            requirePassword: false,
          });
          setResult(approval ? `${approval.reason}|${approval.adminPassword}` : 'cancelled');
        }}
      >
        Open dialog
      </Button>
      <p data-testid="privileged-action-result">{result}</p>
    </div>
  );
}

function ConfirmationOnlyHarness() {
  const prompt = usePrivilegedActionDialog();
  const [result, setResult] = useState('idle');

  return (
    <div>
      <Button
        onClick={async () => {
          const approval = await prompt({
            title: 'Rotate webhook secret',
            message: 'Review the current webhook revision before continuing.',
            confirmText: 'Rotate secret',
            confirmationOnly: true,
          });
          setResult(approval ? `${approval.reason}|${approval.adminPassword}` : 'cancelled');
        }}
      >
        Open confirmation
      </Button>
      <p data-testid="confirmation-only-result">{result}</p>
    </div>
  );
}

afterEach(() => {
  cleanup();
});

describe('usePrivilegedActionDialog', () => {
  it('allows single-user approval without entering a password when password reauth is disabled', async () => {
    render(
      <PrivilegedActionDialogProvider>
        <PrivilegedActionHarness />
      </PrivilegedActionDialogProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Open dialog' }));
    fireEvent.change(screen.getByLabelText('Reason'), {
      target: { value: 'Customer requested account restore' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    await waitFor(() => {
      expect(screen.getByTestId('privileged-action-result').textContent).toBe(
        'Customer requested account restore|'
      );
    });
  });

  it('supports honest confirmation without collecting unused audit or reauthentication fields', async () => {
    render(
      <PrivilegedActionDialogProvider>
        <ConfirmationOnlyHarness />
      </PrivilegedActionDialogProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Open confirmation' }));

    expect(screen.queryByLabelText('Reason')).not.toBeInTheDocument();
    expect(screen.queryByLabelText('Current password')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Rotate secret' }));

    await waitFor(() => {
      expect(screen.getByTestId('confirmation-only-result').textContent).toBe('|');
    });
  });

  it('supports Enter form submit, live reason char count, destructive button, and typed confirmation text', async () => {
    function DestructiveSlugHarness() {
      const prompt = usePrivilegedActionDialog();
      const [result, setResult] = useState('idle');
      return (
        <div>
          <Button
            onClick={async () => {
              const approval = await prompt({
                title: 'Delete organization',
                message: 'Members will lose access permanently.',
                confirmText: 'Delete organization',
                confirmVariant: 'destructive',
                requirePassword: false,
                requiredConfirmationText: 'acme-prod',
                confirmationLabel: 'Type organization slug to confirm',
              });
              setResult(approval ? approval.reason : 'cancelled');
            }}
          >
            Open destructive
          </Button>
          <p data-testid="destructive-result">{result}</p>
        </div>
      );
    }

    render(
      <PrivilegedActionDialogProvider>
        <DestructiveSlugHarness />
      </PrivilegedActionDialogProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Open destructive' }));
    const confirmBtn = screen.getByRole('button', { name: 'Delete organization' });
    expect(confirmBtn).toBeDisabled();
    expect(confirmBtn.className).toContain('bg-destructive');
    expect(screen.getByText(/0 \/ 8 characters minimum/i)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText('Reason'), { target: { value: 'Decommissioned tenant' } });
    expect(screen.getByText(/21 \/ 8 characters minimum/i)).toBeInTheDocument();
    expect(confirmBtn).toBeDisabled();

    const slugInput = screen.getByLabelText('Type organization slug to confirm');
    fireEvent.change(slugInput, { target: { value: 'acme-prod' } });
    expect(confirmBtn).toBeEnabled();

    fireEvent.submit(slugInput.closest('form')!);
    await waitFor(() => {
      expect(screen.getByTestId('destructive-result').textContent).toBe('Decommissioned tenant');
    });
  });

  it('announces unmet requirements via aria-describedby, enforces reasonMaxLength, and resets confirmation text', async () => {
    function RequirementsHarness() {
      const prompt = usePrivilegedActionDialog();
      const [result, setResult] = useState('idle');
      return (
        <div>
          <Button
            onClick={async () => {
              const approval = await prompt({
                title: 'Delete organization',
                message: 'Permanent deletion.',
                confirmText: 'Confirm deletion',
                confirmVariant: 'destructive',
                requirePassword: true,
                reasonMaxLength: 20,
                requiredConfirmationText: 'acme-prod',
              });
              setResult(approval ? approval.reason : 'cancelled');
            }}
          >
            Open guarded
          </Button>
          <p data-testid="guarded-result">{result}</p>
        </div>
      );
    }

    render(
      <PrivilegedActionDialogProvider>
        <RequirementsHarness />
      </PrivilegedActionDialogProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Open guarded' }));
    const submitBtn = screen.getByRole('button', { name: 'Confirm deletion' });
    const describedById = submitBtn.getAttribute('aria-describedby');
    expect(describedById).toBeTruthy();

    const helperEl = document.getElementById(describedById!);
    expect(helperEl).not.toBeNull();
    expect(helperEl?.textContent).toMatch(/reason/i);
    expect(helperEl?.textContent).toMatch(/password/i);
    expect(helperEl?.textContent).toMatch(/acme-prod/i);

    fireEvent.change(screen.getByLabelText('Reason'), {
      target: { value: 'This reason is definitely longer than twenty chars' },
    });
    expect(submitBtn).toBeDisabled();
    expect(document.getElementById(describedById!)?.textContent).toMatch(/20/);

    fireEvent.change(screen.getByLabelText('Reason'), { target: { value: 'Valid short' } });
    fireEvent.change(screen.getByLabelText('Current password'), { target: { value: 'correct-horse' } });
    fireEvent.change(screen.getByLabelText(/Type acme-prod to confirm/i), {
      target: { value: 'acme-prod' },
    });
    expect(submitBtn).toBeEnabled();

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    await waitFor(() => {
      expect(screen.getByTestId('guarded-result').textContent).toBe('cancelled');
    });

    fireEvent.click(screen.getByRole('button', { name: 'Open guarded' }));
    expect((screen.getByLabelText(/Type acme-prod to confirm/i) as HTMLInputElement).value).toBe('');
  });

  it('applies visible keyboard focus ring classes to the reason textarea', () => {
    render(
      <PrivilegedActionDialogProvider>
        <PrivilegedActionHarness />
      </PrivilegedActionDialogProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Open dialog' }));
    const textarea = screen.getByLabelText('Reason');
    expect(textarea.className).toContain('focus-visible:outline-none');
    expect(textarea.className).toContain('focus-visible:ring-2');
    expect(textarea.className).toContain('focus-visible:ring-ring');
    expect(textarea.className).toContain('focus-visible:ring-offset-2');
  });

  it('stays open while async onConfirm runs, blocks dismissal, retains reason on error, and resolves only on success', async () => {
    let settleFirst!: { resolve: () => void; reject: (err: Error) => void };
    let callCount = 0;
    const onConfirmSpy = vi.fn().mockImplementation(() => {
      callCount += 1;
      if (callCount === 1) {
        return new Promise<void>((resolve, reject) => {
          settleFirst = { resolve, reject };
        });
      }
      return Promise.resolve();
    });

    function AsyncHarness() {
      const prompt = usePrivilegedActionDialog();
      const [result, setResult] = useState('idle');
      return (
        <div>
          <Button
            onClick={async () => {
              const approval = await prompt({
                title: 'Delete tenant',
                message: 'Permanent deletion.',
                confirmText: 'Delete tenant',
                confirmVariant: 'destructive',
                loadingText: 'Deleting tenant...',
                requirePassword: false,
                onConfirm: onConfirmSpy,
              });
              setResult(approval ? approval.reason : 'cancelled');
            }}
          >
            Open async
          </Button>
          <p data-testid="async-result">{result}</p>
        </div>
      );
    }

    render(
      <PrivilegedActionDialogProvider>
        <AsyncHarness />
      </PrivilegedActionDialogProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Open async' }));
    fireEvent.change(screen.getByLabelText('Reason'), {
      target: { value: 'Decommissioned tenant workspace' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Delete tenant' }));

    await waitFor(() => {
      expect(onConfirmSpy).toHaveBeenCalledTimes(1);
    });

    // While submitting, dialog stays open with loading state and blocks Cancel / Escape
    const submitBtn = screen.getByRole('button', { name: /Deleting tenant/i });
    expect(submitBtn).toBeDisabled();
    expect(submitBtn).toHaveAttribute('aria-busy', 'true');
    const cancelBtn = screen.getByRole('button', { name: 'Cancel' });
    expect(cancelBtn).toBeDisabled();
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    expect(screen.getByTestId('async-result').textContent).toBe('idle');

    // Reject first attempt: stays open, shows destructive alert, retains reason
    settleFirst.reject(new Error('Tenant has active billing'));
    const errorAlert = await screen.findByRole('alert');
    expect(errorAlert).toHaveTextContent('Tenant has active billing');
    expect((screen.getByLabelText('Reason') as HTMLTextAreaElement).value).toBe(
      'Decommissioned tenant workspace'
    );
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeEnabled();
    expect(screen.getByTestId('async-result').textContent).toBe('idle');

    // Retry succeeds: resolves result and closes dialog
    fireEvent.click(screen.getByRole('button', { name: 'Delete tenant' }));
    await waitFor(() => {
      expect(screen.getByTestId('async-result').textContent).toBe(
        'Decommissioned tenant workspace'
      );
    });
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });
});
