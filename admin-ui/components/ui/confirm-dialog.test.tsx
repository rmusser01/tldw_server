/* @vitest-environment jsdom */
import '@testing-library/jest-dom/vitest';
import { useState } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { Button } from './button';
import { ConfirmProvider, useConfirm } from './confirm-dialog';

function ConfirmHarness() {
  const confirm = useConfirm();
  const [result, setResult] = useState('idle');

  return (
    <div>
      <Button
        onClick={async () => {
          const accepted = await confirm({
            title: 'Delete item?',
            message: 'Confirm deletion',
            confirmText: 'Delete',
            variant: 'danger',
          });
          setResult(accepted ? 'confirmed' : 'cancelled');
        }}
      >
        Open confirm
      </Button>
      <p data-testid="confirm-result">{result}</p>
    </div>
  );
}

afterEach(() => {
  cleanup();
});

describe('useConfirm', () => {
  it('resolves true when confirm button is pressed', async () => {
    render(
      <ConfirmProvider>
        <ConfirmHarness />
      </ConfirmProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Open confirm' }));
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));

    await waitFor(() => {
      expect(screen.getByTestId('confirm-result').textContent).toBe('confirmed');
    });
  });

  it('resolves false when cancel button is pressed', async () => {
    render(
      <ConfirmProvider>
        <ConfirmHarness />
      </ConfirmProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Open confirm' }));
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));

    await waitFor(() => {
      expect(screen.getByTestId('confirm-result').textContent).toBe('cancelled');
    });
  });

  it('stays open during async onConfirm and displays inline error on rejection', async () => {
    let rejectConfirm!: (err: Error) => void;
    const asyncAction = vi.fn(
      () => new Promise<void>((_, reject) => { rejectConfirm = reject; })
    );

    function AsyncHarness() {
      const confirm = useConfirm();
      return (
        <Button
          onClick={() => {
            void confirm({
              title: 'Acknowledge all alerts?',
              message: 'This clears 3 alerts.',
              confirmText: 'Acknowledge All',
              loadingText: 'Acknowledging...',
              variant: 'warning',
              onConfirm: asyncAction,
            });
          }}
        >
          Open async
        </Button>
      );
    }

    render(
      <ConfirmProvider>
        <AsyncHarness />
      </ConfirmProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Open async' }));
    fireEvent.click(screen.getByRole('button', { name: 'Acknowledge All' }));

    expect(screen.getByText('Acknowledging...')).toBeInTheDocument();
    rejectConfirm(new Error('Backend timeout'));

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent('Backend timeout');
    });
    expect(screen.getByRole('button', { name: 'Acknowledge All' })).toBeEnabled();
  });

  it('blocks cancel while submitting and resolves true when retry succeeds', async () => {
    let attempt = 0;
    let resolveSecond!: () => void;
    const asyncAction = vi.fn(() => {
      attempt += 1;
      if (attempt === 1) {
        return Promise.reject(new Error('Temporary failure'));
      }
      return new Promise<void>((resolve) => {
        resolveSecond = resolve;
      });
    });

    function RetryHarness() {
      const confirm = useConfirm();
      const [result, setResult] = useState('idle');
      return (
        <div>
          <Button
            onClick={async () => {
              const accepted = await confirm({
                title: 'Purge stale alerts?',
                message: 'Clears resolved alerts.',
                confirmText: 'Purge',
                loadingText: 'Purging...',
                variant: 'warning',
                onConfirm: asyncAction,
              });
              setResult(accepted ? 'confirmed' : 'cancelled');
            }}
          >
            Open retry
          </Button>
          <p data-testid="retry-result">{result}</p>
        </div>
      );
    }

    render(
      <ConfirmProvider>
        <RetryHarness />
      </ConfirmProvider>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Open retry' }));
    const confirmBtn = screen.getByRole('button', { name: 'Purge' });
    expect(confirmBtn.className).not.toContain('bg-primary');
    expect(confirmBtn.className).toContain('amber');
    expect(confirmBtn.className).not.toContain('shadow-md');
    expect(confirmBtn.className).not.toContain('hover:shadow-lg');
    expect(confirmBtn.className).toContain('dark:text-amber-950');
    expect(confirmBtn.className).not.toContain('slate-950');

    fireEvent.click(confirmBtn);
    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent('Temporary failure');
    });

    fireEvent.click(screen.getByRole('button', { name: 'Purge' }));
    expect(screen.getByText('Purging...')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeDisabled();

    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' });
    expect(screen.getByRole('dialog')).toBeInTheDocument();

    resolveSecond();
    await waitFor(() => {
      expect(screen.getByTestId('retry-result').textContent).toBe('confirmed');
    });
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });
});
