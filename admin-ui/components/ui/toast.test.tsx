/* @vitest-environment jsdom */
import '@testing-library/jest-dom/vitest';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { ToastProvider, useToast } from './toast';

function ToastHarness({ onRetry }: { onRetry?: () => void }) {
  const { error, warning, success, info } = useToast();
  return (
    <div>
      <button
        type="button"
        onClick={() =>
          error(
            'Save failed',
            'HTTP 503',
            onRetry ? { action: { label: 'Retry', onClick: onRetry } } : undefined
          )
        }
      >
        Trigger error
      </button>
      <button type="button" onClick={() => warning('Partial sync', 'Check alerts')}>
        Trigger warning
      </button>
      <button type="button" onClick={() => success('Saved')}>
        Trigger success
      </button>
      <button type="button" onClick={() => info('Syncing', 'Background job queued')}>
        Trigger info
      </button>
    </div>
  );
}

function StackHarness() {
  const { error, success } = useToast();
  return (
    <div>
      <button type="button" onClick={() => success('Info 1')}>
        Add success 1
      </button>
      <button type="button" onClick={() => success('Info 2')}>
        Add success 2
      </button>
      <button type="button" onClick={() => error('Error 1')}>
        Add error 1
      </button>
      <button type="button" onClick={() => error('Error 2')}>
        Add error 2
      </button>
      <button type="button" onClick={() => error('Error 3')}>
        Add error 3
      </button>
    </div>
  );
}

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe('ToastProvider', () => {
  it('keeps error and warning toasts persistent while auto-dismissing success and info toasts', () => {
    vi.useFakeTimers();
    render(
      <ToastProvider>
        <ToastHarness />
      </ToastProvider>
    );

    fireEvent.click(screen.getByText('Trigger error'));
    fireEvent.click(screen.getByText('Trigger warning'));
    fireEvent.click(screen.getByText('Trigger success'));
    fireEvent.click(screen.getByText('Trigger info'));

    act(() => {
      vi.advanceTimersByTime(15000);
    });

    expect(screen.getByText('Save failed')).toBeInTheDocument();
    expect(screen.getByText('Partial sync')).toBeInTheDocument();
    expect(screen.queryByText('Saved')).not.toBeInTheDocument();
    expect(screen.queryByText('Syncing')).not.toBeInTheDocument();
  });

  it('does not nest role=alert inside an aria-live=polite container and supports inline Retry action', () => {
    const retry = vi.fn();
    render(
      <ToastProvider>
        <ToastHarness onRetry={retry} />
      </ToastProvider>
    );

    fireEvent.click(screen.getByText('Trigger error'));
    const alert = screen.getByRole('alert');
    expect(alert.closest('[aria-live="polite"]')).toBeNull();
    expect(alert.closest('[aria-live="assertive"]')).not.toBeNull();

    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(retry).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByText('Trigger success'));
    const status = screen.getByRole('status');
    expect(status.closest('[aria-live="polite"]')).not.toBeNull();
  });

  it('caps the toast stack at 4 and evicts the oldest auto-dismissing toast before persistent errors', () => {
    render(
      <ToastProvider>
        <StackHarness />
      </ToastProvider>
    );

    fireEvent.click(screen.getByText('Add error 1'));
    fireEvent.click(screen.getByText('Add success 1'));
    fireEvent.click(screen.getByText('Add success 2'));
    fireEvent.click(screen.getByText('Add error 2'));
    fireEvent.click(screen.getByText('Add error 3'));

    expect(screen.getByText('Error 1')).toBeInTheDocument();
    expect(screen.queryByText('Info 1')).not.toBeInTheDocument();
    expect(screen.getByText('Info 2')).toBeInTheDocument();
    expect(screen.getByText('Error 2')).toBeInTheDocument();
    expect(screen.getByText('Error 3')).toBeInTheDocument();
  });

  it('clears pending timeouts on manual dismiss and unmount', () => {
    vi.useFakeTimers();
    const clearTimeoutSpy = vi.spyOn(globalThis, 'clearTimeout');
    const { unmount } = render(
      <ToastProvider>
        <ToastHarness />
      </ToastProvider>
    );

    fireEvent.click(screen.getByText('Trigger success'));
    fireEvent.click(screen.getByText('Trigger info'));

    const closeButtons = screen.getAllByRole('button', { name: 'Close' });
    fireEvent.click(closeButtons[0]);
    expect(screen.queryByText('Saved')).not.toBeInTheDocument();
    expect(clearTimeoutSpy).toHaveBeenCalled();

    const callsAfterClose = clearTimeoutSpy.mock.calls.length;
    unmount();
    expect(clearTimeoutSpy.mock.calls.length).toBeGreaterThan(callsAfterClose);
    clearTimeoutSpy.mockRestore();
  });
});
