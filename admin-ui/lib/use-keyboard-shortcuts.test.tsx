import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { useKeyboardShortcuts } from './use-keyboard-shortcuts';
import { useSensitiveNavigationGuard } from './use-sensitive-navigation-guard';
import { KeyboardShortcutsProvider } from '@/components/KeyboardShortcuts';

const mocks = vi.hoisted(() => ({
  push: vi.fn(),
}));

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: mocks.push }),
}));

const Harness = ({ onBlocked }: { onBlocked: () => void }) => {
  useSensitiveNavigationGuard(true, onBlocked);
  useKeyboardShortcuts();
  return null;
};

describe('keyboard shortcut navigation', () => {
  beforeEach(() => {
    mocks.push.mockReset();
  });

  afterEach(() => {
    cleanup();
    vi.useRealTimers();
  });

  it('does not start a programmatic route transition while sensitive state is active', () => {
    const onBlocked = vi.fn();
    render(<Harness onBlocked={onBlocked} />);

    fireEvent.keyDown(window, { key: 'g' });
    fireEvent.keyDown(window, { key: 'u' });

    expect(mocks.push).not.toHaveBeenCalled();
    expect(onBlocked).toHaveBeenCalledOnce();
  });

  it('opens shortcuts help on ? without requiring shiftKey and lists Quick jump in General', () => {
    render(
      <KeyboardShortcutsProvider>
        <div>App</div>
      </KeyboardShortcutsProvider>
    );

    fireEvent.keyDown(window, { key: '?', shiftKey: false });
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    expect(screen.getByText('Keyboard Shortcuts')).toBeInTheDocument();
    expect(screen.getByText('Quick jump to any page')).toBeInTheDocument();
    expect(screen.getByText('⌘K / Ctrl+K')).toBeInTheDocument();
  });

  it('honors a 2000ms chord timeout for g+<key> navigation and renders prefix indicator at bottom-4 left-4', () => {
    vi.useFakeTimers();
    render(
      <KeyboardShortcutsProvider>
        <div>App</div>
      </KeyboardShortcutsProvider>
    );

    fireEvent.keyDown(window, { key: 'g' });
    const indicator = screen.getByText('waiting for next key...').closest('div');
    expect(indicator?.className).toContain('bottom-4');
    expect(indicator?.className).toContain('left-4');
    expect(indicator?.className).not.toContain('right-4');

    act(() => {
      vi.advanceTimersByTime(1500);
    });
    expect(screen.getByText('waiting for next key...')).toBeInTheDocument();

    fireEvent.keyDown(window, { key: 'u' });
    expect(mocks.push).toHaveBeenCalledWith('/users');

    mocks.push.mockReset();
    fireEvent.keyDown(window, { key: 'g' });
    act(() => {
      vi.advanceTimersByTime(2000);
    });
    expect(screen.queryByText('waiting for next key...')).toBeNull();
    fireEvent.keyDown(window, { key: 'u' });
    expect(mocks.push).not.toHaveBeenCalled();
  });

  it('suppresses navigation and help shortcuts while a modal dialog is open and clears pending g prefix on ?', () => {
    const { rerender } = render(
      <KeyboardShortcutsProvider>
        <div role="dialog" aria-modal="true">
          Confirm
        </div>
      </KeyboardShortcutsProvider>
    );

    fireEvent.keyDown(window, { key: 'g' });
    fireEvent.keyDown(window, { key: 'u' });
    expect(mocks.push).not.toHaveBeenCalled();
    expect(screen.queryByText('waiting for next key...')).toBeNull();

    fireEvent.keyDown(window, { key: '?' });
    expect(screen.queryByText('Keyboard Shortcuts')).toBeNull();

    rerender(
      <KeyboardShortcutsProvider>
        <div>App</div>
      </KeyboardShortcutsProvider>
    );

    fireEvent.keyDown(window, { key: 'g' });
    expect(screen.getByText('waiting for next key...')).toBeInTheDocument();
    fireEvent.keyDown(window, { key: '?' });
    expect(screen.getByText('Keyboard Shortcuts')).toBeInTheDocument();
    expect(screen.queryByText('waiting for next key...')).toBeNull();
  });
});
