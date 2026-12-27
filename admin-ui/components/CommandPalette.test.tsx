/* @vitest-environment jsdom */
import { useState } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { LayoutDashboard, ShieldAlert, UserPlus, Users } from 'lucide-react';
import { CommandPalette, type CommandPaletteItem } from './CommandPalette';

const pushMock = vi.hoisted(() => vi.fn());

vi.mock('next/navigation', () => ({
  useRouter: () => ({
    push: pushMock,
    replace: vi.fn(),
    prefetch: vi.fn(),
  }),
}));

const sampleItems: CommandPaletteItem[] = [
  {
    name: 'Dashboard',
    href: '/',
    icon: LayoutDashboard,
    keywords: ['overview', 'home'],
    section: 'Overview',
    shortcut: 'G H',
  },
  {
    name: 'Users',
    href: '/users',
    icon: Users,
    keywords: ['accounts', 'people'],
    section: 'Identity & Access',
    shortcut: 'G U',
  },
  {
    name: 'Registration Codes',
    href: '/users/registration',
    icon: UserPlus,
    keywords: ['registration', 'invite', 'codes'],
    section: 'Identity & Access',
  },
  {
    name: 'Security Posture',
    href: '/security',
    icon: ShieldAlert,
    keywords: ['security', 'risk', 'mfa'],
    section: 'Security & Compliance',
    shortcut: 'G S',
  },
];

function ControlledPalette({ initialOpen = false }: { initialOpen?: boolean }) {
  const [open, setOpen] = useState(initialOpen);
  return <CommandPalette open={open} onOpenChange={setOpen} items={sampleItems} />;
}

describe('CommandPalette', () => {
  beforeEach(() => {
    pushMock.mockReset();
  });

  afterEach(() => {
    cleanup();
  });

  it('opens on Meta+k and Ctrl+k and toggles closed on repeat Meta+k', () => {
    render(<ControlledPalette />);

    expect(screen.queryByRole('combobox', { name: 'Search pages' })).toBeNull();

    fireEvent.keyDown(window, { key: 'k', metaKey: true });
    expect(screen.getByRole('combobox', { name: 'Search pages' })).toBeInTheDocument();

    fireEvent.keyDown(window, { key: 'k', metaKey: true });
    expect(screen.queryByRole('combobox', { name: 'Search pages' })).toBeNull();

    fireEvent.keyDown(window, { key: 'k', ctrlKey: true });
    expect(screen.getByRole('combobox', { name: 'Search pages' })).toBeInTheDocument();
  });

  it('filters accessible routes by title, section, and keywords and shows section and chord metadata', () => {
    render(<ControlledPalette initialOpen />);

    const input = screen.getByRole('combobox', { name: 'Search pages' });
    fireEvent.change(input, { target: { value: 'mfa' } });

    const options = screen.getAllByRole('option');
    expect(options).toHaveLength(1);
    expect(options[0].textContent).toContain('Security Posture');
    expect(options[0].textContent).toContain('Security & Compliance');
    expect(options[0].textContent).toContain('G');
    expect(options[0].textContent).toContain('S');

    fireEvent.change(input, { target: { value: 'no-such-route' } });
    expect(screen.queryAllByRole('option')).toHaveLength(0);
    expect(screen.queryByRole('listbox')).toBeNull();
    expect(input.getAttribute('aria-controls')).toBeNull();
    expect(screen.getByRole('status').textContent).toContain('No matching pages found.');
  });

  it('navigates via ArrowDown, ArrowUp, and Enter while tracking aria-activedescendant, tabIndex=-1, and scrollIntoView', () => {
    render(<ControlledPalette initialOpen />);

    const input = screen.getByRole('combobox', { name: 'Search pages' });
    const options = screen.getAllByRole('option');

    for (const option of options) {
      expect(option.getAttribute('tabindex')).toBe('-1');
    }

    const secondOptionScrollIntoView = vi.fn();
    options[1].scrollIntoView = secondOptionScrollIntoView;

    expect(input.getAttribute('aria-activedescendant')).toBe(options[0].id);
    expect(options[0].getAttribute('aria-selected')).toBe('true');

    fireEvent.keyDown(input, { key: 'ArrowDown' });
    expect(input.getAttribute('aria-activedescendant')).toBe(options[1].id);
    expect(options[1].getAttribute('aria-selected')).toBe('true');
    expect(secondOptionScrollIntoView).toHaveBeenCalledWith({ block: 'nearest' });

    fireEvent.keyDown(input, { key: 'ArrowDown' });
    expect(input.getAttribute('aria-activedescendant')).toBe(options[2].id);

    fireEvent.keyDown(input, { key: 'ArrowUp' });
    expect(input.getAttribute('aria-activedescendant')).toBe(options[1].id);

    fireEvent.keyDown(input, { key: 'Enter' });
    expect(pushMock).toHaveBeenCalledWith('/users');
    expect(screen.queryByRole('combobox', { name: 'Search pages' })).toBeNull();
  });

  it('closes on Escape', () => {
    render(<ControlledPalette initialOpen />);

    const input = screen.getByRole('combobox', { name: 'Search pages' });
    fireEvent.keyDown(input, { key: 'Escape' });

    expect(screen.queryByRole('combobox', { name: 'Search pages' })).toBeNull();
  });

  it('ignores Meta+Shift+K and Ctrl+Shift+K and indicates keyboard focus on the search wrapper', () => {
    render(<ControlledPalette />);

    fireEvent.keyDown(window, { key: 'k', metaKey: true, shiftKey: true });
    expect(screen.queryByRole('combobox', { name: 'Search pages' })).toBeNull();

    fireEvent.keyDown(window, { key: 'K', ctrlKey: true, shiftKey: true });
    expect(screen.queryByRole('combobox', { name: 'Search pages' })).toBeNull();

    fireEvent.keyDown(window, { key: 'k', metaKey: true });
    const input = screen.getByRole('combobox', { name: 'Search pages' });
    const wrapper = input.parentElement;
    expect(wrapper?.className).toContain('focus-within:ring-2');
    expect(wrapper?.className).toContain('focus-within:ring-ring');

    fireEvent.keyDown(window, { key: 'k', metaKey: true, shiftKey: true });
    expect(screen.getByRole('combobox', { name: 'Search pages' })).toBeInTheDocument();
  });

  it('does not open on Meta+k or Ctrl+k while another modal dialog is open', () => {
    render(
      <>
        <div role="dialog" aria-modal="true">
          Confirm action
        </div>
        <ControlledPalette />
      </>
    );

    fireEvent.keyDown(window, { key: 'k', metaKey: true });
    expect(screen.queryByRole('combobox', { name: 'Search pages' })).toBeNull();

    fireEvent.keyDown(window, { key: 'k', ctrlKey: true });
    expect(screen.queryByRole('combobox', { name: 'Search pages' })).toBeNull();
  });
});
