/* @vitest-environment jsdom */
import '@testing-library/jest-dom/vitest';
import { afterEach, describe, expect, it } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import { StatusIndicator } from './status-indicator';

afterEach(() => cleanup());

describe('StatusIndicator', () => {
  it('renders confirmed and uncertain states with non-color icons and text', () => {
    const { container, rerender } = render(<StatusIndicator status="confirmed" />);
    expect(screen.getByText('Confirmed')).toBeInTheDocument();
    expect(screen.queryByRole('status')).not.toBeInTheDocument();
    expect(container.querySelector('svg[aria-hidden="true"]')).toBeInTheDocument();

    rerender(<StatusIndicator status="uncertain" label="Outcome unverified" announce />);
    const uncertainStatus = screen.getByRole('status');
    expect(uncertainStatus).toHaveTextContent('Outcome unverified');
    expect(container.querySelector('svg[aria-hidden="true"]')).toBeInTheDocument();
    expect(uncertainStatus.querySelector('.bg-uncertain')).not.toBeNull();
    expect(screen.getByText('Outcome unverified').className).toContain('text-uncertain');
    expect(screen.getByText('Outcome unverified').className).not.toContain('text-amber-800');
  });

  it('supports custom label override, role="img" when icon-only without announce, and motion-safe pulse on running', () => {
    const { container, rerender } = render(<StatusIndicator status="healthy" label="All systems nominal" />);
    expect(screen.getByText('All systems nominal')).toBeInTheDocument();
    expect(screen.queryByRole('status')).not.toBeInTheDocument();

    rerender(<StatusIndicator status="failed" showText={false} />);
    expect(screen.queryByText('Failed')).not.toBeInTheDocument();
    expect(screen.getByRole('img', { name: 'Failed' })).toBeInTheDocument();

    rerender(<StatusIndicator status="failed" showText={false} announce />);
    expect(screen.queryByText('Failed')).not.toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveAttribute('aria-label', 'Failed');

    rerender(<StatusIndicator status="running" />);
    const dot = container.querySelector('.rounded-full') as HTMLElement;
    expect(dot.className).toContain('motion-safe:animate-pulse');
    expect(dot.className.split(/\s+/)).not.toContain('animate-pulse');
  });
});
