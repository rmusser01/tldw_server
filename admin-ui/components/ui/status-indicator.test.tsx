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
    expect(screen.getByRole('status')).toHaveTextContent('Outcome unverified');
    expect(container.querySelector('svg[aria-hidden="true"]')).toBeInTheDocument();
  });

  it('supports custom label override and preserves accessible label when text is hidden', () => {
    const { rerender } = render(<StatusIndicator status="healthy" label="All systems nominal" />);
    expect(screen.getByText('All systems nominal')).toBeInTheDocument();
    expect(screen.queryByRole('status')).not.toBeInTheDocument();

    rerender(<StatusIndicator status="failed" showText={false} announce />);
    expect(screen.queryByText('Failed')).not.toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveAttribute('aria-label', 'Failed');
  });
});
