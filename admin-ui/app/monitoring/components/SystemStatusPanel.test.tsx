/* @vitest-environment jsdom */
import { afterEach, describe, expect, it } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import SystemStatusPanel from './SystemStatusPanel';

const healthyStatus = [
  {
    key: 'api' as const,
    label: 'API',
    status: 'healthy' as const,
    detail: 'Healthy',
    lastCheckedAt: '2026-02-18T12:00:00.000Z',
    responseTimeMs: 42,
  },
];

afterEach(() => {
  cleanup();
});

describe('SystemStatusPanel', () => {
  it('uses assertive live announcements when status severity escalates', () => {
    const { rerender } = render(<SystemStatusPanel systemStatus={healthyStatus} />);
    const liveRegion = screen.getByTestId('system-status-live-region');
    expect(liveRegion.getAttribute('aria-live')).toBe('polite');

    rerender(
      <SystemStatusPanel
        systemStatus={[
          {
            ...healthyStatus[0],
            status: 'warning',
            detail: 'Latency degraded',
          },
        ]}
      />
    );

    expect(screen.getByTestId('system-status-live-region').getAttribute('aria-live')).toBe('assertive');
  });

  it('uses WCAG AA semantic tokens for healthy and warning status badges and omits stray mt-6 on root card', () => {
    const { container } = render(
      <SystemStatusPanel
        systemStatus={[
          { ...healthyStatus[0], key: 'api', label: 'API', status: 'healthy', detail: 'Operational' },
          { ...healthyStatus[0], key: 'llm', label: 'LLM', status: 'warning', detail: 'Latency degraded' },
        ]}
      />
    );

    const rootCard = container.firstElementChild as HTMLElement;
    expect(rootCard.className).not.toContain('mt-6');

    const healthyBadge = screen.getByText('Healthy');
    expect(healthyBadge.className).not.toContain('bg-green-500');
    expect(healthyBadge.className).toContain('bg-success-surface');
    expect(healthyBadge.className).toContain('text-success');
    expect(healthyBadge.className).toContain('border-success-border');

    const warningBadge = screen.getByText('Warning');
    expect(warningBadge.className).not.toContain('bg-yellow-500');
    expect(warningBadge.className).toContain('bg-warning-surface');
    expect(warningBadge.className).toContain('text-warning');
    expect(warningBadge.className).toContain('border-warning-border');
  });
});
